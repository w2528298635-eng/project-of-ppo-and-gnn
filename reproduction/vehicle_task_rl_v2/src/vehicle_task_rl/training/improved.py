"""Full-day imitation, on-policy PPO and periodic self-improving teachers."""

from __future__ import annotations

import hashlib
import json
import pickle
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.evaluation import evaluate_policy
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.instances.sampling import sample_training_instance
from vehicle_task_rl.training.checkpoint import save_checkpoint
from vehicle_task_rl.training.imitation import teacher_examples, train_imitation_epoch
from vehicle_task_rl.training.teachers import (
    TeacherSchedule, dispatch_schedule, pair_action_index, replay_schedule,
    schedule_from_env, update_teacher,
)
from vehicle_task_rl.training.trainer import Trainer


@dataclass(frozen=True, slots=True)
class ImprovementSettings:
    pretrain_epochs: int = 12
    pretrain_learning_rate: float = 3e-4
    pretrain_examples_per_day: int = 32
    pretrain_evaluate_every: int = 3
    total_updates: int = 600
    episodes_per_update: int = 8
    reward_scale_min: float = 1000.0
    refresh_every_updates: int = 25
    refresh_days: int = 3
    refresh_samples: int = 8
    refresh_imitation_epochs: int = 1
    refresh_examples_per_day: int = 16
    final_learning_rate: float = 3e-5
    final_entropy_coefficient: float = 0.001
    final_samples: int = 8
    cpu_threads: int = 2

    def __post_init__(self) -> None:
        for name in ("pretrain_epochs", "refresh_imitation_epochs"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        for name in ("pretrain_examples_per_day", "pretrain_evaluate_every", "total_updates",
                     "episodes_per_update", "refresh_every_updates", "refresh_days",
                     "refresh_samples", "refresh_examples_per_day", "final_samples", "cpu_threads"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("reward_scale_min", "pretrain_learning_rate", "final_learning_rate"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.final_entropy_coefficient) or self.final_entropy_coefficient < 0:
            raise ValueError("final entropy coefficient must be finite and non-negative")


class BalancedDaySampler:
    def __init__(self, count: int, rng: random.Random, state: dict[str, Any] | None = None):
        if count <= 0:
            raise ValueError("day sampler requires instances")
        self.count, self.rng = count, rng
        self.order: list[int] = []
        self.cursor = 0
        self.cycles = 0
        if state is not None:
            self.order = list(state["order"])
            self.cursor = int(state["cursor"])
            self.cycles = int(state["cycles"])
            if (self.order and sorted(self.order) != list(range(count))) or not 0 <= self.cursor <= len(self.order):
                raise ValueError("invalid day sampler checkpoint")
            self.rng.setstate(state["rng_state"])

    def next_index(self) -> int:
        if self.cursor == len(self.order):
            self.order = list(range(self.count))
            self.rng.shuffle(self.order)
            self.cursor = 0
            self.cycles += 1
        result = self.order[self.cursor]
        self.cursor += 1
        return result

    def state_dict(self) -> dict[str, Any]:
        return {"order": list(self.order), "cursor": self.cursor, "cycles": self.cycles,
                "rng_state": self.rng.getstate()}


def instance_fingerprint(instances: list[DailyInstance]) -> str:
    digest = hashlib.sha256()
    for instance in instances:
        digest.update(pickle.dumps(instance, protocol=5))
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temporary.replace(path)


class ImprovedTrainer(Trainer):
    def __init__(self, cfg: ExperimentConfig, device: str, resume: Path | None = None, *, smoke: bool = False):
        if not cfg.action_time_features:
            raise ValueError("improved trainer requires action_time_features")
        if cfg.evaluation.get("max_tasks_per_instance") is not None:
            raise ValueError("improved trainer monitors complete days")
        self.settings = ImprovementSettings(**dict(cfg.improvement))
        torch.set_num_threads(self.settings.cpu_threads)
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        super().__init__(cfg, device, resume)
        if smoke:
            self.training_instances = [sample_training_instance(item, min(8, item.n_tasks), cfg.seed + index)
                                       for index, item in enumerate(self.training_instances[:2])]
            self.training_monitor_instances = list(self.training_instances)
        self.data_fingerprint = instance_fingerprint(self.training_instances)
        self.teachers: dict[str, TeacherSchedule] = {}
        self.initial_teachers: dict[str, TeacherSchedule] = {}
        self.pretrain_epoch = 0
        self.refresh_cursor = 0
        self.phase = "imitation"
        self.best_balance = float("inf")
        state = None
        if self.resume_metadata is not None:
            metadata = self.resume_metadata
            for key, expected in {
                "improvement_version": 1, "config_hash": cfg.normalized_hash,
                "instance_fingerprint": self.data_fingerprint,
                "source_hashes": self.provenance["source_hashes"],
                "normalization_hash": self.normalization_hash,
                "cache_fingerprint": self.provenance["cache_fingerprint"],
                "code_hashes": self.provenance["code_hashes"],
            }.items():
                if metadata.get(key) != expected:
                    raise ValueError(f"resume {key} differs; use the same data/config/code")
            self.teachers = {key: TeacherSchedule.from_dict(value) for key, value in metadata["teacher_pool"].items()}
            self.initial_teachers = {key: TeacherSchedule.from_dict(value) for key, value in metadata["initial_teacher_pool"].items()}
            self._validate_resume_teachers(metadata)
            self.pretrain_epoch = int(metadata["pretrain_epoch"])
            self.refresh_cursor = int(metadata["refresh_cursor"])
            self.phase = str(metadata["phase"])
            self.best_balance = float(metadata["best_balance"])
            state = metadata["day_sampler"]
        self.day_sampler = BalancedDaySampler(len(self.training_instances), self.random, state)

    def _validate_resume_teachers(self, metadata):
        if set(self.teachers) != {item.instance_id for item in self.training_instances} or set(self.initial_teachers)!=set(self.teachers):
            raise ValueError("resume teacher pool differs from training days")
        for instance in self.training_instances:
            for pool in (self.teachers, self.initial_teachers):
                stored=pool[instance.instance_id]
                replayed=replay_schedule(instance,stored.action_pairs)
                if not np.allclose(replayed.rank,stored.rank,atol=1e-8,rtol=0):
                    raise ValueError("resume teacher metrics do not match their action sequence")

    def _monitor_instances(self):
        return self.training_instances

    def _final_instances(self):
        return self.training_instances

    def _best_checkpoint_name(self):
        return 'best_training.pt'

    def _checkpoint_metadata(self, stage="improved", stage_index=0, stage_update=0):
        return {
            **super()._checkpoint_metadata(stage, stage_index, self.global_update),
            "improvement_version": 1, "phase": self.phase,
            "pretrain_epoch": self.pretrain_epoch, "refresh_cursor": self.refresh_cursor,
            "best_balance": self.best_balance, "instance_fingerprint": self.data_fingerprint,
            "teacher_pool": {key: value.to_dict() for key, value in self.teachers.items()},
            "initial_teacher_pool": {key: value.to_dict() for key, value in self.initial_teachers.items()},
            "day_sampler": self.day_sampler.state_dict(),
        }

    def _save(self, name="latest.pt"):
        save_checkpoint(self.cfg.checkpoints_dir / name, self.model, self.optimizer, self._checkpoint_metadata())

    def _log(self, event: str, **values):
        record = {"event": event, "phase": self.phase, "update": self.global_update, **values}
        with self.metrics_path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)

    def _monitor(self):
        started = time.perf_counter()
        frame = evaluate_policy(self.model, self._monitor_instances(), self.schema,
                                top_k=self.cfg.top_k, device=self.device, deterministic=True,
                                balance_lambda=self.cfg.balance_lambda,
                                reward_scale_min=self.settings.reward_scale_min)
        frame.to_csv(self.cfg.results_dir / "training_monitor_metrics.csv", index=False)
        score = float(frame["total_tardiness"].sum())
        balance = float(frame["final_imbalance"].sum())
        improved = (score, balance) < (self.best_score, self.best_balance)
        if improved:
            self.best_score, self.best_balance = score, balance
            self.no_improvement = 0
            self._save(self._best_checkpoint_name())
        else:
            self.no_improvement += 1
        self._log("training_monitor", training_total_tardiness=score,
                  training_imbalance=balance, best_training_score=self.best_score,
                  monitor_seconds=time.perf_counter() - started)
        return score

    def _initialize_teachers(self):
        rows = []
        for index, instance in enumerate(self.training_instances):
            choices = []
            for rule in ("ect", "edd", "min_slack"):
                started = time.perf_counter()
                schedule = dispatch_schedule(instance, rule)
                rows.append({"instance_id": instance.instance_id, "policy": rule,
                             "task_count": instance.n_tasks, "total_tardiness": schedule.total_tardiness,
                             "final_imbalance": schedule.final_imbalance,
                             "total_empty_travel": schedule.total_empty_travel,
                             "inference_seconds": time.perf_counter() - started})
                choices.append(schedule)
            self.teachers[instance.instance_id] = min(choices, key=lambda item: item.rank)
            self._log("teacher_ready", day=index + 1, days=len(self.training_instances),
                      instance_id=instance.instance_id, tasks=instance.n_tasks,
                      teacher_rule=self.teachers[instance.instance_id].rule,
                      teacher_tardiness=self.teachers[instance.instance_id].total_tardiness)
        self.initial_teachers = dict(self.teachers)
        pd.DataFrame(rows).to_csv(self.cfg.results_dir / "heuristic_metrics.csv", index=False)
        _write_json(self.cfg.results_dir / "teacher_pool.json", {key: value.to_dict() for key, value in self.teachers.items()})
        self._monitor()
        self._save()

    def _examples(self, count_per_day):
        examples = []
        for instance in self.training_instances:
            steps = set(self.random.sample(range(instance.n_tasks), min(count_per_day, instance.n_tasks)))
            examples.extend(teacher_examples(instance, self.teachers[instance.instance_id], self.schema,
                                            top_k=self.cfg.top_k, action_time_features=True, selected_steps=steps))
        return examples

    def _policy_episode(self, instance, *, deterministic=False, buffer=None):
        env = VehicleTaskEnv(self.cfg.balance_lambda, reward_scale_min=self.settings.reward_scale_min)
        observation = env.reset(instance)
        template = build_state_graph_template(instance, self.schema)
        pairs, episode_return = [], 0.0
        while observation.remaining_mask.any():
            cpu_graph = build_state_graph(instance, observation, self.schema, self.cfg.top_k,
                                          template=template, action_time_features=True)
            with torch.no_grad():
                output = self.model.act(cpu_graph.to(self.device), deterministic=deterministic)
            next_observation, reward, done, _ = env.step(output.action_index)
            if buffer is not None:
                buffer.add(instance, observation, output.action_pair, float(output.log_prob),
                           float(output.value), reward, done, graph=cpu_graph)
            pairs.append(output.action_pair)
            episode_return += reward
            observation = next_observation
        return schedule_from_env(env, pairs, "model_greedy" if deterministic else "model_sample"), episode_return

    def _refresh_teachers(self):
        improved, gain = 0, 0.0
        for _ in range(min(self.settings.refresh_days, len(self.training_instances))):
            instance = self.training_instances[self.refresh_cursor % len(self.training_instances)]
            self.refresh_cursor += 1
            old = self.teachers[instance.instance_id]
            best = old
            for sample in range(self.settings.refresh_samples):
                candidate, _ = self._policy_episode(instance, deterministic=sample == 0)
                best = update_teacher(best, candidate)
            if best is not old:
                improved += 1
                gain += old.total_tardiness - best.total_tardiness
                self.teachers[instance.instance_id] = best
        stats = {}
        for _ in range(self.settings.refresh_imitation_epochs):
            stats = train_imitation_epoch(self.model, self.optimizer,
                                           self._examples(self.settings.refresh_examples_per_day),
                                           minibatch_size=self.cfg.ppo.minibatch_size,
                                           max_grad_norm=self.cfg.ppo.max_grad_norm)
        _write_json(self.cfg.results_dir / "teacher_pool.json", {key: value.to_dict() for key, value in self.teachers.items()})
        self._log("teacher_refresh", improved_days=improved, teacher_tardiness_gain=gain, **stats)
        # Save only at the update boundary, after any due monitor/model selection.

    def _final_comparison(self):
        payload = torch.load(self.cfg.checkpoints_dir / self._best_checkpoint_name(), map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()
        rows = []
        # Reproducible final sampling does not consume the training RNG stream.
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.cfg.seed + 7000)
            for instance in self._final_instances():
                started = time.perf_counter()
                greedy, _ = self._policy_episode(instance, deterministic=True)
                greedy_seconds = time.perf_counter() - started
                best = greedy
                for _ in range(self.settings.final_samples - 1):
                    candidate, _ = self._policy_episode(instance)
                    best = update_teacher(best, candidate)
                search_seconds = time.perf_counter() - started
                heuristic_schedules = []
                for rule in ("ect", "edd", "min_slack"):
                    begin = time.perf_counter()
                    candidate = dispatch_schedule(instance, rule)
                    heuristic_schedules.append((rule, candidate, time.perf_counter() - begin))
                begin = time.perf_counter()
                heuristic = min((item[1] for item in heuristic_schedules), key=lambda item: item.rank)
                selection_seconds = time.perf_counter() - begin
                heuristic_seconds = sum(item[2] for item in heuristic_schedules) + selection_seconds
                begin = time.perf_counter()
                hybrid = update_teacher(heuristic, best)
                hybrid_selection_seconds = time.perf_counter() - begin
                schedules = [("model_greedy", greedy, greedy_seconds),
                             (f"model_best_of_{self.settings.final_samples}", best, search_seconds),
                             ("best_heuristic", heuristic, heuristic_seconds),
                             ("hybrid", hybrid, search_seconds + heuristic_seconds + hybrid_selection_seconds),
                             *heuristic_schedules]
                for policy, schedule, seconds in schedules:
                    env = VehicleTaskEnv(self.cfg.balance_lambda, reward_scale_min=self.settings.reward_scale_min)
                    env.reset(instance)
                    for pair in schedule.action_pairs:
                        env.step(pair_action_index(env, pair))
                    rows.append({"instance_id": instance.instance_id, "policy": policy,
                                 "task_count": instance.n_tasks, "inference_seconds": seconds,
                                 **asdict(compute_metrics(env))})
        frame = pd.DataFrame(rows)
        frame.to_csv(self.cfg.results_dir / "final_comparison.csv", index=False)
        summary = frame.groupby("policy").agg(total_tardiness=("total_tardiness", "sum"),
                                              mean_day_tardiness=("total_tardiness", "mean"),
                                              on_time_rate=("on_time_rate", "mean"),
                                              mean_seconds=("inference_seconds", "mean"))
        summary.to_csv(self.cfg.results_dir / "final_summary.csv")
        self._log("final_comparison", policies=summary.reset_index().to_dict(orient="records"))

    def _plot_training(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        records = [json.loads(line) for line in self.metrics_path.read_text(encoding="utf8").splitlines()]
        monitors = [row for row in records if row.get("event") == "training_monitor"]
        if not monitors:
            return
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(range(len(monitors)), [row["training_total_tardiness"] for row in monitors],
                marker="o", label="Model greedy, complete days")
        baseline_path = self.cfg.results_dir / "heuristic_metrics.csv"
        if baseline_path.exists():
            baselines = pd.read_csv(baseline_path).groupby("policy")["total_tardiness"].sum()
            for policy, score in baselines.items():
                ax.axhline(score, linestyle="--", label=policy)
        ax.set_xlabel("Full-day monitoring event (imitation then PPO)")
        ax.set_ylabel("Total tardiness (minutes)")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(self.cfg.results_dir / "training_curve.png", dpi=160)
        plt.close(fig)

    def train(self):
        started = time.perf_counter()
        self._log("run_start", days=len(self.training_instances),
                  tasks=sum(item.n_tasks for item in self.training_instances),
                  device=str(self.device), settings=asdict(self.settings))
        if not self.teachers:
            self._initialize_teachers()
        if self.phase == "imitation":
            for group in self.optimizer.param_groups:
                group["lr"] = self.settings.pretrain_learning_rate
            while self.pretrain_epoch < self.settings.pretrain_epochs:
                begin = time.perf_counter()
                stats = train_imitation_epoch(self.model, self.optimizer,
                                               self._examples(self.settings.pretrain_examples_per_day),
                                               minibatch_size=self.cfg.ppo.minibatch_size,
                                               max_grad_norm=self.cfg.ppo.max_grad_norm)
                self.pretrain_epoch += 1
                self._log("imitation_epoch", epoch=self.pretrain_epoch,
                          epoch_seconds=time.perf_counter() - begin, **stats)
                if self.pretrain_epoch % self.settings.pretrain_evaluate_every == 0 or self.pretrain_epoch == self.settings.pretrain_epochs:
                    self._monitor()
                self._save()
            best = torch.load(self.cfg.checkpoints_dir / self._best_checkpoint_name(), map_location=self.device, weights_only=False)
            self.model.load_state_dict(best["model_state"])
            # Supervised optimizer momentum is discarded at the change of objective.
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.ppo.learning_rate)
            self.ppo.optimizer = self.optimizer
            self.phase = "ppo"
            self.no_improvement = 0
            self._save()
            self._log("ppo_start", warmstart_score=self.best_score)
        status = "complete"
        while self.global_update < self.settings.total_updates and self.phase == "ppo":
            if time.perf_counter() - started >= self.cfg.runtime.max_stage_wall_hours * 3600:
                status = "time_limit"
                break
            begin = time.perf_counter()
            fraction = self.global_update / max(self.settings.total_updates - 1, 1)
            lr = self.cfg.ppo.learning_rate + fraction * (self.settings.final_learning_rate - self.cfg.ppo.learning_rate)
            entropy = self.cfg.ppo.entropy_coefficient + fraction * (self.settings.final_entropy_coefficient - self.cfg.ppo.entropy_coefficient)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.ppo.entropy_coefficient = entropy
            self.model.train()
            buffer, returns, schedule_costs, sampled_days = RolloutBuffer(), [], [], []
            for _ in range(self.settings.episodes_per_update):
                instance = self.training_instances[self.day_sampler.next_index()]
                schedule, episode_return = self._policy_episode(instance, buffer=buffer)
                returns.append(episode_return)
                schedule_costs.append(schedule.total_tardiness)
                sampled_days.append(instance.instance_id)
            buffer.finish(self.cfg.ppo.gamma, self.cfg.ppo.gae_lambda)
            stats = self.ppo.update(buffer)
            self.global_update += 1
            self._log("ppo_update", mean_return=float(np.mean(returns)),
                      rollout_tardiness_mean=float(np.mean(schedule_costs)), transitions=len(buffer),
                      sampled_days=sampled_days, learning_rate=lr, entropy_coefficient=entropy,
                      update_seconds=time.perf_counter() - begin, **stats)
            del buffer
            if self.global_update % self.settings.refresh_every_updates == 0:
                self._refresh_teachers()
            if self.global_update % int(self.cfg.evaluation.get("every_updates", 25)) == 0:
                self._monitor()
                if self.no_improvement >= self.cfg.runtime.early_stop_patience_evaluations:
                    status = "early_stopped"
                    self.phase = "complete"
                    break
            if self.global_update % self.cfg.runtime.checkpoint_every_updates == 0:
                self._save()
        if self.global_update >= self.settings.total_updates:
            self.phase = "complete"
            self._monitor()
        self._save()
        summary = {"status": status, "updates": self.global_update, "pretrain_epochs": self.pretrain_epoch,
                   "best_training_score": self.best_score, "days": len(self.training_instances),
                   "tasks": sum(item.n_tasks for item in self.training_instances)}
        if self.phase == "complete":
            self._final_comparison()
        _write_json(self.cfg.results_dir / "training_summary.json", summary)
        self._plot_training()
        self._log("run_end", **summary)
        return summary
