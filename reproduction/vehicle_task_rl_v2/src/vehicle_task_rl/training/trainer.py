"""Curriculum PPO trainer over all retained data with in-sample monitoring."""

from __future__ import annotations

import hashlib
import json
import pickle
import random
import time
from pathlib import Path
from typing import Any

import torch

from vehicle_task_rl.algorithms.ppo import PPO, RolloutBuffer
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.data.raw import source_hashes
from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.evaluation import evaluate_policy
from vehicle_task_rl.graph.state_graph import (
    FeatureSchema,
    build_state_graph,
    build_state_graph_template,
)
from vehicle_task_rl.instances.sampling import sample_training_instance
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.training.checkpoint import load_checkpoint, save_checkpoint


def load_instances(root: Path, split: str) -> list[DailyInstance]:
    values = []
    for path in sorted((Path(root) / "instances" / split).glob("*.pkl")):
        with path.open("rb") as stream:
            values.append(pickle.load(stream))
    if not values:
        raise FileNotFoundError(f"no processed {split} instances under {root}")
    return values


def load_all_instances(root: Path) -> list[DailyInstance]:
    """Load every retained day, treating legacy split folders as storage only."""

    values: list[DailyInstance] = []
    for split in ("train", "validation", "test"):
        directory = Path(root) / "instances" / split
        for path in sorted(directory.glob("*.pkl")):
            with path.open("rb") as stream:
                values.append(pickle.load(stream))
    if not values:
        raise FileNotFoundError(f"no processed instances under {root}")
    return values


def load_feature_schema(path: Path) -> tuple[FeatureSchema, dict[str, Any], str]:
    raw = Path(path).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    return (
        FeatureSchema(
            vehicle_categories=tuple(data["vehicle_categories"]),
            task_types=tuple(data["task_types"]),
            continuous_mean=data["continuous_mean"],
            continuous_std=data["continuous_std"],
        ),
        data,
        hashlib.sha256(raw).hexdigest(),
    )


def _tree_hashes(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(Path(root).rglob("*.py")):
        result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _cache_set_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*.routing.npz")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def fixed_training_subinstances(
    instances: list[DailyInstance], max_tasks: int
) -> list[DailyInstance]:
    """Create one deterministic monitoring subset per training day."""

    return [
        sample_training_instance(instance, int(max_tasks), 20260920 + index)
        for index, instance in enumerate(instances)
    ]


def choose_curriculum_instance(
    rng: random.Random,
    instances: list[DailyInstance],
    size_value: int | str,
    sample_seed: int,
) -> DailyInstance:
    if str(size_value) == "full":
        return rng.choice(instances)
    size = int(size_value)
    eligible = [instance for instance in instances if instance.n_tasks >= size]
    if not eligible:
        raise ValueError(f"no training day contains at least {size} retained tasks")
    return sample_training_instance(rng.choice(eligible), size, sample_seed)


class Trainer:
    def __init__(self, cfg: ExperimentConfig, device: str, resume: Path | None = None) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.training_instances = self._load_training_instances()
        monitor_max_tasks = self.cfg.evaluation.get("max_tasks_per_instance")
        self.training_monitor_instances = (
            fixed_training_subinstances(self.training_instances, int(monitor_max_tasks))
            if monitor_max_tasks is not None
            else list(self.training_instances)
        )
        self.schema, self.normalization, self.normalization_hash = load_feature_schema(
            cfg.processed_dir / "normalization.json"
        )
        probe = sample_training_instance(self.training_instances[0], min(10, self.training_instances[0].n_tasks), cfg.seed)
        probe_env = VehicleTaskEnv(cfg.balance_lambda)
        probe_observation = probe_env.reset(probe)
        probe_graph = build_state_graph(probe, probe_observation, self.schema, cfg.top_k, action_time_features=cfg.action_time_features)
        self.model = HeteroActorCritic(
            probe_graph.vehicle_x.shape[1],
            probe_graph.task_x.shape[1],
            cfg.ppo.hidden_size,
            cfg.ppo.message_passing_layers,
            candidate_feature_size=probe_graph.candidate_attr.shape[1],
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.ppo.learning_rate)
        self.ppo = PPO(
            self.model,
            self.optimizer,
            self.schema,
            top_k=cfg.top_k,
            clip_ratio=cfg.ppo.clip_ratio,
            entropy_coefficient=cfg.ppo.entropy_coefficient,
            value_coefficient=cfg.ppo.value_coefficient,
            max_grad_norm=cfg.ppo.max_grad_norm,
            epochs=cfg.ppo.optimization_epochs,
            minibatch_size=cfg.ppo.minibatch_size,
            action_time_features=cfg.action_time_features,
            target_kl=cfg.ppo.target_kl,
        )
        self.random = random.Random(cfg.seed)
        self.global_update = 0
        self.best_score = float("inf")
        self.resume_stage = None
        self.resume_stage_index = 0
        self.resume_stage_update = 0
        pending_no_improvement: int | None = None
        self.resume_metadata: dict[str, Any] | None = None
        if resume is not None:
            metadata = load_checkpoint(resume, self.model, self.optimizer, device=self.device)
            self.resume_metadata = metadata
            self.global_update = int(metadata["update"])
            self.best_score = float(metadata["best_training_score"])
            self.resume_stage = str(metadata["curriculum_stage"])
            self.resume_stage_index = int(metadata["curriculum_stage_index"])
            self.resume_stage_update = int(metadata["stage_update"])
            self.random.setstate(metadata["trainer_rng_state"])
            pending_no_improvement = metadata.get("training_no_improvement")
        cfg.results_dir.mkdir(parents=True, exist_ok=True)
        cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = cfg.results_dir / "training_metrics.jsonl"
        self.no_improvement = (
            int(pending_no_improvement)
            if pending_no_improvement is not None
            else self._recover_no_improvement(self.resume_stage)
        )
        self.provenance = {
            "config_hash": cfg.normalized_hash,
            "source_hashes": self._source_hashes(),
            "road_hashes": {
                "nodes": hashlib.sha256(cfg.node_json.read_bytes()).hexdigest(),
                "paths": hashlib.sha256(cfg.paths_json.read_bytes()).hexdigest(),
            },
            "cache_fingerprint": _cache_set_hash(cfg.processed_dir),
            "cache_version": "daily_routing_npz_v1",
            "normalization_stats": self.normalization,
            "normalization_hash": self.normalization_hash,
            "code_hashes": _tree_hashes(cfg.project_root / "src"),
        }

    def _load_training_instances(self):
        return load_all_instances(self.cfg.processed_dir)

    def _source_hashes(self):
        return source_hashes(self.cfg)

    def _checkpoint_metadata(
        self, stage: str, stage_index: int, stage_update: int
    ) -> dict[str, Any]:
        return {
            **self.provenance,
            "curriculum_stage": stage,
            "curriculum_stage_index": stage_index,
            "stage_update": stage_update,
            "trainer_rng_state": self.random.getstate(),
            "training_no_improvement": self.no_improvement,
            "update": self.global_update,
            "best_training_score": self.best_score,
        }

    def _recover_no_improvement(self, stage: str | None) -> int:
        if stage is None or not self.metrics_path.exists():
            return 0
        count = 0
        records = []
        for line in self.metrics_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("stage") == stage and "training_total_tardiness" in record:
                records.append(record)
        for record in reversed(records):
            if float(record["training_total_tardiness"]) <= self.best_score:
                break
            count += 1
        return count

    def _collect_episode(self, instance: DailyInstance, buffer: RolloutBuffer) -> float:
        env = VehicleTaskEnv(self.cfg.balance_lambda)
        observation = env.reset(instance)
        template = build_state_graph_template(instance, self.schema)
        done = False
        episode_return = 0.0
        while not done:
            cpu_graph = build_state_graph(
                instance,
                observation,
                self.schema,
                self.cfg.top_k,
                template=template,
                action_time_features=self.cfg.action_time_features,
            )
            graph = cpu_graph.to(self.device)
            with torch.no_grad():
                output = self.model.act(graph)
            next_observation, reward, done, _ = env.step(output.action_index)
            buffer.add(
                instance,
                observation,
                output.action_pair,
                float(output.log_prob.cpu()),
                float(output.value.cpu()),
                reward,
                done,
                graph=cpu_graph,
            )
            episode_return += reward
            observation = next_observation
        return episode_return

    def _training_score(self) -> float:
        frame = evaluate_policy(
            self.model,
            self.training_monitor_instances,
            self.schema,
            top_k=self.cfg.top_k,
            device=self.device,
            deterministic=True,
        )
        frame.to_csv(self.cfg.results_dir / "training_monitor_metrics.csv", index=False)
        return float(frame["total_tardiness"].sum())

    def train(self) -> dict[str, Any]:
        evaluation_every = int(self.cfg.evaluation.get("every_updates", 25))
        stages = self.cfg.curriculum or (
            {"name": "default", "sizes": [10], "max_updates": 1, "episodes_per_update": 1},
        )
        for stage_index, stage in enumerate(stages):
            if stage_index < self.resume_stage_index:
                continue
            stage_name = str(stage["name"])
            if not (stage_index == self.resume_stage_index and self.resume_stage == stage_name):
                self.no_improvement = 0
            print(json.dumps({"event": "stage_start", "stage": stage_name, "global_update": self.global_update}), flush=True)
            started = time.perf_counter()
            start_update = self.resume_stage_update if stage_index == self.resume_stage_index else 0
            for stage_update in range(start_update, int(stage["max_updates"])):
                if (time.perf_counter() - started) / 3600 >= self.cfg.runtime.max_stage_wall_hours:
                    save_checkpoint(
                        self.cfg.checkpoints_dir / "latest.pt",
                        self.model,
                        self.optimizer,
                        self._checkpoint_metadata(stage_name, stage_index, stage_update),
                    )
                    break
                buffer = RolloutBuffer()
                returns = []
                for _episode in range(int(stage["episodes_per_update"])):
                    size_value = self.random.choice(list(stage["sizes"]))
                    sample_seed = self.random.randrange(2**31)
                    instance = choose_curriculum_instance(
                        self.random,
                        self.training_instances,
                        size_value,
                        sample_seed,
                    )
                    returns.append(self._collect_episode(instance, buffer))
                buffer.finish(self.cfg.ppo.gamma, self.cfg.ppo.gae_lambda)
                stats = self.ppo.update(buffer)
                self.global_update += 1
                record = {
                    "stage": stage_name,
                    "update": self.global_update,
                    "mean_return": sum(returns) / len(returns),
                    "transitions": len(buffer),
                    **stats,
                }
                should_monitor = self.global_update % evaluation_every == 0
                if should_monitor:
                    score = self._training_score()
                    record["training_total_tardiness"] = score
                    if score < self.best_score:
                        self.best_score = score
                        self.no_improvement = 0
                        save_checkpoint(
                            self.cfg.checkpoints_dir / "best_training.pt",
                            self.model,
                            self.optimizer,
                            self._checkpoint_metadata(stage_name, stage_index, stage_update + 1),
                        )
                    else:
                        self.no_improvement += 1
                    print(json.dumps(record), flush=True)
                with self.metrics_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                if (
                    self.global_update % self.cfg.runtime.checkpoint_every_updates == 0
                    or should_monitor
                ):
                    save_checkpoint(
                        self.cfg.checkpoints_dir / "latest.pt",
                        self.model,
                        self.optimizer,
                        self._checkpoint_metadata(stage_name, stage_index, stage_update + 1),
                    )
                if self.no_improvement >= self.cfg.runtime.early_stop_patience_evaluations:
                    break
            save_checkpoint(
                self.cfg.checkpoints_dir / "latest.pt",
                self.model,
                self.optimizer,
                self._checkpoint_metadata(stage_name, stage_index + 1, 0),
            )
            print(json.dumps({"event": "stage_end", "stage": stage_name, "global_update": self.global_update, "best_training_score": self.best_score}), flush=True)
            self.resume_stage_update = 0
        return {"updates": self.global_update, "best_training_score": self.best_score}
