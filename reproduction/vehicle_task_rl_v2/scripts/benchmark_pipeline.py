"""Benchmark environment, graph, forward, and one-epoch PPO update by task size."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from vehicle_task_rl.algorithms.ppo import PPO, RolloutBuffer
from vehicle_task_rl.config import ExperimentConfig, seed_everything
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.instances.sampling import sample_training_instance
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.training.trainer import load_feature_schema, load_instances


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sizes", nargs="+", type=int, default=[10, 50, 100, 200])
    args = parser.parse_args()
    cfg = ExperimentConfig.load(args.config)
    seed_everything(cfg.seed)
    device = torch.device(args.device)
    instances = load_instances(cfg.processed_dir, "train")
    source = max(instances, key=lambda value: value.n_tasks)
    schema, _, _ = load_feature_schema(cfg.processed_dir / "normalization.json")
    results = []
    for size in args.sizes:
        instance = sample_training_instance(source, min(size, source.n_tasks), cfg.seed + size)
        env = VehicleTaskEnv(cfg.balance_lambda)
        observation = env.reset(instance)
        started = time.perf_counter()
        template = build_state_graph_template(instance, schema)
        template_seconds = time.perf_counter() - started
        started = time.perf_counter()
        graph = build_state_graph(
            instance, observation, schema, cfg.top_k, template=template
        )
        graph_seconds = time.perf_counter() - started
        model = HeteroActorCritic(
            graph.vehicle_x.shape[1], graph.task_x.shape[1], cfg.ppo.hidden_size, cfg.ppo.message_passing_layers
        ).to(device)
        graph_device = graph.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            output = model.act(graph_device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        forward_seconds = time.perf_counter() - started
        started = time.perf_counter()
        env.step(output.action_index)
        env_step_seconds = time.perf_counter() - started

        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ppo.learning_rate)
        buffer = RolloutBuffer()
        observation = env.reset(instance)
        done = False
        while not done:
            cpu_graph = build_state_graph(
                instance,
                observation,
                schema,
                cfg.top_k,
                template=template,
            )
            current = cpu_graph.to(device)
            with torch.no_grad():
                action = model.act(current)
            next_observation, reward, done, _ = env.step(action.action_index)
            buffer.add(
                instance,
                observation,
                action.action_pair,
                float(action.log_prob.cpu()),
                float(action.value.cpu()),
                reward,
                done,
                graph=cpu_graph,
            )
            observation = next_observation
        buffer.finish(cfg.ppo.gamma, cfg.ppo.gae_lambda)
        ppo = PPO(
            model,
            optimizer,
            schema,
            top_k=cfg.top_k,
            epochs=1,
            minibatch_size=cfg.ppo.minibatch_size,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        ppo.update(buffer)
        if device.type == "cuda":
            torch.cuda.synchronize()
        update_one_epoch_seconds = time.perf_counter() - started
        results.append(
            {
                "requested_size": size,
                "actual_size": instance.n_tasks,
                "template_seconds": template_seconds,
                "env_step_seconds": env_step_seconds,
                "graph_seconds": graph_seconds,
                "forward_seconds": forward_seconds,
                "ppo_one_epoch_seconds": update_one_epoch_seconds,
                "estimated_four_epoch_seconds": 4 * update_one_epoch_seconds,
                "cuda_peak_memory_mb": (
                    torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
                ),
            }
        )
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    target = cfg.results_dir / "pipeline_benchmark.json"
    target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
