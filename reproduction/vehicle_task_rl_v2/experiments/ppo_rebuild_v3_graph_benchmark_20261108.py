"""Single frozen TRAIN-derived day, full-edge V3 graph memory/latency probe."""

import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic
from vehicle_task_rl.rebuild.v3_pilot import assess_candidate, make_candidate
from vehicle_task_rl.rebuild.v3_source import load_train_source


def main():
    root = Path(__file__).resolve().parents[1]
    stage = root / "diagnostics/ppo_rebuild_20261108"
    output = stage / "v3_graph_benchmark.json"
    if output.exists():
        raise FileExistsError("V3 graph benchmark already exists; no silent rerun")
    pilot_path = stage / "v3_pilot_protocol.json"
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    source = load_train_source(ExperimentConfig.load(root / "configs/train_day_v2.yaml"))
    day, trace = make_candidate(source, pilot, instance_id="v3-benchmark-100-high-load",
                                task_count=100, scenario="high_load")
    verdict = assess_candidate(day, trace, pilot)
    if not verdict["accepted"]:
        raise ValueError("frozen TRAIN benchmark day lacks independent witness")
    old_norm = json.loads((root / "data/synthetic/real_templates_day_v2/normalization.json")
                          .read_text(encoding="utf-8"))
    base_schema = FeatureSchema(tuple(sorted({t.required_category for t in source.templates})),
                                tuple(sorted({t.task_type for t in source.templates})),
                                old_norm["continuous_mean"], old_norm["continuous_std"])
    schema = V3GraphSchema(base_schema,
                           tuple(sorted({t.minimum_tonnage for t in source.templates})))
    env = VehicleTaskEnv(balance_lambda=0)
    observation = env.reset(day)
    build_start = time.perf_counter()
    graph = build_v3_state_graph(day, observation, schema)
    build_seconds = time.perf_counter() - build_start
    if len(graph.base.action_pairs) != len(env.feasible_actions()):
        raise ValueError("V3 graph dropped legal actions")
    if not torch.cuda.is_available():
        raise RuntimeError("RTX CUDA device unavailable for Stage B memory gate")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(20261108)
    device = torch.device("cuda:0")
    model = V3ActorCritic(graph.base.vehicle_x.shape[1], graph.base.task_x.shape[1],
                          graph.context.shape[1], hidden_size=128, layers=2).to(device)
    graph = graph.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(4):
        started = time.perf_counter()
        model.zero_grad(set_to_none=True)
        logits, value = model(graph)
        loss = logits.square().mean() + value.square()
        loss.backward()
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - started)
        if not torch.isfinite(logits).all() or not torch.isfinite(value):
            raise ValueError("V3 benchmark produced nonfinite prediction")
    report = {"status": "complete", "instance_id": day.instance_id,
              "source_provenance": source.provenance,
              "pilot_protocol_sha256": file_sha256(pilot_path),
              "task_count": day.n_tasks,
              "legal_action_count": len(graph.base.action_pairs),
              "full_compatible_successor_edges": graph.base.successor_index.shape[1],
              "graph_build_cpu_seconds": build_seconds,
              "cuda_device": torch.cuda.get_device_name(device),
              "cuda_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
              "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
              "forward_backward_seconds": times,
              "torch_version": torch.__version__,
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
              "optimizer_created": False,
              "training_step_taken": False,
              "old_test_day_contents_read": False}
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
