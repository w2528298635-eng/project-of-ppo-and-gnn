"""Independent-process CPU replay of frozen BC4 on TRAIN and used VAL only."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.rebuild.legacy_audit import load_bc4_for_audit
from vehicle_task_rl.rebuild.stage_a import evaluate_greedy, select_pilot
from vehicle_task_rl.synthetic.day_audit import load_day_instances


NEAR_TIE_IDS = ("train-60-000", "validation-60-001", "validation-60-005")


def replay_day(day, model, schema, config):
    template = build_state_graph_template(day, schema)
    logit_bytes = hashlib.sha256()
    candidate_counts = []

    def predict(instance, observation, actions):
        graph = build_state_graph(instance, observation, schema, config.top_k,
                                  template=template,
                                  action_time_features=config.action_time_features)
        if not np.array_equal(graph.action_pairs, actions):
            raise ValueError("graph action support or order differs from environment")
        with torch.no_grad():
            logits, value = model(graph.to("cpu"))
        if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(value).all()):
            raise ValueError("nonfinite BC4 logits or value")
        values = logits.reshape(-1).detach().cpu().contiguous().numpy()
        candidate_counts.append(len(values))
        logit_bytes.update(values.tobytes())
        return values

    result = evaluate_greedy(day, predict)
    if len(candidate_counts) != day.n_tasks or not math.isfinite(result["total_tardiness_min"]):
        raise ValueError("incomplete BC4 day replay")
    actions = json.dumps(result["action_pairs"], separators=(",", ":")).encode("utf-8")
    return {"instance_id": day.instance_id, "completed": result["completed"],
            "within_720": result["within_720"],
            "makespan_min": result["makespan_min"],
            "total_tardiness_min": result["total_tardiness_min"],
            "action_pairs_sha256": hashlib.sha256(actions).hexdigest(),
            "logits_stream_sha256": logit_bytes.hexdigest(),
            "steps": len(candidate_counts),
            "min_candidates": min(candidate_counts), "max_candidates": max(candidate_counts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, required=True, choices=(1, 2))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    budget = json.loads((root / "diagnostics/ppo_rebuild_20261108/budget.json").read_text(
        encoding="utf-8"))
    if budget["stage"] != "A" or budget["status"] != "active":
        raise ValueError("Stage A is not active")
    protocol = json.loads((root / "diagnostics/ppo_rebuild_20261108/pilot_protocol.json").read_text(
        encoding="utf-8"))
    if protocol["seed"] != 20261108 or protocol["days_per_task_count"] != 30:
        raise ValueError("pilot protocol changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    model, schema, seal = load_bc4_for_audit(config, device="cpu")
    train = load_day_instances(config.processed_dir, "train")
    validation = load_day_instances(config.processed_dir, "validation")
    pilot = select_pilot(train, seed=protocol["seed"],
                         count_per_scale={60: 30, 80: 30, 100: 30})
    by_id = {day.instance_id: day for day in train + validation}
    ids = list(dict.fromkeys(NEAR_TIE_IDS + tuple(
        next(day.instance_id for day in pilot if day.n_tasks == scale)
        for scale in (60, 80, 100))))
    rows = [replay_day(by_id[identity], model, schema, config) for identity in ids]
    print(json.dumps({"repeat": args.repeat, "device": "cpu",
                      "torch_version": torch.__version__,
                      "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                      "parent_sha256": seal["parent_sha256"],
                      "historical_source_file_count": seal["historical_source_file_count"],
                      "stored_manifest_sha256": seal["stored_approval"]["manifest_hash"],
                      "test_days_read": False, "rows": rows},
                     sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
