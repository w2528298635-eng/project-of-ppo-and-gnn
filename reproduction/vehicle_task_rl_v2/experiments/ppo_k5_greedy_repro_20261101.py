"""One-hour, inference-only replay of sealed BC4 on three preselected days."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments import ppo_paired_advantage_20261013 as prior
from experiments import ppo_fullpool_longrun_20261024 as legacy
from experiments.critic_probe.runner import atomic_json
from experiments.critic_probe.trajectory import REWARD_SCALE, sha
from experiments.ppo_first_multi_alt_offline_loader_20261017 import load_sealed_bc4
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.synthetic.day_audit import load_day_instances


RUN = "ppo_k5_greedy_repro_20261101"
EPOCH = 1793482843
DEADLINE = EPOCH + 3600
NO_NEW_COMPUTE = DEADLINE - 600
PARENT_SHA = legacy.PARENT_SHA
DAY_IDS = ("train-60-000", "validation-60-001", "validation-60-005")
REPEATS = (("cuda", 1), ("cuda", 2), ("cuda", 3), ("cpu", 1), ("cpu", 2))
GRAPH_FIELDS = ("vehicle_x", "task_x", "candidate_index", "candidate_attr",
                "successor_index", "successor_attr", "vehicle_batch",
                "task_batch", "action_batch", "action_pairs")


def _hash_graph(graph) -> str:
    digest = hashlib.sha256()
    for name in GRAPH_FIELDS:
        array = getattr(graph, name)
        if isinstance(array, torch.Tensor):
            array = array.detach().cpu().contiguous().numpy()
        digest.update(name.encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _first_difference(a: dict, b: dict, field: str):
    if len(a["steps"]) != len(b["steps"]):
        raise ValueError("Incomplete day replay")
    for index, (left, right) in enumerate(zip(a["steps"], b["steps"])):
        if left["graph_sha256"] != right["graph_sha256"]:
            if all(a["steps"][i]["action_pair"] == b["steps"][i]["action_pair"]
                   for i in range(index)):
                raise ValueError("Same action prefix produced a different graph")
            return None
        if left[field] != right[field]:
            return index
    return None


def compare_day(rows: list[dict]) -> dict:
    """Compare common prefixes; never compare logits after paths diverge."""
    if len(rows) != 5 or [row.get("device") for row in rows] != [
            "cuda", "cuda", "cuda", "cpu", "cpu"]:
        raise ValueError("Three CUDA and two CPU complete replays required")
    if any(not row.get("steps") for row in rows):
        raise ValueError("Empty day replay")
    cuda_flip, cuda_logit, cross_flip, cpu_flip = [], [], [], []
    for i in range(3):
        for j in range(i + 1, 3):
            cuda_flip.append(_first_difference(rows[i], rows[j], "action_pair"))
            cuda_logit.append(_first_difference(rows[i], rows[j], "logits_sha256"))
    for i in range(3):
        for j in range(3, 5):
            cross_flip.append(_first_difference(rows[i], rows[j], "action_pair"))
    cpu_flip.append(_first_difference(rows[3], rows[4], "action_pair"))
    earliest = lambda values: min((value for value in values if value is not None),
                                  default=None)
    return {"cuda_first_action_flip": earliest(cuda_flip),
            "cuda_first_logit_difference": earliest(cuda_logit),
            "cpu_cuda_first_action_flip": earliest(cross_flip),
            "cpu_first_action_flip": earliest(cpu_flip)}


def _inputs(root: Path, config, manifest: dict) -> dict:
    records = {row["instance_id"]: row for row in manifest["records"]}
    selected = [root / "configs/train_day_v2.yaml",
                Path(config.checkpoints_dir) / "best_validation.pt",
                Path(config.processed_dir) / "manifest.json",
                Path(config.processed_dir) / "normalization.json",
                root / "checkpoints/ppo_step_size_20261031/control_lr3e5/endpoints.json",
                root / "checkpoints/ppo_step_size_20261031/low_lr1e5/endpoints.json",
                root / "results/ppo_step_size_20261031/summary.json"]
    for identity in DAY_IDS:
        row = records[identity]
        selected.append(Path(config.processed_dir) / row["instance_path"])
    selected.extend(root / name for name in (
        "src/vehicle_task_rl/models/actor_critic.py",
        "src/vehicle_task_rl/models/relational.py",
        "src/vehicle_task_rl/graph/state_graph.py",
        "src/vehicle_task_rl/env/scheduling.py",
        "experiments/ppo_successor_breadth_adapter_20261030.py",
        "experiments/ppo_k5_greedy_repro_20261101.py"))
    return {str(path.resolve()): sha(path) for path in selected}


def replay(root: Path, device: str, repeat: int) -> dict:
    if (device, repeat) not in REPEATS:
        raise ValueError("Only the five frozen replay processes are allowed")
    if not EPOCH <= time.time() < NO_NEW_COMPUTE:
        raise TimeoutError("One-hour diagnostic computation window expired")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Existing CUDA unavailable")
    root = Path(root).resolve()
    torch.set_num_threads(2)
    legacy.seed_runtime(30103001)
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    manifest = json.loads((Path(config.processed_dir) / "manifest.json").read_text(encoding="utf-8"))
    before = _inputs(root, config, manifest)
    if before[str((Path(config.checkpoints_dir) / "best_validation.pt").resolve())] != PARENT_SHA:
        raise ValueError("Sealed BC4 parent changed")
    model, schema, _ = load_sealed_bc4(
        config, Path(config.checkpoints_dir) / "best_validation.pt", PARENT_SHA, device)
    train = {day.instance_id: day for day in load_day_instances(config.processed_dir, "train")
             if day.instance_id in DAY_IDS}
    val = {day.instance_id: day for day in load_day_instances(config.processed_dir, "validation")
           if day.instance_id in DAY_IDS}
    bank = {**train, **val}
    if set(bank) != set(DAY_IDS):
        raise ValueError("Frozen TRAIN/VAL day selection changed")
    days = []
    for identity in DAY_IDS:
        day = bank[identity]
        env = prior._env()
        observation = env.reset(day)
        template = build_state_graph_template(day, schema)
        steps, total_reward, done = [], 0.0, False
        for number in range(day.n_tasks):
            if time.time() >= NO_NEW_COMPUTE:
                raise TimeoutError("No new computation in reserved safety tail")
            graph = build_state_graph(day, observation, schema, 5,
                                      template=template, action_time_features=True)
            if not np.array_equal(graph.action_pairs, env.feasible_actions()):
                raise ValueError("Action support/order changed")
            graph_hash = _hash_graph(graph)
            with torch.no_grad():
                logits, value = model(graph.to(device))
            logits = logits.reshape(-1)
            if (len(logits) != len(graph.action_pairs)
                    or not bool(torch.isfinite(logits).all())
                    or not bool(torch.isfinite(value).all())):
                raise FloatingPointError("Nonfinite or malformed logits/value")
            values = logits.detach().cpu().contiguous().numpy()
            chosen = int(torch.argmax(logits).item())
            top = torch.topk(logits, k=min(2, len(logits))).values
            gap = float(top[0] - top[1]) if len(top) == 2 else None
            pair = [int(x) for x in graph.action_pairs[chosen]]
            steps.append({"step": number, "graph_sha256": graph_hash,
                          "logits_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                          "top_two_gap": gap, "action_pair": pair,
                          "action_index": chosen, "candidate_count": len(values)})
            observation, reward, done, _ = env.step(chosen)
            total_reward += reward
        metrics = asdict(compute_metrics(env))
        if (not done or env.remaining_mask.any() or metrics["makespan"] > 720 + 1e-8
                or sorted(step["action_pair"][1] for step in steps) != list(range(day.n_tasks))
                or env.blocked_candidate_count != 0
                or not math.isclose(-total_reward * REWARD_SCALE,
                                    metrics["total_tardiness"], abs_tol=1e-7)):
            raise ValueError("Incomplete/over720/inconsistent greedy replay")
        days.append({"instance_id": identity, "device": device,
                     "metrics": metrics, "complete": True, "steps": steps})
    if _inputs(root, config, manifest) != before:
        raise ValueError("Parent, input, old result, or source bytes changed during replay")
    return {"run": RUN, "device": device, "repeat": repeat,
            "parent_sha256": PARENT_SHA, "input_hashes": before,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "days": days, "test_days_read": False, "training_started": False,
            "created_utc": time.time()}


def finalize(root: Path) -> dict:
    root = Path(root).resolve()
    stage = root / "diagnostics" / RUN
    if not EPOCH <= time.time() < DEADLINE:
        raise TimeoutError("Original one-hour diagnostic deadline expired")
    rows = []
    for device, repeat in REPEATS:
        path = stage / f"{device}-{repeat}.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        if (row.get("run") != RUN or row.get("device") != device
                or row.get("repeat") != repeat or row.get("parent_sha256") != PARENT_SHA
                or row.get("test_days_read") is not False
                or row.get("training_started") is not False
                or [day["instance_id"] for day in row.get("days", [])] != list(DAY_IDS)
                or any(day.get("complete") is not True for day in row["days"])):
            raise ValueError("Incomplete or wrong replay process")
        rows.append(row)
    if any(row["input_hashes"] != rows[0]["input_hashes"] for row in rows[1:]):
        raise ValueError("Input/source hashes differ across processes")
    for name, expected in rows[0]["input_hashes"].items():
        if sha(Path(name)) != expected:
            raise ValueError("Protected input/source/old-result changed after replay")
    comparisons = {}
    for day_index, identity in enumerate(DAY_IDS):
        comparisons[identity] = compare_day([{
            "device": row["device"], "steps": row["days"][day_index]["steps"]}
            for row in rows])
    status = ("cuda_choice_variation" if any(
        value["cuda_first_action_flip"] is not None for value in comparisons.values())
        else "device_choice_variation" if any(
            value["cpu_cuda_first_action_flip"] is not None for value in comparisons.values())
        else "no_choice_divergence_reproduced")
    result = {"run": RUN, "status": status, "complete": True,
              "epoch": EPOCH, "deadline": DEADLINE,
              "elapsed_seconds": time.time() - EPOCH,
              "parent_sha256": PARENT_SHA, "days": comparisons,
              "process_files_sha256": {f"{device}-{repeat}": sha(stage / f"{device}-{repeat}.json")
                                        for device, repeat in REPEATS},
              "test_days_read": False, "training_started": False,
              "old_stage_status_unchanged": True}
    if not result["elapsed_seconds"] < 3600:
        raise TimeoutError("One-hour budget exhausted before publication")
    if (stage / "summary.json").exists():
        raise FileExistsError("Diagnostic already finalized")
    atomic_json(stage / "summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("replay", "finalize"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--repeat", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "finalize":
        print(json.dumps(finalize(root), sort_keys=True))
    else:
        stage = root / "diagnostics" / RUN
        path = stage / f"{args.device}-{args.repeat}.json"
        if path.exists():
            raise FileExistsError("Frozen process output already exists")
        result = replay(root, args.device, args.repeat)
        atomic_json(path, result)
        print(json.dumps({"device": args.device, "repeat": args.repeat,
                          "days": len(result["days"]), "path": str(path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
