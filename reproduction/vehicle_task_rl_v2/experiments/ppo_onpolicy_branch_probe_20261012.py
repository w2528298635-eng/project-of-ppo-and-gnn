"""Throwaway TRAIN-only probe: fixed first actions, stochastic frozen-BC suffixes.

This is not PPO training, a counterfactual Q estimate, or a TEST evaluation.
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments.critic_probe.runner import atomic_json
from experiments.critic_probe.trajectory import REWARD_SCALE, load_frozen_parent, sha
from experiments.ppo_action_branch_audit_20261010 import restore_prefix, state_signature
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.training.teachers import pair_action_index


RUN = "ppo_onpolicy_branch_probe_20261012"
START = 1791798985
DEADLINE = START + 7200
RESERVE = 600
PARENT_SHA = "4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3"
REPLICATES = 4


def paired_seed(pair_index: int, replicate: int) -> int:
    if type(pair_index) is not int or pair_index < 0 or type(replicate) is not int or not 0 <= replicate < REPLICATES:
        raise ValueError("Invalid paired seed coordinate")
    return 12102000 + pair_index * 100 + replicate


def validate_pair_row(row):
    if (row.get("complete") is not True or not str(row.get("instance_id", "")).startswith("train-")
        or type(row.get("step")) is not int or not 0 <= row["step"] < row.get("scale", 0)):
        raise ValueError("A complete TRAIN pair is required")
    step = row["step"]
    for branch, first in (("original", "original_action"), ("alternative", "alternative_action")):
        actions = row[branch]["actions"]
        if (len(actions) != row["scale"] or actions[step] != row[first]
            or any(len(a) != 2 or any(type(x) is not int for x in a) for a in actions)
            or not math.isfinite(float(row[branch]["total_tardiness"]))):
            raise ValueError("Malformed complete branch")
    if row["original"]["actions"][:step] != row["alternative"]["actions"][:step]:
        raise ValueError("Branches do not share the same prefix")
    if row["original_action"] == row["alternative_action"]:
        raise ValueError("First actions must differ")
    return row


def choose_non_ties(named_rows):
    selected = []
    for name, row in named_rows:
        validate_pair_row(row)
        a = float(row["original"]["total_tardiness"])
        b = float(row["alternative"]["total_tardiness"])
        if abs(a - b) > 1e-8:
            selected.append((name, row))
    return selected


def stochastic_branch(model, day, schema, prefix, first, seed, expected_signature, should_stop):
    env, obs, total = restore_prefix(day, prefix, should_stop)
    if state_signature(env) != expected_signature:
        raise ValueError("Paired prefix state changed")
    template = build_state_graph_template(day, schema)
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    actions = [list(x) for x in prefix]
    suffix = 0.0
    pair = list(first)
    done = False
    while env.remaining_mask.any():
        if should_stop():
            raise TimeoutError("Incomplete stochastic branch")
        if len(actions) > len(prefix):
            graph = build_state_graph(day, obs, schema, 5, template=template, action_time_features=True)
            if not np.array_equal(graph.action_pairs, env.feasible_actions()):
                raise ValueError("Candidate order changed")
            logits, value = model(graph.to(device))
            if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
                raise ValueError("Nonfinite frozen policy distribution")
            probs = torch.softmax(logits.reshape(-1), dim=0)
            index = int(torch.multinomial(probs, 1, generator=generator).item())
            pair = [int(x) for x in graph.action_pairs[index]]
        obs, reward, done, _ = env.step(pair_action_index(env, tuple(pair)))
        total += reward
        suffix += reward
        actions.append(pair)
    metrics = asdict(compute_metrics(env))
    if (not done or len(actions) != day.n_tasks
        or sorted(x[1] for x in actions) != list(range(day.n_tasks))
        or metrics["makespan"] > 720 + 1e-8
        or not math.isclose(-total * REWARD_SCALE, metrics["total_tardiness"], abs_tol=1e-7)):
        raise ValueError("Incomplete, unsafe, or inconsistent full day")
    return {"total_tardiness": metrics["total_tardiness"], "makespan": metrics["makespan"],
            "total_reward": total, "suffix_return": suffix, "actions": actions, "complete": True}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run(root):
    root = Path(root).resolve()
    source = root / "results/ppo_early_feedback_20261011/gate_preflight_corrected"
    output = root / "results" / RUN
    if output.exists():
        raise FileExistsError("One formal probe only; no retry or overwrite")
    output.mkdir(parents=True)
    summary = {"run": RUN, "complete": False, "status": "running", "pairs_completed": 0,
               "branches_completed": 0, "training_calls": 0, "val_or_test_calls": 0}
    atomic_json(output / "summary.json", summary)
    should_stop = lambda: time.time() >= DEADLINE - RESERVE
    try:
        if should_stop():
            raise TimeoutError("Insufficient approved time")
        named = []
        source_hashes = {}
        for index in range(24):
            name = f"pair-{index:02d}.json"
            path = source / name
            source_hashes[name] = sha(path)
            named.append((name, _read(path)))
        selected = choose_non_ties(named)
        if len(selected) != 13 or len({row["instance_id"] for _, row in selected}) > 12:
            raise ValueError("Frozen 13-pair exposure differs")
        cfg = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
        parent_path = cfg.checkpoints_dir / "best_validation.pt"
        protocol = {"run": RUN, "start": START, "deadline": DEADLINE,
                    "parent_sha256": PARENT_SHA, "source_pair_sha256": source_hashes,
                    "selected_pairs": [name for name, _ in selected],
                    "selection": "all 13 non-ties in 24 sealed TRAIN deterministic branch pairs; no outcome selection",
                    "replicates_per_first_action": REPLICATES, "same_seed_for_both_first_actions": True,
                    "continuation": "stochastic frozen BC4; forced original/alternative first action; full guarded day",
                    "training_calls": 0, "val_or_test_calls": 0,
                    "interpretation": "exploratory deterministic-vs-stochastic sign stability only; no causal/PPO gain claim"}
        atomic_json(output / "protocol.json", protocol)
        torch.set_num_threads(2)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, schema, _ = load_frozen_parent(cfg, parent_path, PARENT_SHA, device)
        weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if len(weights) != 66:
            raise ValueError("Expected finite BC4 66-tensor parent")
        days = {day.instance_id: day for day in load_day_instances(cfg.processed_dir, "train")}
        results = []
        with torch.no_grad():
            for index, (name, row) in enumerate(selected):
                if should_stop():
                    raise TimeoutError("Before complete paired branch")
                day = days[row["instance_id"]]
                if day.split != DatasetSplit.TRAIN or day.n_tasks != row["scale"]:
                    raise ValueError("TRAIN day identity differs")
                prefix = [tuple(action) for action in row["original"]["actions"][:row["step"]]]
                env, _, _ = restore_prefix(day, prefix, should_stop)
                signature = state_signature(env)
                replicate_rows = []
                for replicate in range(REPLICATES):
                    seed = paired_seed(index, replicate)
                    original = stochastic_branch(model, day, schema, prefix, row["original_action"], seed, signature, should_stop)
                    alternative = stochastic_branch(model, day, schema, prefix, row["alternative_action"], seed, signature, should_stop)
                    replicate_rows.append({"replicate": replicate, "seed": seed, "original": original,
                                           "alternative": alternative,
                                           "delta_alt_minus_original": alternative["total_tardiness"] - original["total_tardiness"]})
                deterministic_delta = (float(row["alternative"]["total_tardiness"])
                                       - float(row["original"]["total_tardiness"]))
                result = {"source_pair": name, "instance_id": day.instance_id, "step": row["step"],
                          "deterministic_delta_alt_minus_original": deterministic_delta,
                          "replicates": replicate_rows, "complete": True}
                atomic_json(output / name, result)
                results.append(result)
                summary.update(pairs_completed=len(results), branches_completed=len(results) * REPLICATES * 2)
                atomic_json(output / "summary.json", summary)
                print(json.dumps({"event": "complete_pair", "count": len(results), "elapsed": time.time()-START}), flush=True)
        if (should_stop() or sha(parent_path) != PARENT_SHA
            or {name: sha(source / name) for name in source_hashes} != source_hashes
            or any(not torch.equal(weights[k], v) for k, v in model.state_dict().items())
            or any(p.grad is not None for p in model.parameters())):
            raise ValueError("Deadline or frozen input/weight identity changed")
        comparisons = []
        for result in results:
            old = result["deterministic_delta_alt_minus_original"]
            deltas = [r["delta_alt_minus_original"] for r in result["replicates"]]
            comparisons.append({"source_pair": result["source_pair"], "deterministic_delta": old,
                                "stochastic_mean_delta": sum(deltas)/REPLICATES,
                                "matching_replicates": sum(math.copysign(1, x) == math.copysign(1, old) for x in deltas if abs(x)>1e-8),
                                "zero_replicates": sum(abs(x)<=1e-8 for x in deltas)})
        aggregate = {"pair_count": 13, "branch_count": 104,
                     "mean_sign_matches": sum(math.copysign(1, x["stochastic_mean_delta"]) == math.copysign(1, x["deterministic_delta"])
                                              for x in comparisons if abs(x["stochastic_mean_delta"])>1e-8),
                     "mean_ties": sum(abs(x["stochastic_mean_delta"])<=1e-8 for x in comparisons),
                     "per_pair": comparisons, "cause_proven": False, "ppo_gain_claim": False}
        atomic_json(output / "aggregate.json", aggregate)
        summary.update(status="complete", complete=True, safety_verified=True,
                       parent_sha256=PARENT_SHA, aggregate_sha256=sha(output / "aggregate.json"))
        atomic_json(output / "summary.json", summary)
        return 0
    except BaseException as exc:
        summary.update(status="failed_no_comparison", complete=False,
                       error=f"{type(exc).__name__}: {exc}")
        atomic_json(output / "summary.json", summary)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    raise SystemExit(run(args.root))
