"""Read-only audit of the completed V3.2 run; never execute training/inference."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys


RUN_NAME = "ppo_v32_counterfactual_durable_20261123_001"
SEEDS = [20261122, 20261123, 20261124]
ARMS = "ABCD"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def audit(root: Path, check_checkpoints=False):
    repo = root / "vehicle_task_rl_v2"
    run = root / "runtime/runs" / RUN_NAME
    protocol = read(run / "protocol.json")
    state = read(run / "campaign_state.json")
    summary = read(run / "summary.json")
    amendment = read(run / "budget_amendment_20261123.json")
    identity = protocol["identity"]
    require(state["status"] == summary["status"] == "complete", "Run is not complete")
    require(summary["seeds"] == SEEDS and summary["arms"] == ARMS, "Arms/seeds differ")
    require(summary["fixed_updates_per_seed_arm"] == 190, "Update count differs")
    require(summary["development_days_per_seed_arm"] == 150, "Day count differs")
    for record in (protocol, protocol["config"], state, summary, amendment):
        require(record["test_read"] is record["confirmation_read"] is False,
                "Reserved-cohort flag differs")
    require(protocol["started_epoch"] == state["started_epoch"] == amendment["started_epoch"]
            == 1795367983.0808308, "Original start differs")
    require(protocol["wall_hours"] == amendment["new_wall_hours"] == 144,
            "Amended budget differs")
    require(amendment["original_wall_hours"] == 96, "Original budget differs")
    require(sha256(run / "protocol.json") == amendment["amended_protocol_sha256"],
            "Amended protocol digest differs")
    require(sha256(run / "watch_amended_144h.ps1") == amendment["amended_watchdog_sha256"],
            "Watchdog digest differs")
    sources = identity["source_files_sha256"]
    for rel, digest in sources.items():
        require(sha256(repo / rel) == digest, f"Frozen source mismatch: {rel}")
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    require(source_digest == identity["source_sha"], "Aggregate source identity differs")
    data = repo / "data/synthetic/real_templates_day_v32_20261113"
    require(sha256(data / "manifest.json") == identity["manifest_sha"], "Manifest differs")
    require(sha256(data / "normalization.json") == identity["normalization_sha"],
            "Normalization differs")
    manifest = read(data / "manifest.json")
    for rel, digest in manifest["files"].items():
        require(sha256(repo / rel) == digest, f"Sealed data file mismatch: {rel}")
    dev_ids = sorted(row["instance_id"] for row in manifest["records"]
                     if row["cohort"] == "development")
    require(len(dev_ids) == len(set(dev_ids)) == 150, "DEVELOPMENT identity/count differs")
    gate = root / "runtime/runs/ppo_v32_counterfactual_20261122_001"
    screen = read(gate / "screen_result.json")
    gate_protocol = read(gate / "protocol.json")
    require(sha256(gate / "screen_result.json") == protocol["screen"]["sha256"],
            "Screen result digest differs")
    require(screen["status"] == "pass" and screen["screen_updates"] == 20,
            "Screen status differs")
    require(screen["test_read"] is screen["confirmation_read"] is False,
            "Screen reserved flags differ")
    require(gate_protocol["config"] == protocol["config"], "Screen/formal configuration differs")
    raw_lines = (run / "formal_updates.jsonl").read_bytes().splitlines(keepends=True)
    require(len(raw_lines) == 2280 and all(line.endswith(b"\n") for line in raw_lines),
            "Journal line count or termination differs")
    journal = [json.loads(line) for line in raw_lines]
    expected = [(seed, update, arm) for seed in SEEDS for update in range(1, 191) for arm in ARMS]
    require([(row["seed"], row["update"], row["arm"]) for row in journal] == expected,
            "Journal has gaps, duplicates or ordering differences")
    deadline = protocol["started_epoch"] + 144 * 3600
    require(max(row["committed_at_epoch"] for row in journal) < deadline - 8 * 3600,
            "Training exceeded cutoff")
    require(state["completed_epoch"] < deadline, "Completion exceeded budget")
    expected_files = {f"seed-{seed}-arm-{arm}.json" for seed in SEEDS for arm in ARMS}
    require({p.name for p in (run / "development").iterdir() if p.is_file()} == expected_files,
            "DEVELOPMENT file set differs")
    means = {}
    model_digests = {}
    for seed in SEEDS:
        for arm in ARMS:
            payload = read(run / "development" / f"seed-{seed}-arm-{arm}.json")
            require(payload["seed"] == seed and payload["arm"] == arm, "Payload identity differs")
            require(payload["manifest_sha"] == identity["manifest_sha"] and
                    payload["source_sha"] == identity["source_sha"], "Result identity differs")
            require(payload["test_read"] is payload["confirmation_read"] is False,
                    "Result reserved flags differ")
            rows = payload["rows"]
            require([row["instance_id"] for row in rows] == dev_ids, "Result day IDs differ")
            for row in rows:
                require(row["completed"] is True, "Incomplete day")
                require(math.isfinite(row["total_tardiness_min"]) and
                        math.isfinite(row["max_completion_min"]), "Nonfinite result")
                require(row["within_720"] is (row["max_completion_min"] <= 720.0),
                        "Within-720 flag differs")
                require(len(row["action_pairs"]) == int(row["instance_id"].split("-")[2]),
                        "Action count differs from scale")
            key = f"{seed}-{arm}"
            means[key] = sum(row["total_tardiness_min"] for row in rows) / 150
            model_digests[key] = payload["model_sha"]
            require(abs(means[key] - summary["mean_tardiness_min"][key]) < 1e-8,
                    "Summary mean differs")
            require(sum(row["within_720"] for row in rows) == summary["within_720_count"][key] == 150,
                    "Within-720 count differs")
    checkpoint_checks = {"performed": False}
    if check_checkpoints:
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, str(repo / "src"))
        from vehicle_task_rl.rebuild.v32_durable_state import load_checkpoint, verify_journal
        for index, seed in enumerate(SEEDS, 1):
            bundle = load_checkpoint(run / "checkpoints" / f"seed-{seed}", seed=seed,
                                     manifest_sha=identity["manifest_sha"],
                                     source_sha=identity["source_sha"])
            require(bundle is not None and bundle["update"] == 190, "Checkpoint update differs")
            require(bundle["journal_sha256"] == hashlib.sha256(
                b"".join(raw_lines[:index * 190 * 4])).hexdigest(), "Checkpoint journal differs")
            for arm in ARMS:
                digest = hashlib.sha256()
                for name, tensor in sorted(bundle["models"][arm].items()):
                    require(isinstance(tensor, torch.Tensor) and bool(torch.isfinite(tensor).all()),
                            "Nonfinite/non-tensor model state")
                    digest.update(name.encode("utf-8"))
                    digest.update(str(tuple(tensor.shape)).encode("ascii"))
                    digest.update(str(tensor.dtype).encode("ascii"))
                    digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                require(digest.hexdigest() == model_digests[f"{seed}-{arm}"], "Model digest differs")
            require(sha256(run / "checkpoints" / f"seed-{seed}" / "latest.pt") ==
                    sha256(run / "checkpoints" / f"seed-{seed}" / "previous.pt"),
                    "Checkpoint mirror differs")
        verify_journal(run / "formal_updates.jsonl", {seed: 190 for seed in SEEDS})
        checkpoint_checks = {"performed": True, "all_12_model_digests_match": True,
                             "all_tensors_finite": True, "cpu_only": True}
    old = read(root / "historical_comparison/ppo_v32_20261113/summary.json")
    old_final = read(root / "historical_comparison/ppo_v32_20261113/development_final.json")
    require([row["instance_id"] for row in old_final["policy_rows"]] == dev_ids,
            "Historical comparison used different days")
    require(old["dataset_manifest_sha256"] == identity["manifest_sha"], "Old dataset differs")
    averages = {arm: sum(means[f"{seed}-{arm}"] for seed in SEEDS) / 3 for arm in ARMS}
    return {"status": "pass", "frozen_source_files": len(sources),
            "sealed_dataset_files_hashed": len(manifest["files"]),
            "journal_lines": len(journal), "updates_per_seed_arm": 190,
            "development_files": 12, "development_days_per_file": 150,
            "within_720_each_file": 150, "mean_tardiness_by_seed_arm": means,
            "mean_tardiness_three_seeds": averages, "checkpoint_checks": checkpoint_checks,
            "historical_mean_tardiness": old["final_development"]["mean_total_tardiness_min"],
            "historical_selected_update": old["selected_update"],
            "reserved_instances_deserialized": False, "training_started": False,
            "inference_started": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-checkpoints", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(Path(__file__).resolve().parents[1], args.check_checkpoints),
                     ensure_ascii=False, indent=2))
