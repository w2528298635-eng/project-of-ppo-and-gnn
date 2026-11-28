"""Run the frozen, model-blind 90-day V3 pilot with an atomic attempt ledger."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v3_pilot import assess_candidate, make_candidate
from vehicle_task_rl.rebuild.v3_source import load_train_source


STAGE = Path("diagnostics/ppo_rebuild_20261108")


def atomic_json(path: Path, value):
    if path.exists():
        raise FileExistsError(f"pilot output must not overwrite an existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def main():
    root = Path(__file__).resolve().parents[1]
    stage = root / STAGE
    protocol_path = stage / "v3_pilot_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
    if (protocol.get("status") != "frozen_before_pilot" or
            budget.get("stage") != "B" or budget.get("status") != "active"):
        raise ValueError("V3 pilot not frozen or Stage B not active")
    ledger_path = stage / "v3_pilot_attempts.json"
    summary_path = stage / "v3_pilot_summary.json"
    if ledger_path.exists() or summary_path.exists():
        raise FileExistsError("V3 pilot has already started; no silent rerun")
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    source = load_train_source(config)
    ledger = {"protocol_sha256": file_sha256(protocol_path),
              "source_provenance": source.provenance,
              "status": "in_progress", "attempts": [],
              "old_test_day_contents_read": False,
              "model_loaded_or_evaluated": False}
    latest = stage / "v3_pilot_progress.json"
    if latest.exists():
        raise FileExistsError("V3 pilot progress exists; no silent rerun")
    counts = defaultdict(int)
    for scale in protocol["task_counts"]:
        for scenario in ("regular", "urgent", "high_load"):
            key = f"{scenario}:{scale}"
            target = protocol["candidate_count_per_scale_scenario"]
            maximum = protocol["maximum_attempts_per_scale_scenario"]
            for attempt in range(maximum):
                if counts[key] >= target:
                    break
                now = time.time()
                active = budget["active_elapsed_seconds"] + now - budget["sessions"][-1]["start_utc_epoch"]
                if (now >= budget["calendar_deadline_utc_epoch"] or
                        active >= budget["active_limit_seconds"] - 1800 or
                        now - budget["sessions"][-1]["start_utc_epoch"] >=
                        budget["stage_limits_seconds"]["B"] - 1800):
                    raise TimeoutError("V3 pilot stopped before Stage B safety tail")
                identity = f"v3-pilot-{scenario}-{scale}-{attempt:03d}"
                try:
                    day, trace = make_candidate(source, protocol, instance_id=identity,
                                                task_count=scale, scenario=scenario)
                    verdict = assess_candidate(day, trace, protocol)
                    reasons = verdict["reasons"]
                    if verdict["accepted"]:
                        counts[key] += 1
                    entry = {"instance_id": identity, "scenario": scenario,
                             "task_count": scale, "accepted": verdict["accepted"],
                             "reasons": reasons,
                             "composed_successor_fraction": trace["composed_successor_fraction"],
                             "successor_route_modes": trace["successor_route_modes"],
                             "due_tier_counts": trace["due_tier_counts"],
                             "template_ids_sha256": hashlib.sha256(json.dumps(
                                 trace["template_ids"], separators=(",", ":")).encode()).hexdigest(),
                             "witness_rule": verdict["witness_rule"],
                             "witness_action_pairs_sha256": verdict.get("witness_action_pairs_sha256"),
                             "baseline_metrics": verdict["baseline_metrics"]}
                except KeyError as exc:
                    entry = {"instance_id": identity, "scenario": scenario,
                             "task_count": scale, "accepted": False,
                             "reasons": ["unobserved_or_unreachable_route"],
                             "error_class": type(exc).__name__}
                except ValueError as exc:
                    if "earliest completion leaves no 720-minute due window" not in str(exc):
                        raise
                    entry = {"instance_id": identity, "scenario": scenario,
                             "task_count": scale, "accepted": False,
                             "reasons": ["single_task_horizon"]}
                ledger["attempts"].append(entry)
                update = dict(ledger, accepted_by_cell=dict(sorted(counts.items())))
                if latest.exists():
                    latest.unlink()
                atomic_json(latest, update)
            if counts[key] != target:
                ledger["status"] = "failed_insufficient_accepted"
                ledger["accepted_by_cell"] = dict(sorted(counts.items()))
                atomic_json(ledger_path, ledger)
                raise ValueError(f"pilot failed to accept {target} days for {key}")
    ledger["status"] = "complete"
    ledger["accepted_by_cell"] = dict(sorted(counts.items()))
    atomic_json(ledger_path, ledger)
    accepted = [entry for entry in ledger["attempts"] if entry["accepted"]]
    rejections = Counter(reason for entry in ledger["attempts"] for reason in entry["reasons"])
    totals = {rule: math.fsum(entry["baseline_metrics"][rule]["total_tardiness_min"]
                              for entry in accepted) for rule in ("ect", "edd", "min_slack")}
    feasible = {rule: sum(entry["baseline_metrics"][rule]["within_720"] for entry in accepted)
                for rule in ("ect", "edd", "min_slack")}
    summary = {"status": "complete", "protocol_sha256": ledger["protocol_sha256"],
               "source_provenance": source.provenance,
               "attempts": len(ledger["attempts"]), "accepted": len(accepted),
               "accepted_by_cell": ledger["accepted_by_cell"],
               "rejection_reasons": dict(sorted(rejections.items())),
               "mean_composed_successor_fraction": math.fsum(
                   entry["composed_successor_fraction"] for entry in accepted) / len(accepted),
               "maximum_composed_successor_fraction": max(
                   entry["composed_successor_fraction"] for entry in accepted),
               "complete_day_rule_total_tardiness_min": totals,
               "complete_day_rule_feasible_days": feasible,
               "old_test_day_contents_read": False, "model_loaded_or_evaluated": False,
               "attempt_ledger_sha256": file_sha256(ledger_path)}
    atomic_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
