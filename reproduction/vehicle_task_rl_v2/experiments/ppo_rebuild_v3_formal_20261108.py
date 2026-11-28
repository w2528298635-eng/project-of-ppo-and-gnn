"""Generate and seal the frozen score-blind V3 cohorts exactly once."""

from collections import Counter
from dataclasses import replace
import argparse
import json
from pathlib import Path
import pickle
import time

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v3_formal import (
    TrainMoments, allocate_counts, complete_day_signature, make_formal_day,
    recover_train_prefix, split_template_pools,
)
from vehicle_task_rl.rebuild.v3_source import load_train_source


STAGE = Path("diagnostics/ppo_rebuild_20261108")
PILOT_HASH = "d156b140a5caaca15633eead9454602b5fdf5082801648217844b9f352dbd279"
LEDGER_HASH = "cda4771cc1b92a2a47d2cda22c1391ff20d5ada5e46f5f8db10e7d1f010c5065"


def atomic_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def cohort_source(source, templates):
    masses = Counter()
    for template in templates:
        masses[template.required_category] += template.frequency
    total = sum(masses.values())
    if total <= 0:
        raise ValueError("empty or nonpositive cohort template mass")
    return replace(source, templates=templates,
                   category_weights={category: mass / total
                                     for category, mass in sorted(masses.items())})


def budget_check(budget: dict):
    now = time.time()
    current = budget["sessions"][-1]
    active = budget["active_elapsed_seconds"] + now - current["start_utc_epoch"]
    if (budget["status"] != "active" or budget["stage"] != "B2" or
            current["stage"] != "B2" or current["end_utc_epoch"] is not None or
            now >= budget["calendar_deadline_utc_epoch"] - 1800 or
            active >= budget["active_limit_seconds"] - 1800 or
            now - current["start_utc_epoch"] >= budget["stage_limits_seconds"]["B2"] - 1800):
        raise TimeoutError("formal V3 generation stopped before Stage B2 safety tail")


def close_budget(stage: Path, *, success: bool) -> dict:
    """Charge the full B2 wall-clock session before reporting any outcome."""
    path = stage / "budget.json"
    budget = json.loads(path.read_text(encoding="utf-8"))
    current = budget["sessions"][-1]
    if (budget["stage"] != "B2" or current["stage"] != "B2" or
            budget["status"] != "active" or current["end_utc_epoch"] is not None):
        raise ValueError("only the active B2 session can be closed")
    end = int(time.time())
    elapsed = max(0, end - current["start_utc_epoch"])
    current["end_utc_epoch"] = end
    current["elapsed_seconds"] = elapsed
    budget["stage_active_elapsed_seconds"] = elapsed
    budget["active_elapsed_seconds"] += elapsed
    within_limit = (elapsed < budget["stage_limits_seconds"]["B2"] and
                    budget["active_elapsed_seconds"] < budget["active_limit_seconds"] and
                    end < budget["calendar_deadline_utc_epoch"])
    budget["status"] = ("stage_b_complete" if success and within_limit else
                        "failed_stage_budget" if not within_limit else "failed_stage_b2")
    atomic_json(path, budget)
    return budget


def main(*, resume=False):
    root = Path(__file__).resolve().parents[1]
    stage = root / STAGE
    formal_path = stage / "v3_formal_protocol.json"
    pilot_path = stage / "v3_pilot_protocol.json"
    attempts_path = stage / "v3_pilot_attempts.json"
    formal = json.loads(formal_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
    if (formal["status"] != "frozen_before_formal_generation_and_before_any_new_model_training" or
            formal["pilot_protocol_sha256"] != PILOT_HASH or
            formal["pilot_attempt_ledger_sha256"] != LEDGER_HASH or
            file_sha256(pilot_path) != PILOT_HASH or
            file_sha256(attempts_path) != LEDGER_HASH or
            pilot["status"] != "frozen_before_pilot"):
        raise ValueError("formal protocol or pilot identity changed")
    budget_check(budget)
    output = root / formal["output_directory"]
    if not output.resolve().is_relative_to((root / "data/synthetic").resolve()):
        raise ValueError("V3 output escaped versioned synthetic directory")
    if output.exists() and not resume:
        raise FileExistsError("versioned formal V3 output already exists; no silent rerun")
    if resume and not output.exists():
        raise FileNotFoundError("explicit resume requested without a partial V3 directory")
    progress = output / "progress.json"
    attempts = []
    records = []
    files = {}
    signatures = set()
    moments = TrainMoments()
    config = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
    source = load_train_source(config)
    if source.provenance["sealed_manifest_sha256"] != formal["source_sealed_v2_manifest_sha256"]:
        raise ValueError("sealed TRAIN source differs from frozen formal protocol")
    budget_check(budget)
    iid, ood = split_template_pools(
        source.templates, seed=formal["template_split_seed"],
        fraction=formal["ood_template_fraction_per_category_tonnage_layer"])
    iid_source, ood_source = cohort_source(source, iid), cohort_source(source, ood)
    pool_record = {"iid_template_ids": [t.template_id for t in iid],
                   "ood_template_ids": [t.template_id for t in ood],
                   "source_provenance": source.provenance,
                   "formal_protocol_sha256": file_sha256(formal_path)}
    completed_ids = set()
    if resume:
        saved_pool = json.loads((output / "template_pools.json").read_text(encoding="utf-8"))
        if saved_pool != pool_record:
            raise ValueError("existing V3 template pools differ from frozen source and split")
        state = recover_train_prefix(output, formal, iid_source, pilot,
                                     pool_record["formal_protocol_sha256"])
        records, attempts, signatures = (state["records"], state["attempts"],
                                          state["signatures"])
        files, moments, completed_ids = (state["files"], state["moments"],
                                          state["completed_ids"])
        print(f"verified interrupted TRAIN prefix={len(records)}; resuming same V3 version", flush=True)
    else:
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(output / "template_pools.json", pool_record)
        files["template_pools.json"] = file_sha256(output / "template_pools.json")
    print(f"source verified; iid templates={len(iid)} ood templates={len(ood)}", flush=True)
    scales = tuple(formal["task_counts"])
    scenarios = tuple(formal["scenarios"])
    for cohort, spec in formal["cohorts"].items():
        day_source = ood_source if cohort == "ood" else iid_source
        quota = allocate_counts(spec["count"], scales, scenarios)
        day_protocol = dict(pilot, seed=spec["seed"])
        for scale in scales:
            for scenario in scenarios:
                for slot in range(quota[(scale, scenario)]):
                    if f"v3-{cohort}-{scale}-{scenario}-{slot:06d}-00" in completed_ids:
                        continue
                    accepted = False
                    for attempt in range(formal["max_attempts_per_accepted_day"]):
                        budget_check(budget)
                        identity = f"v3-{cohort}-{scale}-{scenario}-{slot:06d}-{attempt:02d}"
                        try:
                            day, trace, verdict = make_formal_day(
                                day_source, day_protocol, cohort=cohort,
                                scale=scale, scenario=scenario, slot=slot, attempt=attempt)
                            signature = complete_day_signature(day, trace)
                            if signature in signatures:
                                verdict = dict(verdict, accepted=False,
                                               reasons=["duplicate_complete_day"])
                            reasons = verdict["reasons"]
                        except KeyError:
                            reasons = ["unobserved_or_unreachable_route"]
                            verdict = {"accepted": False}
                        except ValueError as exc:
                            if "earliest completion leaves no 720-minute due window" not in str(exc):
                                raise
                            reasons = ["single_task_horizon"]
                            verdict = {"accepted": False}
                        entry = {"instance_id": identity, "cohort": cohort,
                                 "scale": scale, "scenario": scenario,
                                 "accepted": verdict["accepted"], "reasons": reasons}
                        attempts.append(entry)
                        if not verdict["accepted"]:
                            continue
                        if (not verdict["witness_rule"] or not
                                verdict["baseline_metrics"][verdict["witness_rule"]]["within_720"]):
                            raise ValueError("accepted day lacks complete 720 witness")
                        signatures.add(signature)
                        relative = f"instances/{cohort}/{identity}.pkl"
                        metadata_relative = f"metadata/{cohort}/{identity}.json"
                        path = output / relative
                        metadata_path = output / metadata_relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        metadata_path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(pickle.dumps(day, protocol=5))
                        metadata = {"instance_id": identity, "cohort": cohort,
                                    "trace": trace, "signature_sha256": signature,
                                    "witness_rule": verdict["witness_rule"],
                                    "witness_action_pairs_sha256": verdict["witness_action_pairs_sha256"],
                                    "construction_witness_within_720": True,
                                    "formal_protocol_sha256": file_sha256(formal_path)}
                        if cohort != "test":
                            metadata["reference_rule_metrics"] = verdict["baseline_metrics"]
                        atomic_json(metadata_path, metadata)
                        files[relative] = file_sha256(path)
                        files[metadata_relative] = file_sha256(metadata_path)
                        record = {"instance_id": identity, "cohort": cohort,
                                  "split": day.split.value, "task_count": scale,
                                  "scenario": scenario, "instance_path": relative,
                                  "metadata_path": metadata_relative,
                                  "signature_sha256": signature,
                                  "witness_rule": verdict["witness_rule"],
                                  "witness_action_pairs_sha256": verdict["witness_action_pairs_sha256"]}
                        records.append(record)
                        if cohort == "train":
                            moments.add(day)
                        accepted = True
                        break
                    if not accepted:
                        atomic_json(progress, {"status": "failed_insufficient_accepted",
                                               "cohort": cohort, "scale": scale,
                                               "scenario": scenario, "slot": slot,
                                               "accepted_count": len(records),
                                               "attempt_count": len(attempts)})
                        raise ValueError(f"formal V3 could not admit {cohort} {scale} {scenario} slot {slot}")
                    if len(records) % 25 == 0:
                        atomic_json(progress, {"status": "in_progress",
                                               "accepted_count": len(records),
                                               "attempt_count": len(attempts),
                                               "last_identity": identity})
                        print(f"generated {len(records)}/3750", flush=True)
    if len(records) != sum(spec["count"] for spec in formal["cohorts"].values()):
        raise ValueError("formal V3 count differs from frozen protocol")
    normalization = moments.finish()
    if normalization["fit_day_count"] != formal["cohorts"]["train"]["count"]:
        raise ValueError("normalization did not fit exactly TRAIN cohort")
    atomic_json(output / "normalization.json", normalization)
    files["normalization.json"] = file_sha256(output / "normalization.json")
    atomic_json(output / "attempts.json", {"attempts": attempts,
                                          "model_loaded_or_evaluated": False,
                                          "old_test_day_contents_read": False})
    files["attempts.json"] = file_sha256(output / "attempts.json")
    if (file_sha256(pilot_path) != PILOT_HASH or
            file_sha256(attempts_path) != LEDGER_HASH or
            file_sha256(formal_path) != pool_record["formal_protocol_sha256"] or
            source.provenance["sealed_manifest_sha256"] !=
            file_sha256(Path(config.processed_dir) / "manifest.json")):
        raise ValueError("formal V3 source or protocol changed during generation")
    budget_check(budget)
    manifest = {"version": formal["version"], "complete": True,
                "formal_protocol_sha256": file_sha256(formal_path),
                "pilot_protocol_sha256": PILOT_HASH,
                "pilot_attempt_ledger_sha256": LEDGER_HASH,
                "source_provenance": source.provenance,
                "records": records, "files": files,
                "counts": dict(Counter(row["cohort"] for row in records)),
                "attempt_count": len(attempts),
                "rejection_reasons": dict(Counter(
                    reason for row in attempts for reason in row["reasons"])),
                "unique_full_day_signatures": len(signatures),
                "model_loaded_or_evaluated": False,
                "old_test_day_contents_read": False,
                "test_outcomes_inspected": False,
                "normalization_fit_split": "train"}
    atomic_json(output / "manifest.json", manifest)
    atomic_json(progress, {"status": "complete", "accepted_count": len(records),
                           "attempt_count": len(attempts),
                           "manifest_sha256": file_sha256(output / "manifest.json")})
    print(json.dumps({"status": "complete", "counts": manifest["counts"],
                      "attempt_count": len(attempts),
                      "rejection_reasons": manifest["rejection_reasons"],
                      "manifest_sha256": file_sha256(output / "manifest.json")},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="verify and continue an exact TRAIN-only prefix after a lost session")
    resume = parser.parse_args().resume
    succeeded = False
    try:
        main(resume=resume)
        succeeded = True
    finally:
        close_budget(Path(__file__).resolve().parents[1] / STAGE, success=succeeded)
