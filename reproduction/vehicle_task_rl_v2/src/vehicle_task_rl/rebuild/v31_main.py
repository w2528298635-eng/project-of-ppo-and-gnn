"""Seal V3.1 IID data without rehabilitating the failed V3 or reading TEST."""

from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import pickle

from vehicle_task_rl.domain import DailyInstance, DatasetSplit
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v3_formal import (
    TrainMoments, allocate_counts, complete_day_signature,
)
from vehicle_task_rl.rebuild.v3_pilot import assess_candidate, make_candidate


MAIN_COHORTS = ("train", "development", "confirmation", "test")


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _expected_ids(formal: dict, cohort: str, *, fresh_test: bool) -> list[str]:
    quota = allocate_counts(formal["cohorts"][cohort]["count"],
                            tuple(formal["task_counts"]), tuple(formal["scenarios"]))
    prefix = "v3-v31-test" if fresh_test else f"v3-{cohort}"
    return [f"{prefix}-{scale}-{scenario}-{slot:06d}-00"
            for scale in formal["task_counts"]
            for scenario in formal["scenarios"]
            for slot in range(quota[(scale, scenario)])]


def _check_non_test(day: DailyInstance, metadata: dict, identity: str,
                    cohort: str, scale: int, protocol_hash: str,
                    signatures: set[str]) -> str:
    if not isinstance(day, DailyInstance):
        raise ValueError("non-TEST file is not a DailyInstance")
    if (day.instance_id != identity or day.n_tasks != scale or
            day.split.value != ("train" if cohort == "train" else "validation") or
            metadata.get("instance_id") != identity or
            metadata.get("cohort") != cohort or
            metadata.get("formal_protocol_sha256") != protocol_hash or
            metadata.get("construction_witness_within_720") is not True):
        raise ValueError("non-TEST identity, split, or witness mismatch")
    trace = metadata.get("trace")
    if not isinstance(trace, dict) or trace.get("instance_id") != identity:
        raise ValueError("non-TEST trace identity mismatch")
    signature = complete_day_signature(day, trace)
    if metadata.get("signature_sha256") != signature or signature in signatures:
        raise ValueError("non-TEST signature mismatch or duplicate")
    witness = metadata.get("witness_rule")
    metrics = metadata.get("reference_rule_metrics")
    if (witness not in {"ect", "edd", "min_slack"} or
            not isinstance(metrics, dict) or
            metrics.get(witness, {}).get("within_720") is not True or
            not isinstance(metadata.get("witness_action_pairs_sha256"), str)):
        raise ValueError("non-TEST construction witness mismatch")
    numbers = [day.h_ref]
    for vehicle in day.vehicles:
        numbers.extend((vehicle.tonnage, vehicle.initial_lon, vehicle.initial_lat))
    for task in day.tasks:
        numbers.extend((task.minimum_tonnage, task.origin_lon, task.origin_lat,
                        task.destination_lon, task.destination_lat, task.load_min,
                        task.loaded_travel_min, task.unload_min, task.due_min,
                        task.earliest_completion_min))
    for matrix in (day.initial_empty_min, day.successor_empty_min):
        for row in matrix:
            numbers.extend(row)
    if (day.h_ref != 720 or not all(math.isfinite(float(value)) for value in numbers) or
            len(day.initial_empty_min) != len(day.vehicles) or
            any(len(row) != day.n_tasks for row in day.initial_empty_min) or
            len(day.successor_empty_min) != day.n_tasks or
            any(len(row) != day.n_tasks for row in day.successor_empty_min)):
        raise ValueError("non-TEST geometry or numeric data mismatch")
    signatures.add(signature)
    return signature


def generate_new_test(source, pilot: dict, formal: dict, target_root: Path, *,
                      seed: int, budget_check, existing_signatures=None) -> dict:
    """Generate a fresh blind TEST with no model or per-day rule score output."""
    if seed != 2026111014:
        raise ValueError("new TEST seed differs from frozen V3.1 design")
    target_root = Path(target_root)
    instance_dir = target_root / "instances" / "test"
    metadata_dir = target_root / "metadata" / "test"
    if instance_dir.exists() or metadata_dir.exists() or (target_root / "manifest.json").exists():
        raise FileExistsError("new TEST already exists; no retry or overwrite")
    signatures = set(existing_signatures or ())
    protocol = dict(pilot, seed=seed)
    quota = allocate_counts(formal["cohorts"]["test"]["count"],
                            tuple(formal["task_counts"]), tuple(formal["scenarios"]))
    count = attempts = 0
    identities = []
    for scale in formal["task_counts"]:
        for scenario in formal["scenarios"]:
            for slot in range(quota[(scale, scenario)]):
                accepted = False
                for attempt in range(formal["max_attempts_per_accepted_day"]):
                    budget_check()
                    attempts += 1
                    identity = f"v3-v31-test-{scale}-{scenario}-{slot:06d}-{attempt:02d}"
                    try:
                        day, trace = make_candidate(source, protocol, instance_id=identity,
                                                    task_count=scale, scenario=scenario)
                        day = replace(day, split=DatasetSplit.TEST)
                        verdict = assess_candidate(day, trace, protocol)
                    except KeyError:
                        continue
                    except ValueError as exc:
                        if "earliest completion leaves no 720-minute due window" not in str(exc):
                            raise
                        continue
                    if not verdict["accepted"]:
                        continue
                    signature = complete_day_signature(day, trace)
                    if signature in signatures:
                        continue
                    signatures.add(signature)
                    instance_dir.mkdir(parents=True, exist_ok=True)
                    metadata_dir.mkdir(parents=True, exist_ok=True)
                    (instance_dir / f"{identity}.pkl").write_bytes(pickle.dumps(day, protocol=5))
                    _atomic_json(metadata_dir / f"{identity}.json", {
                        "version": "day-v31-test-20261110", "instance_id": identity,
                        "cohort": "test", "trace": trace, "signature_sha256": signature,
                        "witness_rule": verdict["witness_rule"],
                        "witness_action_pairs_sha256": verdict["witness_action_pairs_sha256"],
                        "construction_witness_within_720": True,
                    })
                    count += 1
                    identities.append(identity)
                    accepted = True
                    break
                if not accepted:
                    raise ValueError("new TEST admission failed; do not refill or overwrite")
    summary = {"version": "day-v31-test-20261110", "seed": seed,
               "count": count, "attempt_count": attempts,
               "identities": identities,
               "model_loaded_or_evaluated": False,
               "old_test_used": False, "test_outcomes_inspected_by_agent": False}
    _atomic_json(target_root / "test_generation.json", summary)
    return summary


def seal_main(failed_root: Path, target_root: Path, formal: dict, *,
              source_hashes: dict) -> dict:
    """Publish a new manifest only after every IID input passes verification."""
    failed_root, target_root = Path(failed_root).resolve(), Path(target_root).resolve()
    root = failed_root.parents[2]
    if (target_root.parents[2] != root or failed_root == target_root or
            not failed_root.is_relative_to(root / "data" / "synthetic") or
            not target_root.is_relative_to(root / "data" / "synthetic")):
        raise ValueError("V3.1 data path escaped project synthetic root")
    stage = root / "diagnostics" / "ppo_rebuild_20261108"
    paths = {"formal": stage / "v3_formal_protocol.json",
             "pilot": stage / "v3_pilot_protocol.json",
             "pilot_attempts": stage / "v3_pilot_attempts.json"}
    if any(file_sha256(path) != source_hashes.get(name) for name, path in paths.items()):
        raise ValueError("frozen protocol hash mismatch")
    if json.loads(paths["formal"].read_text(encoding="utf-8")) != formal:
        raise ValueError("formal protocol content mismatch")
    budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
    progress = json.loads((failed_root / "progress.json").read_text(encoding="utf-8"))
    if (budget.get("stage") != "B3" or budget.get("status") != "active" or
            budget["sessions"][-2]["stage"] != "B2" or
            budget["sessions"][-2]["end_utc_epoch"] is None or
            progress.get("status") != "failed_insufficient_accepted" or
            (progress.get("cohort"), progress.get("scale"),
             progress.get("scenario"), progress.get("slot")) !=
            ("ood", 80, "high_load", 0) or
            (failed_root / "manifest.json").exists() or
            (target_root / "manifest.json").exists()):
        raise ValueError("old failed run or new B3 budget gate mismatch")
    if not (target_root / "test_generation.json").is_file():
        raise ValueError("new TEST generation receipt missing")
    receipt = json.loads((target_root / "test_generation.json").read_text(encoding="utf-8"))
    if (receipt.get("seed") != 2026111014 or
            receipt.get("count") != formal["cohorts"]["test"]["count"] or
            receipt.get("model_loaded_or_evaluated") is not False or
            receipt.get("old_test_used") is not False):
        raise ValueError("new TEST generation receipt mismatch")
    test_identities = receipt.get("identities")
    if not isinstance(test_identities, list) or len(test_identities) != receipt["count"]:
        raise ValueError("new TEST identity receipt mismatch")
    expected_test_slots = set(_expected_ids(formal, "test", fresh_test=True))
    try:
        normalized_test_slots = [
            identity.rsplit("-", 1)[0] + "-00" for identity in test_identities
            if (identity.startswith("v3-v31-test-") and
                int(identity.rsplit("-", 1)[1]) < formal["max_attempts_per_accepted_day"])
        ]
    except (ValueError, IndexError, AttributeError) as exc:
        raise ValueError("new TEST identity receipt malformed") from exc
    if (len(normalized_test_slots) != len(test_identities) or
            set(normalized_test_slots) != expected_test_slots):
        raise ValueError("new TEST slot coverage mismatch")
    files, records, signatures = {}, [], set()
    moments = TrainMoments()
    for cohort in MAIN_COHORTS:
        data_root = target_root if cohort == "test" else failed_root
        instance_dir = data_root / "instances" / cohort
        metadata_dir = data_root / "metadata" / cohort
        expected = (set(test_identities) if cohort == "test" else
                    set(_expected_ids(formal, cohort, fresh_test=False)))
        actual_instances = {p.stem for p in instance_dir.glob("*.pkl")}
        actual_metadata = {p.stem for p in metadata_dir.glob("*.json")}
        if actual_instances != expected or actual_metadata != expected:
            raise ValueError(f"{cohort} missing, extra, or mismatched files")
        for identity in sorted(expected):
            instance = instance_dir / f"{identity}.pkl"
            metadata_path = metadata_dir / f"{identity}.json"
            if instance.stat().st_size <= 0 or metadata_path.stat().st_size <= 0:
                raise ValueError("empty IID data file")
            instance_relative = instance.relative_to(root).as_posix()
            metadata_relative = metadata_path.relative_to(root).as_posix()
            files[instance_relative] = file_sha256(instance)
            files[metadata_relative] = file_sha256(metadata_path)
            parts = identity.rsplit("-", 4)
            scale = int(parts[-4])
            scenario = parts[-3]
            record = {"instance_id": identity, "cohort": cohort,
                      "split": "test" if cohort == "test" else
                               "train" if cohort == "train" else "validation",
                      "task_count": scale, "scenario": scenario,
                      "instance_path": instance_relative,
                      "metadata_path": metadata_relative}
            if cohort != "test":
                day = pickle.loads(instance.read_bytes())
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                signature = _check_non_test(day, metadata, identity, cohort, scale,
                                            source_hashes["formal"], signatures)
                record["signature_sha256"] = signature
                if cohort == "train":
                    moments.add(day)
            records.append(record)
    if moments.days != formal["cohorts"]["train"]["count"]:
        raise ValueError("TRAIN normalization day count mismatch")
    normalization = moments.finish()
    for relative, digest in files.items():
        if file_sha256(root / relative) != digest:
            raise ValueError("IID source file changed during seal")
    if any(file_sha256(path) != source_hashes.get(name) for name, path in paths.items()):
        raise ValueError("protocol changed during seal")
    _atomic_json(target_root / "normalization.json", normalization)
    manifest = {"version": "day-v31-main-20261110", "complete": True,
                "sealer_sha256": file_sha256(Path(__file__)),
                "source_failed_v3_directory": failed_root.relative_to(root).as_posix(),
                "source_b2_status": "failed_stage_b2", "source_hashes": source_hashes,
                "new_test_seed": 2026111014, "counts": dict(Counter(r["cohort"] for r in records)),
                "records": records, "files": files,
                "normalization_sha256": file_sha256(target_root / "normalization.json"),
                "non_test_unique_signatures": len(signatures),
                "test_contents_read": False, "old_test_used": False,
                "model_loaded_or_evaluated": False,
                "test_signature_independent_check_deferred_to_stage_f": True}
    _atomic_json(target_root / "manifest.json", manifest)
    return manifest


def load_main_cohort(target_root: Path, cohort: str, *, allow_test: bool = False) -> list:
    """Load a sealed cohort; a TEST request is rejected before any disk access."""
    if cohort not in MAIN_COHORTS:
        raise ValueError("unknown V3.1 cohort")
    if cohort == "test" and allow_test is not True:
        raise PermissionError("TEST stays sealed until Stage F")
    target_root = Path(target_root).resolve()
    root = target_root.parents[2]
    budget_path = root / "diagnostics" / "ppo_rebuild_20261108" / "budget.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    if budget.get("stage") != "B3" or budget.get("status") != "stage_b3_complete":
        raise ValueError("V3.1 stage budget terminal gate is not complete")
    manifest = json.loads((target_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True or manifest.get("version") != "day-v31-main-20261110":
        raise ValueError("V3.1 manifest is not complete")
    loaded = []
    for record in manifest["records"]:
        if record["cohort"] != cohort:
            continue
        path = (root / record["instance_path"]).resolve()
        if (not path.is_relative_to(root / "data" / "synthetic") or
                file_sha256(path) != manifest["files"].get(record["instance_path"])):
            raise ValueError("V3.1 instance differs from sealed hash")
        day = pickle.loads(path.read_bytes())
        if (not isinstance(day, DailyInstance) or
                day.instance_id != record["instance_id"] or
                day.split.value != record["split"] or
                day.n_tasks != record["task_count"]):
            raise ValueError("V3.1 instance identity differs from manifest")
        loaded.append(day)
    if len(loaded) != manifest["counts"][cohort]:
        raise ValueError("V3.1 cohort count differs from manifest")
    return loaded
