"""Build a new capacity/deadline-stress benchmark without reading old TEST."""

from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import pickle

from vehicle_task_rl.domain import DailyInstance, DatasetSplit
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v31_reader import load_v31_cohort
from vehicle_task_rl.rebuild.v3_formal import (
    TrainMoments, allocate_counts, split_template_pools,
)
from vehicle_task_rl.rebuild.v3_pilot import assess_candidate, make_candidate
from vehicle_task_rl.rebuild import v32_transform
from vehicle_task_rl.rebuild.v32_transform import (
    PROMOTION_FRACTIONS, TRANSFORM_VERSION, URGENT_SLACK_RANGES, transform_day,
)


VERSION = "day-v32-capacity-deadline-20261113"
V31_ROOT = Path("data/synthetic/real_templates_day_v31_20261110")
TARGET_ROOT = Path("data/synthetic/real_templates_day_v32_20261113")
TRANSFORM_SEED = 2026111301
TEST_SEED = 2026111314
COHORTS = ("train", "development", "confirmation", "test")
LADDER = (1.0, 0.75, 0.5, 0.25, 0.0)


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(value)
    temporary.replace(path)


def _slot(instance_id: str) -> str:
    pieces = instance_id.split("-")
    if len(pieces) < 2 or not pieces[-2].isdigit():
        raise ValueError("source identity has no stable day slot")
    return pieces[-2]


def _new_identity(cohort: str, scale: int, scenario: str, slot: str,
                  attempt: int = 0) -> str:
    prefix = "v3-v32-test" if cohort == "test" else f"v32-{cohort}"
    return f"{prefix}-{scale}-{scenario}-{slot}-{attempt:02d}"


def _seed_for(identity: str) -> int:
    digest = hashlib.sha256(f"{TRANSFORM_SEED}:{identity}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _intensity_ladder(scale: int, scenario: str) -> tuple[float, ...]:
    # The 100-order high-load layer is already near its feasibility boundary.
    base = 0.5 if scale == 100 and scenario == "high_load" else 1.0
    return tuple(value for value in LADDER if value <= base)


def day_signature(day: DailyInstance, template_ids: list[str], scenario: str) -> str:
    """Hash scheduling content, including transformed payload requirements."""
    if len(template_ids) != day.n_tasks:
        raise ValueError("template identity count differs from day")
    fleet = sorted((v.category, float(v.tonnage), v.parking_label,
                    float(v.initial_lon), float(v.initial_lat)) for v in day.vehicles)
    tasks = sorted((template_id, task.required_category,
                    float(task.minimum_tonnage), float(task.origin_lon),
                    float(task.origin_lat), float(task.destination_lon),
                    float(task.destination_lat), float(task.load_min),
                    float(task.loaded_travel_min), float(task.unload_min),
                    float(task.earliest_completion_min), float(task.due_min),
                    task.urgency)
                   for template_id, task in zip(template_ids, day.tasks))
    payload = {"scenario": scenario, "horizon": float(day.h_ref),
               "fleet": fleet, "tasks": tasks,
               "initial_empty_min": day.initial_empty_min,
               "successor_empty_min": day.successor_empty_min}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _trace_for(day: DailyInstance, old_trace: dict, scenario: str,
               audit: dict, source_identity: str | None) -> dict:
    trace = dict(old_trace)
    trace.update({
        "instance_id": day.instance_id,
        "scenario": scenario,
        "task_count": day.n_tasks,
        "vehicle_ids": [vehicle.vehicle_id for vehicle in day.vehicles],
        "due_tier_counts": dict(Counter(task.urgency for task in day.tasks)),
        "transform": audit,
    })
    if source_identity is not None:
        trace["source_v31_instance_id"] = source_identity
    return trace


def _transform_with_witness(day: DailyInstance, old_trace: dict, *,
                            cohort: str, scale: int, scenario: str,
                            slot: str, protocol: dict,
                            source_identity: str | None = None):
    last_reasons = []
    for intensity in _intensity_ladder(scale, scenario):
        identity = _new_identity(cohort, scale, scenario, slot)
        seed = _seed_for(identity)
        try:
            candidate, audit = transform_day(
                day, scenario=scenario, seed=seed,
                new_instance_id=identity, intensity=intensity)
        except ValueError as exc:
            if "compatible vehicle" not in str(exc):
                raise
            last_reasons.append("lost_compatible_vehicle")
            continue
        trace = _trace_for(candidate, old_trace, scenario, audit, source_identity)
        verdict = assess_candidate(candidate, trace, protocol)
        if verdict["accepted"]:
            return candidate, trace, audit, verdict
        last_reasons.extend(verdict["reasons"])
    raise ValueError(f"no score-blind feasible transformation for {cohort} "
                     f"{scale}/{scenario}/{slot}: {last_reasons}")


def _save_non_test(root: Path, staging: Path, cohort: str, source_root: Path,
                   source_manifest: dict, pilot: dict) -> tuple[list[dict], dict]:
    source_records = [row for row in source_manifest["records"]
                      if row["cohort"] == cohort]
    source_days = load_v31_cohort(source_root, cohort)
    if len(source_records) != len(source_days):
        raise ValueError("sealed source cohort size mismatch")
    output_records, dose_counts, baseline_totals = [], Counter(), defaultdict(list)
    signatures = set()
    for index, (source_record, source_day) in enumerate(zip(source_records, source_days), 1):
        metadata_path = root / source_record["metadata_path"]
        source_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        source_identity = source_record["instance_id"]
        scale, scenario = source_record["task_count"], source_record["scenario"]
        slot = _slot(source_identity)
        day, trace, audit, verdict = _transform_with_witness(
            source_day, source_metadata["trace"], cohort=cohort, scale=scale,
            scenario=scenario, slot=slot, protocol=pilot,
            source_identity=source_identity)
        template_ids = trace.get("template_ids")
        signature = day_signature(day, template_ids, scenario)
        if signature in signatures:
            raise ValueError("transformed non-TEST day signature is duplicated")
        signatures.add(signature)
        dose_counts[f"{scale}/{scenario}/{audit['intensity']:.2f}"] += 1
        for rule, metrics in verdict["baseline_metrics"].items():
            baseline_totals[f"{scale}/{scenario}/{rule}"].append(metrics)
        row = {"instance_id": day.instance_id, "cohort": cohort,
               "split": day.split.value, "task_count": scale,
               "scenario": scenario,
               "source_v31_instance_id": source_identity,
               "source_instance_sha256": source_manifest["files"][source_record["instance_path"]],
               "source_metadata_sha256": source_manifest["files"][source_record["metadata_path"]],
               "signature_sha256": signature,
               "witness_rule": verdict["witness_rule"],
               "witness_action_pairs_sha256": verdict["witness_action_pairs_sha256"],
               "construction_witness_within_720": True,
               "reference_rule_metrics": verdict["baseline_metrics"],
               "trace": trace}
        instance_rel = f"instances/{cohort}/{day.instance_id}.pkl"
        metadata_rel = f"metadata/{cohort}/{day.instance_id}.json"
        _atomic_bytes(staging / instance_rel, pickle.dumps(day, protocol=5))
        _atomic_json(staging / metadata_rel, {"version": VERSION, **row})
        output_records.append({**row, "instance_path": instance_rel,
                              "metadata_path": metadata_rel})
        if index % 100 == 0:
            print(f"transformed {cohort} {index}/{len(source_records)}", flush=True)
    summary = {"count": len(output_records),
               "intensity_counts": dict(sorted(dose_counts.items())),
               "reference_rules_by_layer": {
                   key: {"days": len(rows),
                         "within_720": sum(bool(item["within_720"]) for item in rows),
                         "mean_total_tardiness_min": math.fsum(
                             float(item["total_tardiness_min"]) for item in rows) / len(rows)}
                   for key, rows in sorted(baseline_totals.items())}}
    return output_records, summary


def _source_for_templates(source, templates):
    masses = Counter()
    for template in templates:
        masses[template.required_category] += template.frequency
    total = sum(masses.values())
    if total <= 0:
        raise ValueError("empty IID template pool")
    return replace(source, templates=tuple(templates),
                   category_weights={key: value / total
                                     for key, value in sorted(masses.items())})


def _generate_test(staging: Path, source, formal: dict, pilot: dict,
                   existing_signatures: set[str]) -> tuple[list[dict], dict]:
    protocol = dict(pilot, seed=TEST_SEED)
    quota = allocate_counts(formal["cohorts"]["test"]["count"],
                            tuple(formal["task_counts"]), tuple(formal["scenarios"]))
    records, signatures, attempts = [], set(existing_signatures), 0
    for scale in formal["task_counts"]:
        for scenario in formal["scenarios"]:
            for slot_int in range(quota[(scale, scenario)]):
                slot = f"{slot_int:06d}"
                admitted = False
                for attempt in range(formal["max_attempts_per_accepted_day"]):
                    attempts += 1
                    identity = _new_identity("test", scale, scenario, slot, attempt)
                    try:
                        raw_day, raw_trace = make_candidate(
                            source, protocol, instance_id=identity,
                            task_count=scale, scenario=scenario)
                    except KeyError:
                        continue
                    except ValueError as exc:
                        if "earliest completion leaves no 720-minute due window" not in str(exc):
                            raise
                        continue
                    raw_day = replace(raw_day, split=DatasetSplit.TEST)
                    accepted = False
                    for intensity in _intensity_ladder(scale, scenario):
                        seed = _seed_for(identity)
                        try:
                            day, audit = transform_day(
                                raw_day, scenario=scenario, seed=seed,
                                new_instance_id=identity, intensity=intensity)
                        except ValueError as exc:
                            if "compatible vehicle" not in str(exc):
                                raise
                            continue
                        trace = _trace_for(day, raw_trace, scenario, audit, None)
                        verdict = assess_candidate(day, trace, protocol)
                        if not verdict["accepted"]:
                            continue
                        signature = day_signature(day, trace["template_ids"], scenario)
                        if signature in signatures:
                            continue
                        signatures.add(signature)
                        row = {"instance_id": identity, "cohort": "test",
                               "split": "test", "task_count": scale,
                               "scenario": scenario,
                               "signature_sha256": signature,
                               "construction_witness_within_720": True,
                               "trace": trace}
                        instance_rel = f"instances/test/{identity}.pkl"
                        metadata_rel = f"metadata/test/{identity}.json"
                        _atomic_bytes(staging / instance_rel, pickle.dumps(day, protocol=5))
                        _atomic_json(staging / metadata_rel,
                                     {"version": VERSION, **row,
                                      "rule_scores_persisted": False})
                        records.append({**row, "instance_path": instance_rel,
                                        "metadata_path": metadata_rel})
                        accepted = admitted = True
                        break
                    if admitted:
                        break
                    # Candidate and all dose attempts failed the same frozen
                    # feasibility gate. Do not retain a partial TEST outcome.
                if not accepted:
                    raise ValueError(f"fresh blind TEST admission failed for {scale}/"
                                     f"{scenario}/{slot}; no refill or overwrite")
    receipt = {"version": VERSION, "seed": TEST_SEED,
               "count": len(records), "attempt_count": attempts,
               "identities": [row["instance_id"] for row in records],
               "old_test_used": False,
               "test_rule_scores_persisted": False,
               "test_used_only_for_720_feasibility_admission": True}
    _atomic_json(staging / "test_generation.json", receipt)
    return records, receipt


def _validate_non_test(day: DailyInstance, metadata: dict,
                       signatures: set[str]) -> str:
    if not isinstance(day, DailyInstance) or day.h_ref != 720:
        raise ValueError("non-TEST object or horizon invalid")
    if day.split.value != metadata["split"] or day.instance_id != metadata["instance_id"]:
        raise ValueError("non-TEST instance identity mismatch")
    if len(day.initial_empty_min) != len(day.vehicles) or any(
            len(row) != day.n_tasks for row in day.initial_empty_min):
        raise ValueError("initial travel matrix shape mismatch")
    if len(day.successor_empty_min) != day.n_tasks or any(
            len(row) != day.n_tasks for row in day.successor_empty_min):
        raise ValueError("successor travel matrix shape mismatch")
    numeric = [day.h_ref]
    for vehicle in day.vehicles:
        numeric.extend((vehicle.tonnage, vehicle.initial_lon, vehicle.initial_lat))
    for task in day.tasks:
        numeric.extend((task.minimum_tonnage, task.load_min, task.loaded_travel_min,
                        task.unload_min, task.due_min, task.earliest_completion_min,
                        task.origin_lon, task.origin_lat, task.destination_lon,
                        task.destination_lat))
        if not any(v.category == task.required_category and
                   v.tonnage >= task.minimum_tonnage for v in day.vehicles):
            raise ValueError("task has no compatible vehicle")
    for matrix in (day.initial_empty_min, day.successor_empty_min):
        for row in matrix:
            numeric.extend(row)
    if not all(math.isfinite(float(value)) for value in numeric):
        raise ValueError("nonfinite numeric day data")
    signature = day_signature(day, metadata["trace"]["template_ids"],
                              metadata["scenario"])
    if signature != metadata.get("signature_sha256") or signature in signatures:
        raise ValueError("non-TEST content signature mismatch or duplicate")
    metrics = metadata.get("reference_rule_metrics", {})
    if (metadata.get("construction_witness_within_720") is not True or
            not any(item.get("within_720") is True for item in metrics.values())):
        raise ValueError("non-TEST constructive 720 witness missing")
    signatures.add(signature)
    return signature


def _seal(staging: Path, target: Path, records: list[dict],
          report: dict, source_info: dict) -> dict:
    by_cohort = {cohort: [row for row in records if row["cohort"] == cohort]
                 for cohort in COHORTS}
    counts = {cohort: len(rows) for cohort, rows in by_cohort.items()}
    expected = {"train": 3000, "development": 150,
                "confirmation": 150, "test": 300}
    if counts != expected:
        raise ValueError(f"V3.2 cohort counts differ: {counts}")
    files, sealed_records, signatures = {}, [], set()
    moments = TrainMoments()
    for cohort in COHORTS:
        for row in by_cohort[cohort]:
            instance_rel, metadata_rel = row["instance_path"], row["metadata_path"]
            instance_path, metadata_path = staging / instance_rel, staging / metadata_rel
            if not instance_path.is_file() or not metadata_path.is_file():
                raise ValueError("generated day or metadata missing")
            if cohort != "test":
                day = pickle.loads(instance_path.read_bytes())
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                _validate_non_test(day, metadata, signatures)
                if cohort == "train":
                    moments.add(day)
            files[(target / instance_rel).relative_to(target.parents[2]).as_posix()] = file_sha256(instance_path)
            files[(target / metadata_rel).relative_to(target.parents[2]).as_posix()] = file_sha256(metadata_path)
            sealed_records.append({key: value for key, value in row.items()
                                   if key not in {"trace"}})

    test_receipt = json.loads((staging / "test_generation.json").read_text(encoding="utf-8"))
    test_ids = set(test_receipt["identities"])
    for cohort in COHORTS:
        actual_instances = {path.stem for path in (staging / "instances" / cohort).glob("*.pkl")}
        actual_metadata = {path.stem for path in (staging / "metadata" / cohort).glob("*.json")}
        expected_ids = ({row["instance_id"] for row in by_cohort[cohort]}
                        if cohort != "test" else test_ids)
        if actual_instances != expected_ids or actual_metadata != expected_ids:
            raise ValueError(f"{cohort} generated file set differs from manifest records")

    normalization = moments.finish()
    if normalization["fit_split"] != "train" or normalization["fit_day_count"] != 3000:
        raise ValueError("TRAIN-only normalization contract failed")
    _atomic_json(staging / "normalization.json", normalization)
    protocol = {
        "version": VERSION,
        "source_v31_manifest_sha256": source_info["v31_manifest_sha256"],
        "source_old_test_used": False,
        "transform_seed": TRANSFORM_SEED,
        "test_seed": TEST_SEED,
        "transform_version": TRANSFORM_VERSION,
        "promotion_fractions": PROMOTION_FRACTIONS,
        "urgent_slack_ranges_min": URGENT_SLACK_RANGES,
        "base_intensity": "1.0 except 100/high_load=0.5; lower frozen doses only when the 720 witness requires them",
        "payload_basis": "synthetic stress transform of historical assigned-vehicle tonnage proxy; not a measured load requirement",
        "service_time_basis": "preserved from source templates and synthetic V3 handling ranges",
        "order_count_and_processing_durations_preserved": True,
        "observed_route_matrices_preserved": True,
        "admission": "only route and complete-day 720 constructive-witness checks; no model score",
        "source_provenance": source_info.get("v2_source_provenance", {}),
        "builder_sha256": file_sha256(Path(__file__)),
        "transform_sha256": file_sha256(Path(v32_transform.__file__)),
    }
    _atomic_json(staging / "generation_protocol.json", protocol)
    files[(target / "normalization.json").relative_to(target.parents[2]).as_posix()] = file_sha256(staging / "normalization.json")
    files[(target / "generation_protocol.json").relative_to(target.parents[2]).as_posix()] = file_sha256(staging / "generation_protocol.json")
    files[(target / "test_generation.json").relative_to(target.parents[2]).as_posix()] = file_sha256(staging / "test_generation.json")
    _atomic_json(staging / "generation_report.json", report)
    files[(target / "generation_report.json").relative_to(target.parents[2]).as_posix()] = file_sha256(staging / "generation_report.json")
    files[(target / "source_receipt.json").relative_to(target.parents[2]).as_posix()] = file_sha256(staging / "source_receipt.json")
    manifest = {
        "version": VERSION,
        "complete": True,
        "counts": counts,
        "source_v31_manifest_sha256": source_info["v31_manifest_sha256"],
        "source_v31_test_contents_read": False,
        "source_v31_test_used": False,
        "new_test_seed": TEST_SEED,
        "test_contents_read": False,
        "test_rule_scores_persisted": False,
        "test_used_only_for_720_feasibility_admission": True,
        "normalization_sha256": file_sha256(staging / "normalization.json"),
        "protocol_sha256": file_sha256(staging / "generation_protocol.json"),
        "files": files,
        "records": sealed_records,
    }
    _atomic_json(staging / "manifest.json", manifest)
    return manifest


def build_v32(root: Path) -> dict:
    root = Path(root).resolve()
    source_root = root / V31_ROOT
    target = root / TARGET_ROOT
    staging = target.with_name(target.name + ".staging")
    if target.exists() or staging.exists():
        raise FileExistsError("V3.2 target or staging directory already exists")
    stage_diag = root / "diagnostics" / "ppo_rebuild_v32_20261113"
    old_diag = root / "diagnostics" / "ppo_rebuild_20261108"
    formal = json.loads((old_diag / "v3_formal_protocol.json").read_text(encoding="utf-8"))
    pilot = json.loads((old_diag / "v3_pilot_protocol.json").read_text(encoding="utf-8"))
    source_manifest = json.loads((source_root / "manifest.json").read_text(encoding="utf-8"))
    if (source_manifest.get("complete") is not True or
            source_manifest.get("test_contents_read") is not False or
            source_manifest.get("old_test_used") is not False):
        raise ValueError("V3.1 source is not a complete blind-test seal")
    stage_diag.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True)
    info = {"v31_manifest_sha256": file_sha256(source_root / "manifest.json")}
    _atomic_json(staging / "source_receipt.json", {
        **info, "v31_test_contents_read": False, "v31_test_used": False,
        "source_cohorts_read": ["train", "development", "confirmation"]})
    all_records, cohort_summaries = [], {}
    for cohort in ("train", "development", "confirmation"):
        rows, summary = _save_non_test(root, staging, cohort, source_root,
                                       source_manifest, pilot)
        all_records.extend(rows)
        cohort_summaries[cohort] = summary
        print(f"V3.2 {cohort} complete: {len(rows)}", flush=True)

    # A fresh TEST is sampled only from sealed TRAIN templates and is never
    # loaded or scored after generation. The old V3.1 TEST is not opened.
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.rebuild.v3_source import load_train_source
    config = ExperimentConfig.load(root / "configs" / "train_day_v2.yaml")
    source = load_train_source(config)
    if source.provenance["sealed_manifest_sha256"] != formal["source_sealed_v2_manifest_sha256"]:
        raise ValueError("sealed V2 TRAIN source differs from V3 formal provenance")
    info["v2_source_provenance"] = source.provenance
    iid, _ood = split_template_pools(
        source.templates, seed=formal["template_split_seed"],
        fraction=formal["ood_template_fraction_per_category_tonnage_layer"])
    masses = Counter()
    for template in iid:
        masses[template.required_category] += template.frequency
    iid_total = sum(masses.values())
    iid_source = replace(source, templates=iid,
                         category_weights={key: value / iid_total
                                           for key, value in sorted(masses.items())})
    existing_signatures = {row["signature_sha256"] for row in all_records}
    test_records, test_receipt = _generate_test(
        staging, iid_source, formal, pilot, existing_signatures)
    all_records.extend(test_records)
    print(f"V3.2 blind TEST generated: {len(test_records)}; old TEST untouched", flush=True)

    report = {"version": VERSION,
              "source_v31_manifest_sha256": info["v31_manifest_sha256"],
              "cohorts": cohort_summaries,
              "test_generation": {"count": test_receipt["count"],
                                  "attempt_count": test_receipt["attempt_count"],
                                  "old_test_used": False,
                                  "test_rule_scores_persisted": False},
              "non_test_day_count": sum(cohort_summaries[c]["count"]
                                         for c in ("train", "development", "confirmation")),
              "model_loaded_or_evaluated": False}
    manifest = _seal(staging, target, all_records, report, info)
    if file_sha256(source_root / "manifest.json") != info["v31_manifest_sha256"]:
        raise ValueError("sealed V3.1 manifest changed during V3.2 build")
    staging.rename(target)
    _atomic_json(stage_diag / "v32_receipt.json", {
        "complete": True, "target": TARGET_ROOT.as_posix(),
        "manifest_sha256": file_sha256(target / "manifest.json"),
        "counts": manifest["counts"],
        "old_test_contents_read": False,
        "new_test_contents_read_after_generation": False,
    })
    return manifest
