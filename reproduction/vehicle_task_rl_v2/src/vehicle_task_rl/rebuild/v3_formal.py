"""Frozen, score-blind split and identity helpers for formal V3 days."""

from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import pickle

import numpy as np

from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v3_pilot import assess_candidate, make_candidate


def split_template_pools(templates, *, seed: int, fraction: float):
    if not 0 < fraction < 0.5 or type(seed) is not int:
        raise ValueError("invalid template holdout contract")
    templates = tuple(templates)
    if len({t.template_id for t in templates}) != len(templates):
        raise ValueError("duplicate source template identity")
    layers = defaultdict(list)
    for template in templates:
        layers[(template.required_category, template.minimum_tonnage)].append(template)
    iid, ood = [], []
    for layer in sorted(layers):
        rows = sorted(layers[layer], key=lambda t: (
            hashlib.sha256(f"{seed}:{t.template_id}".encode("utf-8")).digest(),
            t.template_id))
        reserve = min(len(rows) - 1, max(1, round(fraction * len(rows)))) if len(rows) > 1 else 0
        ood.extend(rows[:reserve])
        iid.extend(rows[reserve:])
    if not iid or not ood:
        raise ValueError("template split produced an empty pool")
    return (tuple(sorted(iid, key=lambda t: t.template_id)),
            tuple(sorted(ood, key=lambda t: t.template_id)))


def allocate_counts(total: int, scales: tuple[int, ...], scenarios: tuple[str, ...]):
    if (type(total) is not int or total <= 0 or not scales or not scenarios or
            total % len(scales) or len(set(scales)) != len(scales) or
            len(set(scenarios)) != len(scenarios)):
        raise ValueError("formal count must divide evenly by distinct task scales")
    per_scale = total // len(scales)
    base, extras = divmod(per_scale, len(scenarios))
    return {(scale, scenario): base + int((scenario_index - scale_index) % len(scenarios) < extras)
            for scale_index, scale in enumerate(scales)
            for scenario_index, scenario in enumerate(scenarios)}


def complete_day_signature(day, trace: dict) -> str:
    identities = trace["template_ids"]
    if len(identities) != day.n_tasks or len({v.vehicle_id for v in day.vehicles}) != len(day.vehicles):
        raise ValueError("invalid complete day signature inputs")
    tasks = sorted((identity, task.load_min, task.loaded_travel_min,
                    task.unload_min, task.due_min)
                   for identity, task in zip(identities, day.tasks))
    payload = {"scenario": trace["scenario"],
               "fleet_ids": sorted(vehicle.vehicle_id for vehicle in day.vehicles),
               "tasks": tasks}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_formal_day(source, pilot_protocol: dict, *, cohort: str, scale: int,
                    scenario: str, slot: int, attempt: int):
    """One deterministic score-blind attempt under a frozen cohort seed."""
    if (cohort not in {"train", "development", "confirmation", "test", "ood"} or
            type(slot) is not int or slot < 0 or type(attempt) is not int or attempt < 0):
        raise ValueError("invalid formal cohort or attempt")
    identity = f"v3-{cohort}-{scale}-{scenario}-{slot:06d}-{attempt:02d}"
    day, trace = make_candidate(source, pilot_protocol, instance_id=identity,
                                task_count=scale, scenario=scenario)
    split = (DatasetSplit.TRAIN if cohort == "train" else
             DatasetSplit.TEST if cohort == "test" else DatasetSplit.VALIDATION)
    day = replace(day, split=split)
    return day, trace, assess_candidate(day, trace, pilot_protocol)


class TrainMoments:
    """Train-only population moments without retaining thousands of day matrices."""

    def __init__(self):
        self._stats = {}
        self.vehicle_categories = set()
        self.task_types = set()
        self.days = 0

    def add(self, day):
        if day.split != DatasetSplit.TRAIN:
            raise ValueError("normalization must use TRAIN days only")
        if not day.tasks or not day.vehicles:
            raise ValueError("empty TRAIN day")
        values = {
            "vehicle_tonnage": [v.tonnage for v in day.vehicles],
            "vehicle_available": [day.h_ref],
            "vehicle_workload": [day.h_ref],
            "longitude": ([v.initial_lon for v in day.vehicles] +
                          [x for t in day.tasks for x in (t.origin_lon, t.destination_lon)]),
            "latitude": ([v.initial_lat for v in day.vehicles] +
                         [x for t in day.tasks for x in (t.origin_lat, t.destination_lat)]),
            "minimum_tonnage": [t.minimum_tonnage for t in day.tasks],
            "load_min": [t.load_min for t in day.tasks],
            "loaded_travel_min": [t.loaded_travel_min for t in day.tasks],
            "unload_min": [t.unload_min for t in day.tasks],
            "due_min": [t.due_min for t in day.tasks],
            "empty_travel_min": ([x for row in day.initial_empty_min for x in row] +
                                 [x for row in day.successor_empty_min for x in row]),
        }
        for key, row in values.items():
            array = np.asarray(row, dtype=np.float64)
            if not np.isfinite(array).all():
                raise ValueError("nonfinite TRAIN normalization data")
            count, mean, m2 = self._stats.get(key, (0, 0.0, 0.0))
            part_count = len(array)
            part_mean = float(array.mean())
            part_m2 = float(np.square(array - part_mean).sum())
            new_count = count + part_count
            delta = part_mean - mean
            new_mean = mean + delta * part_count / new_count
            new_m2 = m2 + part_m2 + delta * delta * count * part_count / new_count
            self._stats[key] = (new_count, new_mean, new_m2)
        self.vehicle_categories.update(v.category for v in day.vehicles)
        self.task_types.update(t.task_type for t in day.tasks)
        self.days += 1

    def finish(self):
        if not self.days:
            raise ValueError("normalization requires TRAIN days")
        means = {key: float(mean) for key, (_count, mean, _m2) in self._stats.items()}
        stds = {key: max(float(math.sqrt(m2 / count)), 1e-8)
                for key, (count, _mean, m2) in self._stats.items()}
        for key in ("vehicle_available", "vehicle_workload"):
            count, mean, m2 = self._stats[key]
            merged_mean = mean * count / (count + 1)
            merged_m2 = m2 + mean * mean * count / (count + 1)
            means[key] = float(merged_mean)
            stds[key] = max(float(math.sqrt(merged_m2 / (count + 1))), 1e-8)
        return {"vehicle_categories": sorted(self.vehicle_categories),
                "task_types": sorted(self.task_types),
                "continuous_mean": means, "continuous_std": stds,
                "fit_split": "train", "fit_day_count": self.days}


def load_cohort(root: Path, cohort: str, *, allow_test=False):
    """Read only a sealed V3 cohort; TEST requires an explicit final-stage gate."""
    if cohort not in {"train", "development", "confirmation", "test", "ood"}:
        raise ValueError("unknown V3 cohort")
    if cohort == "test" and allow_test is not True:
        raise PermissionError("new TEST is sealed until the final confirmation gate")
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError("V3 manifest is not complete")
    rows = [record for record in manifest["records"] if record["cohort"] == cohort]
    if not rows:
        raise ValueError("V3 cohort is empty")
    expected_split = "train" if cohort == "train" else "test" if cohort == "test" else "validation"
    loaded = []
    for record in rows:
        name = record["instance_path"]
        path = (root / name).resolve()
        if (not path.is_relative_to(root) or not path.is_file() or
                file_sha256(path) != manifest["files"].get(name)):
            raise ValueError("V3 instance differs from sealed manifest")
        day = pickle.loads(path.read_bytes())
        if (record["split"] != expected_split or day.split.value != expected_split or
                day.instance_id != record["instance_id"] or
                day.n_tasks != record["task_count"]):
            raise ValueError("V3 cohort record and instance identity differ")
        loaded.append(day)
    return loaded


def recover_train_prefix(output: Path, formal: dict, source, pilot: dict,
                         protocol_sha256: str) -> dict:
    """Reconstruct a lost session only from an exact, deterministic TRAIN prefix.

    No incomplete TEST day is opened or replayed. A changed or orphaned byte
    fails closed; this is not a mechanism for resampling failed cohorts.
    """
    output = Path(output)
    if (not output.is_dir() or (output / "manifest.json").exists() or
            not (output / "progress.json").is_file()):
        raise ValueError("no incomplete formal V3 directory to recover")
    progress = json.loads((output / "progress.json").read_text(encoding="utf-8"))
    if (progress.get("status") != "in_progress" or
            progress.get("accepted_count") != progress.get("attempt_count")):
        raise ValueError("formal V3 progress has unjournaled rejection or terminal status")
    pools_path = output / "template_pools.json"
    pools = json.loads(pools_path.read_text(encoding="utf-8"))
    if (pools.get("formal_protocol_sha256") != protocol_sha256 or
            pools.get("source_provenance") != source.provenance):
        raise ValueError("formal V3 pool provenance differs from frozen inputs")
    instance_files = {p.relative_to(output).as_posix() for p in
                      (output / "instances").rglob("*.pkl")}
    metadata_files = {p.relative_to(output).as_posix() for p in
                      (output / "metadata").rglob("*.json")}
    if (any(not name.startswith("instances/train/") for name in instance_files) or
            any(not name.startswith("metadata/train/") for name in metadata_files)):
        raise ValueError("TRAIN-only recovery refuses held-out content")
    records, attempts, signatures = [], [], set()
    files = {"template_pools.json": file_sha256(pools_path)}
    moments = TrainMoments()
    completed_ids = set()
    train_spec = formal["cohorts"]["train"]
    train_protocol = dict(pilot, seed=train_spec["seed"])
    quota = allocate_counts(train_spec["count"], tuple(formal["task_counts"]),
                            tuple(formal["scenarios"]))
    gap = False
    for scale in formal["task_counts"]:
        for scenario in formal["scenarios"]:
            for slot in range(quota[(scale, scenario)]):
                identity = f"v3-train-{scale}-{scenario}-{slot:06d}-00"
                relative = f"instances/train/{identity}.pkl"
                metadata_relative = f"metadata/train/{identity}.json"
                present = relative in instance_files or metadata_relative in metadata_files
                if not present:
                    gap = True
                    continue
                if gap or relative not in instance_files or metadata_relative not in metadata_files:
                    raise ValueError("formal V3 TRAIN prefix has a gap or mismatched metadata")
                day, trace, verdict = make_formal_day(
                    source, train_protocol, cohort="train", scale=scale,
                    scenario=scenario, slot=slot, attempt=0)
                if not verdict["accepted"]:
                    raise ValueError("deterministic replay rejected an existing TRAIN day")
                saved = (output / relative).read_bytes()
                if saved != pickle.dumps(day, protocol=5):
                    raise ValueError("formal V3 deterministic replay differs from saved day")
                metadata = json.loads((output / metadata_relative).read_text(encoding="utf-8"))
                signature = complete_day_signature(day, trace)
                if (metadata.get("instance_id") != identity or
                        metadata.get("cohort") != "train" or
                        metadata.get("trace") != trace or
                        metadata.get("signature_sha256") != signature or
                        metadata.get("witness_rule") != verdict["witness_rule"] or
                        metadata.get("witness_action_pairs_sha256") !=
                        verdict["witness_action_pairs_sha256"] or
                        metadata.get("construction_witness_within_720") is not True or
                        metadata.get("formal_protocol_sha256") != protocol_sha256 or
                        metadata.get("reference_rule_metrics") != verdict["baseline_metrics"] or
                        signature in signatures):
                    raise ValueError("formal V3 deterministic replay differs from saved metadata")
                signatures.add(signature)
                files[relative] = file_sha256(output / relative)
                files[metadata_relative] = file_sha256(output / metadata_relative)
                records.append({"instance_id": identity, "cohort": "train",
                                "split": "train", "task_count": scale,
                                "scenario": scenario, "instance_path": relative,
                                "metadata_path": metadata_relative,
                                "signature_sha256": signature,
                                "witness_rule": verdict["witness_rule"],
                                "witness_action_pairs_sha256":
                                verdict["witness_action_pairs_sha256"]})
                attempts.append({"instance_id": identity, "cohort": "train",
                                 "scale": scale, "scenario": scenario,
                                 "accepted": True, "reasons": []})
                completed_ids.add(identity)
                moments.add(day)
                if len(records) % 100 == 0:
                    print(f"verified existing TRAIN prefix {len(records)}", flush=True)
    if (len(records) != len(instance_files) or len(records) != len(metadata_files) or
            progress["accepted_count"] > len(records)):
        raise ValueError("formal V3 TRAIN directory has orphaned or missing records")
    return {"records": records, "attempts": attempts, "signatures": signatures,
            "files": files, "moments": moments, "completed_ids": completed_ids}
