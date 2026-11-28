"""Read-only inventory of route-time evidence present in sealed V2 TRAIN days."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.route_evidence import RouteEvidence, validate_routing_cache
from vehicle_task_rl.routing.cache import load_routing_cache
from vehicle_task_rl.synthetic.day_audit import load_day_instances


def _check_sealed(root, manifest, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or file_sha256(path) != manifest["files"][relative]:
        raise ValueError(f"sealed TRAIN input differs: {relative}")
    return path


def main():
    project = Path(__file__).resolve().parents[1]
    config = ExperimentConfig.load(project / "configs/train_day_v2.yaml")
    root = Path(config.processed_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    precheck = json.loads((root / "precheck.json").read_text(encoding="utf-8"))
    node_sha = precheck["source_hashes"]["nodes"]
    road_sha = precheck["source_hashes"]["roads"]
    template_file = _check_sealed(root, manifest, "templates.jsonl")
    templates = {row["template_id"]: row for row in (
        json.loads(line) for line in template_file.read_text(encoding="utf-8").splitlines())}
    days = {day.instance_id: day for day in load_day_instances(root, "train")}
    records = [record for record in manifest["records"] if record["split"] == "train"]
    if len(days) != len(records) or len(records) != 300:
        raise ValueError("sealed TRAIN inventory is not the expected 300 days")
    routes = RouteEvidence()
    train_template_ids = set()
    parking_coords = set()
    for record in records:
        day = days[record["instance_id"]]
        metadata_path = _check_sealed(root, manifest, record["metadata_path"])
        cache_path = _check_sealed(root, manifest, record["cache_path"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        cache = load_routing_cache(cache_path)
        validate_routing_cache(day, cache, expected_node_hash=node_sha,
                               expected_paths_hash=road_sha)
        identities = metadata["template_ids"]
        if len(identities) != day.n_tasks:
            raise ValueError("TRAIN template identity length differs")
        for task, identity in zip(day.tasks, identities):
            template = templates[identity]
            if (task.required_category != template["required_category"] or
                    task.minimum_tonnage != template["minimum_tonnage"] or
                    (task.origin_lon, task.origin_lat) !=
                    (template["origin_lon"], template["origin_lat"]) or
                    (task.destination_lon, task.destination_lat) !=
                    (template["destination_lon"], template["destination_lat"])):
                raise ValueError("TRAIN task differs from sealed source template")
            train_template_ids.add(identity)
        parking_coords.update((v.initial_lon, v.initial_lat) for v in day.vehicles)
        routes.observe_day(day)
    selected = [templates[identity] for identity in sorted(train_template_ids)]
    origins = {(t["origin_lon"], t["origin_lat"]) for t in selected}
    destinations = {(t["destination_lon"], t["destination_lat"]) for t in selected}
    successor_total = len(destinations) * len(origins)
    initial_total = len(parking_coords) * len(origins)
    successor_present = sum(routes.contains(source, target)
                            for source in destinations for target in origins)
    initial_present = sum(routes.contains(source, target)
                          for source in parking_coords for target in origins)
    loaded_present = sum(routes.contains((t["origin_lon"], t["origin_lat"]),
                                         (t["destination_lon"], t["destination_lat"]))
                         for t in selected)
    missing = [(source, target) for source in sorted(destinations)
               for target in sorted(origins) if not routes.contains(source, target)]
    composed_hops = Counter()
    composed_minutes = []
    unreachable = 0
    for source, target in missing:
        try:
            path = routes.composed_path(source, target)
        except KeyError:
            unreachable += 1
            continue
        composed_hops[path["segment_count"]] += 1
        composed_minutes.append(path["minutes"])
    observed = [(source, target) for source in sorted(destinations)
                for target in sorted(origins) if routes.contains(source, target)]
    observed.sort(key=lambda pair: hashlib.sha256(repr(pair).encode("ascii")).digest())
    sample = observed[:128]
    alternative_count = 0
    shorter_count = 0
    alternative_ratios = []
    for source, target in sample:
        try:
            alternative = routes.composed_path(source, target, exclude_direct=True)
        except KeyError:
            continue
        alternative_count += 1
        direct = routes.time(source, target)
        if alternative["minutes"] + 1e-8 < direct:
            shorter_count += 1
        if direct > 0:
            alternative_ratios.append(alternative["minutes"] / direct)
    result = {"sealed_train_days": routes.day_count,
              "train_template_count_observed": len(train_template_ids),
              "unique_train_origins": len(origins),
              "unique_train_destinations": len(destinations),
              "unique_train_parking_coordinates": len(parking_coords),
              "route_observation_count": routes.observation_count,
              "unique_route_pair_count": routes.unique_pair_count,
              "unique_route_coordinate_count": routes.unique_coordinate_count,
              "successor_possible_coordinate_pairs": successor_total,
              "successor_observed_coordinate_pairs": successor_present,
              "successor_coverage_fraction": successor_present / successor_total,
              "initial_possible_coordinate_pairs": initial_total,
              "initial_observed_coordinate_pairs": initial_present,
              "initial_coverage_fraction": initial_present / initial_total,
              "loaded_template_routes_observed": loaded_present,
              "loaded_template_routes_total": len(selected),
              "missing_successor_pair_count": len(missing),
              "missing_successor_pair_unreachable_count": unreachable,
              "composed_missing_pair_hop_counts": dict(sorted(composed_hops.items())),
              "maximum_composed_missing_pair_minutes": max(composed_minutes, default=None),
              "observed_pair_holdout_sample_count": len(sample),
              "observed_pair_alternative_path_count": alternative_count,
              "observed_pair_alternative_shorter_count": shorter_count,
              "observed_pair_alternative_to_direct_ratio_min": min(alternative_ratios, default=None),
              "observed_pair_alternative_to_direct_ratio_max": max(alternative_ratios, default=None),
              "node_source_sha256": node_sha, "road_source_sha256": road_sha,
              "sealed_manifest_sha256": file_sha256(root / "manifest.json"),
              "old_test_day_contents_read": False,
              "interpretation": "Coverage counts exact road-derived coordinate pairs observed in sealed TRAIN caches. A missing pair may have a directed path composed of observed journeys; that time is an upper-bound route, not the original shortest path or a Euclidean estimate."}
    if any(not math.isfinite(v) for v in (result["successor_coverage_fraction"],
                                          result["initial_coverage_fraction"])):
        raise ValueError("invalid route coverage")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
