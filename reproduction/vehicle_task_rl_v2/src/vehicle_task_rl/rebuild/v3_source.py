"""Resolve auditable V3 inputs solely from sealed historical TRAIN artifacts."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.route_evidence import RouteEvidence, validate_routing_cache
from vehicle_task_rl.routing.cache import load_routing_cache
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.synthetic.schema import Template


def sealed_path(root: Path, manifest: dict, relative: str) -> Path:
    root = Path(root).resolve()
    path = (root / relative).resolve()
    expected = manifest.get("files", {}).get(relative)
    if (not path.is_relative_to(root) or not path.is_file() or
            expected is None or file_sha256(path) != expected):
        raise ValueError(f"sealed TRAIN input differs: {relative}")
    return path


@dataclass(slots=True)
class TrainSource:
    routes: RouteEvidence
    templates: tuple[Template, ...]
    vehicles: tuple
    category_weights: dict[str, float]
    provenance: dict


def load_train_source(config) -> TrainSource:
    """Authenticate 300 TRAIN day matrices, cache identities and source templates."""
    root = Path(config.processed_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    precheck_path = sealed_path(root, manifest, "precheck.json")
    precheck = json.loads(precheck_path.read_text(encoding="utf-8"))
    if precheck.get("passed") is not True:
        raise ValueError("sealed TRAIN precheck not approved")
    source_hashes = precheck["source_hashes"]
    if file_sha256(Path(config.project_root) / "data/processed/vehicles.csv") != source_hashes["vehicles"]:
        raise ValueError("historical fleet source changed")
    template_path = sealed_path(root, manifest, "templates.jsonl")
    by_template = {row.template_id: row for row in (
        Template(**json.loads(line)) for line in template_path.read_text(encoding="utf-8").splitlines())}
    days = {day.instance_id: day for day in load_day_instances(root, "train")}
    records = [record for record in manifest["records"] if record["split"] == "train"]
    if len(days) != len(records) or len(records) != 300:
        raise ValueError("sealed TRAIN inventory is not 300 days")
    routes = RouteEvidence()
    train_template_ids = set()
    vehicles = {}
    for record in records:
        day = days[record["instance_id"]]
        metadata_path = sealed_path(root, manifest, record["metadata_path"])
        cache_path = sealed_path(root, manifest, record["cache_path"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        cache = load_routing_cache(cache_path)
        if cache.metadata.get("source_hashes") != source_hashes:
            raise ValueError("TRAIN route cache source manifest differs")
        validate_routing_cache(day, cache,
            expected_node_hash=source_hashes["nodes"],
            expected_paths_hash=source_hashes["roads"])
        identities = metadata["template_ids"]
        if len(identities) != day.n_tasks:
            raise ValueError("TRAIN template identity length differs")
        for task, identity in zip(day.tasks, identities):
            template = by_template[identity]
            if (task.required_category != template.required_category or
                    task.minimum_tonnage != template.minimum_tonnage or
                    (task.origin_lon, task.origin_lat) !=
                    (template.origin_lon, template.origin_lat) or
                    (task.destination_lon, task.destination_lat) !=
                    (template.destination_lon, template.destination_lat)):
                raise ValueError("TRAIN task differs from sealed source template")
            train_template_ids.add(identity)
        for vehicle in day.vehicles:
            if vehicle.vehicle_id in vehicles and vehicles[vehicle.vehicle_id] != vehicle:
                raise ValueError("TRAIN fleet identity differs between days")
            vehicles[vehicle.vehicle_id] = vehicle
        routes.observe_day(day)
    templates = tuple(by_template[identity] for identity in sorted(train_template_ids))
    masses = Counter()
    for template in templates:
        masses[template.required_category] += template.frequency
    weights = {category: masses[category] / sum(masses.values()) for category in sorted(masses)}
    provenance = {"sealed_manifest_sha256": file_sha256(root / "manifest.json"),
                  "node_source_sha256": source_hashes["nodes"],
                  "road_source_sha256": source_hashes["roads"],
                  "fleet_source_sha256": source_hashes["vehicles"],
                  "sealed_train_days": routes.day_count,
                  "train_template_count": len(templates),
                  "train_fleet_count": len(vehicles),
                  "route_observations": routes.observation_count,
                  "old_test_day_contents_read": False}
    return TrainSource(routes, templates,
                       tuple(vehicles[identity] for identity in sorted(vehicles)),
                       weights, provenance)
