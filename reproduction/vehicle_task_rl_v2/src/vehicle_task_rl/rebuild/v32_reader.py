"""Read a sealed V3.2 learning cohort while keeping TEST closed by default."""

import json
from pathlib import Path
import pickle

from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v32_main import VERSION, day_signature


LEARNING_COHORTS = ("train", "development", "confirmation")


def load_v32_cohort(target_root: Path, cohort: str, *,
                    allow_test: bool = False) -> list[DailyInstance]:
    if cohort == "test" or allow_test:
        raise PermissionError("V3.2 TEST requires the final confirmation gate")
    if cohort not in LEARNING_COHORTS:
        raise ValueError("unknown V3.2 learning cohort")
    target_root = Path(target_root).resolve()
    root = target_root.parents[2]
    manifest_path = target_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("complete") is not True or
            manifest.get("version") != VERSION or
            manifest.get("test_contents_read") is not False):
        raise ValueError("V3.2 manifest is incomplete or invalid")
    if file_sha256(target_root / "normalization.json") != manifest.get("normalization_sha256"):
        raise ValueError("V3.2 normalization differs from sealed manifest")
    rows = [row for row in manifest["records"] if row["cohort"] == cohort]
    if len(rows) != manifest["counts"].get(cohort):
        raise ValueError("V3.2 cohort count mismatch")
    loaded, signatures = [], set()
    for row in rows:
        instance_rel, metadata_rel = row["instance_path"], row["metadata_path"]
        instance_path = (target_root / instance_rel).resolve()
        metadata_path = (target_root / metadata_rel).resolve()
        instance_manifest_key = instance_path.relative_to(root).as_posix()
        metadata_manifest_key = metadata_path.relative_to(root).as_posix()
        if (not instance_path.is_relative_to(target_root) or
                not metadata_path.is_relative_to(target_root) or
                file_sha256(instance_path) != manifest["files"].get(instance_manifest_key) or
                file_sha256(metadata_path) != manifest["files"].get(metadata_manifest_key)):
            raise ValueError("V3.2 data file differs from sealed hash")
        day = pickle.loads(instance_path.read_bytes())
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        signature = day_signature(day, metadata["trace"]["template_ids"], row["scenario"])
        if (not isinstance(day, DailyInstance) or
                day.instance_id != row["instance_id"] or
                metadata.get("signature_sha256") != signature or
                signature != row.get("signature_sha256") or
                signature in signatures):
            raise ValueError("V3.2 instance identity or signature mismatch")
        signatures.add(signature)
        loaded.append(day)
    return loaded
