"""Read frozen V3.1 learning cohorts after the historical B3 seal closed.

This Stage C–E adapter deliberately has no TEST opening path. Stage F requires
its own confirmation and cross-split blind-test authorization.
"""

import json
from pathlib import Path
import pickle

from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v3_formal import complete_day_signature
from vehicle_task_rl.rebuild import v31_main


LEARNING_COHORTS = ("train", "development", "confirmation")


def _assert_b3_terminal(budget: dict) -> None:
    sessions = [item for item in budget.get("sessions", [])
                if item.get("stage") == "B3"]
    if len(sessions) != 1:
        raise ValueError("B3 terminal budget session missing or duplicated")
    session = sessions[0]
    start, end, elapsed = (session.get(key) for key in
                           ("start_utc_epoch", "end_utc_epoch", "elapsed_seconds"))
    limit = budget.get("stage_limits_seconds", {}).get("B3")
    if (not all(isinstance(value, int) and not isinstance(value, bool)
                for value in (start, end, elapsed, limit)) or
            end - start != elapsed or not 0 < elapsed < limit or
            (budget.get("stage") == "B3" and
             budget.get("status") != "stage_b3_complete")):
        raise ValueError("B3 terminal budget evidence invalid")


def load_v31_cohort(target_root: Path, cohort: str, *,
                    allow_test: bool = False) -> list[DailyInstance]:
    """Load a non-TEST cohort, rechecking the sealed bytes and prior B3 charge."""
    if cohort == "test":
        raise PermissionError("TEST requires the distinct Stage F authorization gate")
    if cohort not in LEARNING_COHORTS:
        raise ValueError("unknown V3.1 learning cohort")
    if allow_test:
        raise PermissionError("TEST permission is not accepted by the learning loader")
    target_root = Path(target_root).resolve()
    root = target_root.parents[2]
    stage = root / "diagnostics" / "ppo_rebuild_20261108"
    budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
    _assert_b3_terminal(budget)
    manifest_path = target_root / "manifest.json"
    normalization_path = target_root / "normalization.json"
    receipt = json.loads((stage / "v31_manifest_receipt.json").read_text(encoding="utf-8"))
    if (receipt.get("complete") is not True or
            receipt.get("manifest_sha256") != file_sha256(manifest_path) or
            receipt.get("normalization_sha256") != file_sha256(normalization_path)):
        raise ValueError("V3.1 receipt or normalization identity mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("complete") is not True or
            manifest.get("version") != "day-v31-main-20261110" or
            manifest.get("sealer_sha256") != file_sha256(Path(v31_main.__file__)) or
            manifest.get("normalization_sha256") != receipt["normalization_sha256"] or
            manifest.get("test_contents_read") is not False or
            manifest.get("old_test_used") is not False):
        raise ValueError("V3.1 sealer or manifest identity mismatch")
    selected = [r for r in manifest["records"] if r["cohort"] == cohort]
    if len(selected) != manifest["counts"].get(cohort):
        raise ValueError("V3.1 cohort count mismatch")
    loaded = []
    signatures = set()
    for record in selected:
        paths = []
        for field in ("instance_path", "metadata_path"):
            relative = record[field]
            path = (root / relative).resolve()
            if (not path.is_relative_to(root / "data" / "synthetic") or
                    file_sha256(path) != manifest["files"].get(relative)):
                raise ValueError("V3.1 learning input hash mismatch")
            paths.append(path)
        day = pickle.loads(paths[0].read_bytes())
        metadata = json.loads(paths[1].read_text(encoding="utf-8"))
        signature = complete_day_signature(day, metadata["trace"])
        if (not isinstance(day, DailyInstance) or
                day.instance_id != record["instance_id"] or
                day.n_tasks != record["task_count"] or
                day.split.value != record["split"] or
                metadata.get("signature_sha256") != signature or
                record.get("signature_sha256") != signature or
                signature in signatures):
            raise ValueError("V3.1 learning instance identity mismatch")
        signatures.add(signature)
        loaded.append(day)
    return loaded
