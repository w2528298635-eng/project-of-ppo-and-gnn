"""One B3 entry: fresh blind TEST, IID seal, independent OOD feasibility pilot."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import time

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v3_formal import split_template_pools
from vehicle_task_rl.rebuild.v3_pilot import assess_candidate, make_candidate
from vehicle_task_rl.rebuild.v3_source import load_train_source
from vehicle_task_rl.rebuild.v31_main import generate_new_test, seal_main


STAGE = Path("diagnostics/ppo_rebuild_20261108")
OLD = Path("data/synthetic/real_templates_day_v3_20261108")
NEW = Path("data/synthetic/real_templates_day_v31_20261110")
SOURCE_HASHES = {
    "formal": "260797bf42f536823de73d7c53262c363098c75a3ea229cb24410c54e16ad4a8",
    "pilot": "d156b140a5caaca15633eead9454602b5fdf5082801648217844b9f352dbd279",
    "pilot_attempts": "cda4771cc1b92a2a47d2cda22c1391ff20d5ada5e46f5f8db10e7d1f010c5065",
}


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def budget_check(budget: dict) -> None:
    now = time.time()
    current = budget["sessions"][-1]
    elapsed = now - current["start_utc_epoch"]
    active = budget["active_elapsed_seconds"] + elapsed
    if (budget.get("status") != "active" or budget.get("stage") != "B3" or
            current.get("stage") != "B3" or current.get("end_utc_epoch") is not None or
            now >= budget["calendar_deadline_utc_epoch"] - 1800 or
            active >= budget["active_limit_seconds"] - 1800 or
            elapsed >= budget["stage_limits_seconds"]["B3"] - 1800):
        raise TimeoutError("B3 stopped before its 1800-second safety tail")


def close_budget(stage: Path, *, success: bool) -> dict:
    path = stage / "budget.json"
    budget = json.loads(path.read_text(encoding="utf-8"))
    current = budget["sessions"][-1]
    if (budget.get("status") != "active" or budget.get("stage") != "B3" or
            current.get("stage") != "B3" or current.get("end_utc_epoch") is not None):
        raise ValueError("only the active B3 session may close")
    end = int(time.time())
    elapsed = max(0, end - current["start_utc_epoch"])
    current["elapsed_seconds"] = elapsed
    current["end_utc_epoch"] = end
    budget["stage_active_elapsed_seconds"] = elapsed
    budget["active_elapsed_seconds"] += elapsed
    within = (elapsed < budget["stage_limits_seconds"]["B3"] and
              budget["active_elapsed_seconds"] < budget["active_limit_seconds"] and
              end < budget["calendar_deadline_utc_epoch"])
    ready = False
    if success and within:
        manifest_receipt = stage / "v31_manifest_receipt.json"
        pilot_path = stage / "v31_ood_pilot.json"
        if manifest_receipt.is_file() and pilot_path.is_file():
            receipt = json.loads(manifest_receipt.read_text(encoding="utf-8"))
            pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
            ready = (receipt.get("complete") is True and
                     receipt.get("counts") == {"train": 3000,
                                               "development": 150,
                                               "confirmation": 150, "test": 300} and
                     pilot.get("candidate_count") == 180)
    budget["status"] = ("stage_b3_complete" if ready else
                        "failed_stage_budget" if not within else "failed_stage_b3")
    atomic_json(path, budget)
    return budget


def _cohort_source(source, templates):
    masses = Counter()
    for template in templates:
        masses[template.required_category] += template.frequency
    total = sum(masses.values())
    if total <= 0:
        raise ValueError("empty template cohort")
    return replace(source, templates=templates,
                   category_weights={category: mass / total
                                     for category, mass in sorted(masses.items())})


def _non_test_signatures(old: Path) -> set[str]:
    signatures = set()
    for cohort in ("train", "development", "confirmation"):
        for path in (old / "metadata" / cohort).glob("*.json"):
            metadata = json.loads(path.read_text(encoding="utf-8"))
            signature = metadata["signature_sha256"]
            if signature in signatures:
                raise ValueError("duplicate non-TEST day signature")
            signatures.add(signature)
    return signatures


def run_ood_pilot(source, pilot: dict, *, budget_guard) -> dict:
    protocol = dict(pilot, seed=2026111001)
    rows = []
    reasons = Counter()
    for scale in (60, 80, 100):
        for scenario in ("regular", "urgent", "high_load"):
            accepted = 0
            for candidate in range(20):
                budget_guard()
                identity = f"v3-v31-ood-pilot-{scale}-{scenario}-{candidate:03d}"
                try:
                    day, trace = make_candidate(source, protocol,
                                                instance_id=identity,
                                                task_count=scale, scenario=scenario)
                    verdict = assess_candidate(day, trace, protocol)
                    accepted += int(verdict["accepted"])
                    reasons.update(verdict["reasons"])
                except KeyError:
                    reasons["unobserved_or_unreachable_route"] += 1
                except ValueError as exc:
                    if "earliest completion leaves no 720-minute due window" not in str(exc):
                        raise
                    reasons["single_task_horizon"] += 1
            rows.append({"scale": scale, "scenario": scenario,
                         "candidate_count": 20, "witness_accepted": accepted})
    return {"version": "v31-ood-pilot-20261110", "seed": 2026111001,
            "candidate_count": 180, "strata": rows,
            "rejection_reasons": dict(reasons),
            "model_loaded_or_evaluated": False, "test_contents_read": False,
            "not_an_ood_evaluation_cohort": True}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    stage = root / STAGE
    old, new = root / OLD, root / NEW
    budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
    budget_check(budget)
    if new.exists():
        raise FileExistsError("V3.1 output already exists; do not rerun")
    formal_path = stage / "v3_formal_protocol.json"
    pilot_path = stage / "v3_pilot_protocol.json"
    attempts_path = stage / "v3_pilot_attempts.json"
    for name, path in {"formal": formal_path, "pilot": pilot_path,
                       "pilot_attempts": attempts_path}.items():
        if file_sha256(path) != SOURCE_HASHES[name]:
            raise ValueError(f"frozen {name} input changed")
    formal = json.loads(formal_path.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    source = load_train_source(ExperimentConfig.load(root / "configs/train_day_v2.yaml"))
    if source.provenance["sealed_manifest_sha256"] != formal["source_sealed_v2_manifest_sha256"]:
        raise ValueError("sealed TRAIN source differs from frozen formal input")
    iid, ood = split_template_pools(
        source.templates, seed=formal["template_split_seed"],
        fraction=formal["ood_template_fraction_per_category_tonnage_layer"])
    iid_source, ood_source = _cohort_source(source, iid), _cohort_source(source, ood)
    guard = lambda: budget_check(json.loads((stage / "budget.json").read_text(encoding="utf-8")))
    signatures = _non_test_signatures(old)
    if len(signatures) != 3300:
        raise ValueError("non-TEST source signature count mismatch")
    guard()
    test_receipt = generate_new_test(iid_source, pilot, formal, new,
                                     seed=2026111014, budget_check=guard,
                                     existing_signatures=signatures)
    print(f"new blind TEST generated count={test_receipt['count']}", flush=True)
    guard()
    manifest = seal_main(old, new, formal, source_hashes=SOURCE_HASHES)
    atomic_json(stage / "v31_manifest_receipt.json", {
        "complete": True, "counts": manifest["counts"],
        "runner_sha256": file_sha256(Path(__file__)),
        "manifest_sha256": file_sha256(new / "manifest.json"),
        "normalization_sha256": manifest["normalization_sha256"],
        "source_failed_v3_directory": manifest["source_failed_v3_directory"],
        "test_contents_read": False})
    print("V3.1 IID main seal published; TEST not opened", flush=True)
    guard()
    pilot_report = run_ood_pilot(ood_source, pilot, budget_guard=guard)
    atomic_json(stage / "v31_ood_pilot.json", pilot_report)
    guard()
    print("OOD feasibility pilot complete", flush=True)


if __name__ == "__main__":
    succeeded = False
    try:
        main()
        succeeded = True
    finally:
        stage = Path(__file__).resolve().parents[1] / STAGE
        closed = close_budget(stage, success=succeeded)
        print(f"B3 terminal status={closed['status']}", flush=True)
