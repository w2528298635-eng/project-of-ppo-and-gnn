"""One frozen, matched-budget micro representation gate; no TEST or PPO yet."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
from pathlib import Path
import time

import torch

from experiments.single_case_probe_20261006 import BANK_HASH, load_bank
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v31_reader import load_v31_cohort
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema
from vehicle_task_rl.rebuild.v3_micro import collect_exact_labels, variant_days
from vehicle_task_rl.rebuild.v3_supervised import fit_supervised


START = 1794249957
LIMIT = 43200
TAIL = 1800
SEED = 20261110
STEPS = 600
LABELS = 96
TONNAGE_LEVELS = (1.495, 1.6, 1.8, 2.0, 3.0, 5.0, 6.0, 8.0, 10.0)
CONTRAST_INITIAL = (29.0, 58.0, 85.0, 32.0, 31.0)


def check_stage_c_budget(budget: dict, *, now: int,
                         expected_start: int = START) -> int:
    sessions = [row for row in budget.get("sessions", []) if row.get("stage") == "C"]
    if (budget.get("stage") != "C" or budget.get("status") != "stage_c_active" or
            len(sessions) != 1 or sessions[0].get("end_utc_epoch") is not None or
            budget.get("stage_limits_seconds", {}).get("C") != LIMIT):
        raise ValueError("Stage C active budget identity differs")
    if sessions[0].get("start_utc_epoch") != expected_start:
        raise ValueError("Stage C fixed start differs")
    elapsed = now - expected_start
    if elapsed < 0:
        raise ValueError("Stage C clock precedes fixed start")
    if (elapsed >= LIMIT - TAIL or
            now >= budget.get("calendar_deadline_utc_epoch", 0) - TAIL):
        raise TimeoutError("Stage C budget safety tail reached")
    return elapsed


def representation_gate(report: dict) -> bool:
    return bool(report.get("architecture") == "v3" and
                report.get("steps") == STEPS and
                report.get("label_count") == LABELS and
                report.get("final_hit_rate", 0) >= .95 and
                len(report.get("counterexample_initial_hits", {})) == 5 and
                all(report["counterexample_initial_hits"].values()))


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _save_checkpoint(path: Path, model) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "seed": SEED,
                "steps": STEPS, "supervised_only": True}, temporary)
    temporary.replace(path)
    return file_sha256(path)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    stage = root / "diagnostics" / "ppo_rebuild_20261108"
    output = stage / "stage_c_representation.json"
    started = stage / "stage_c_representation_started.json"
    claim = stage / "stage_c_representation.claim"
    if output.exists() or started.exists():
        raise FileExistsError("Stage C representation run is single-use")
    with claim.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        def stop_work():
            budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
            try:
                check_stage_c_budget(budget, now=int(time.time()))
            except TimeoutError:
                return True
            return False

        budget = json.loads((stage / "budget.json").read_text(encoding="utf-8"))
        check_stage_c_budget(budget, now=int(time.time()))
        data_root = root / "data" / "synthetic" / "real_templates_day_v31_20261110"
        bank_path = root / "results" / "tiny_overfit_probe_20261006" / "tiny_days.json"
        reference_path = root / "results" / "tiny_overfit_probe_20261006" / "references.json"
        normalization_path = data_root / "normalization.json"
        manifest_path = data_root / "manifest.json"
        source_paths = (bank_path, reference_path, normalization_path, manifest_path,
                        Path(__file__),
                        root / "src/vehicle_task_rl/rebuild/v31_main.py",
                        root / "src/vehicle_task_rl/rebuild/v31_reader.py",
                        root / "src/vehicle_task_rl/rebuild/v3_graph.py",
                        root / "src/vehicle_task_rl/rebuild/v3_model.py",
                        root / "src/vehicle_task_rl/rebuild/v3_oracle.py",
                        root / "src/vehicle_task_rl/rebuild/v3_micro.py",
                        root / "src/vehicle_task_rl/rebuild/v3_supervised.py")
        before = {str(path.relative_to(root)): file_sha256(path) for path in source_paths}
        train = load_v31_cohort(data_root, "train")
        levels = tuple(sorted({task.minimum_tonnage for day in train for task in day.tasks}))
        if levels != TONNAGE_LEVELS:
            raise ValueError("V3.1 TRAIN tonnage thresholds differ from frozen micro schema")
        del train
        normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
        if normalization.get("fit_split") != "train" or normalization.get("fit_day_count") != 3000:
            raise ValueError("V3.1 normalization provenance differs")
        schema = V3GraphSchema(FeatureSchema(
            tuple(normalization["vehicle_categories"]),
            tuple(normalization["task_types"]),
            normalization["continuous_mean"], normalization["continuous_std"]), levels)
        bank = load_bank(bank_path, BANK_HASH)
        variants = variant_days(bank)
        labels, oracle = collect_exact_labels(bank + variants, schema)
        references = {row["instance_id"]: row["total_tardiness"] for row in
                      json.loads(reference_path.read_text(encoding="utf-8"))["exact"]}
        if (len(labels) != LABELS or sum(oracle["initial_exact_tardiness"][d.instance_id]
                                          for d in bank) != 542. or
                any(oracle["initial_exact_tardiness"][d.instance_id] !=
                    references[d.instance_id] for d in bank) or
                tuple(oracle["initial_exact_tardiness"][d.instance_id]
                      for d in variants) != CONTRAST_INITIAL):
            raise ValueError("frozen exact micro labels differ from pre-model references")
        if stop_work():
            raise TimeoutError("Stage C budget reached before representation fit")
        _atomic_json(started, {"start_utc_epoch": START, "source_hashes": before,
                               "case_count": len(bank + variants), "label_count": len(labels),
                               "test_opened": False, "model_training_started": True})
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        reports = {}
        hashes = {}
        for architecture in ("old", "v3"):
            print(f"supervised {architecture} start", flush=True)
            model, report = fit_supervised(labels, architecture=architecture,
                                           seed=SEED, steps=STEPS, batch_size=16,
                                           hidden_size=128, device=device,
                                           should_stop=stop_work)
            reports[architecture] = report
            checkpoint = root / "checkpoints" / "ppo_rebuild_stage_c_20261110" / f"{architecture}_representation.pt"
            hashes[architecture] = _save_checkpoint(checkpoint, model)
            print(f"supervised {architecture} final_hit_rate={report['final_hit_rate']:.4f}",
                  flush=True)
            del model
        after = {str(path.relative_to(root)): file_sha256(path) for path in source_paths}
        if before != after:
            raise ValueError("Stage C source or data identity changed during fit")
        check_stage_c_budget(json.loads((stage / "budget.json").read_text(encoding="utf-8")),
                             now=int(time.time()))
        report = {"status": "complete", "representation_pass": representation_gate(reports["v3"]),
                  "old": reports["old"], "v3": reports["v3"], "oracle": oracle,
                  "source_hashes_before_after_equal": True, "source_hashes": before,
                  "checkpoint_sha256": hashes, "device": device,
                  "test_opened": False, "confirmation_opened": False,
                  "ppo_started": False, "stage_c_budget_remains_active": True}
        _atomic_json(output, report)
        print(f"Stage C representation pass={report['representation_pass']}", flush=True)
    finally:
        claim.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
