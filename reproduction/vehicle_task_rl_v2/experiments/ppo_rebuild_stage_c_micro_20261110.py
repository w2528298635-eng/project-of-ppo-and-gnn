"""Single-use, bounded three-seed V3 micro PPO learning gate (no TEST)."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments.ppo_rebuild_stage_c_20261110 import (
    START, TONNAGE_LEVELS, check_stage_c_budget, _atomic_json)
from experiments.single_case_probe_20261006 import BANK_HASH, load_bank
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import FeatureSchema
from vehicle_task_rl.rebuild.legacy_audit import file_sha256
from vehicle_task_rl.rebuild.v3_graph import V3GraphSchema, build_v3_state_graph
from vehicle_task_rl.rebuild.v3_micro_ppo import (
    collect_micro_rollout, greedy_micro_eval, micro_ppo_update)
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic


SEEDS = (2026111101, 2026111102, 2026111103)
UPDATES = 200
REPEATS = 4  # 24 complete days = at least 144 physical transitions per update.
EPOCHS = 2
MICROBATCH = 16
EFFECTIVE_BATCH = 128
LEARNING_RATE = 3e-4
TARGET_COMPLETE_KL = .03
MIN_RELATIVE_REDUCTION = .20
MAX_SIX_CASE_TARDINESS = 587.
FOUR_TASK_EXACT = {"diagnostic_tiny_0_4": 31.,
                   "diagnostic_tiny_1_4": 34.}


def micro_seed_gate(initial: dict, final: dict) -> bool:
    if set(initial) != set(final) or len(final) != 6:
        return False
    if not all(item.get("within_720") is True and
               math.isfinite(item.get("tardiness_min", float("nan"))) for item in final.values()):
        return False
    initial_sum = sum(item["tardiness_min"] for item in initial.values())
    final_sum = sum(item["tardiness_min"] for item in final.values())
    return bool(initial_sum > 0 and final_sum <= (1 - MIN_RELATIVE_REDUCTION) * initial_sum and
                final_sum <= MAX_SIX_CASE_TARDINESS and
                all(math.isclose(final[key]["tardiness_min"], exact, abs_tol=1e-7)
                    for key, exact in FOUR_TASK_EXACT.items()))


def main():
    root = Path(__file__).resolve().parents[1]
    stage = root / "diagnostics/ppo_rebuild_20261108"
    output = stage / "stage_c_micro_ppo.json"
    started = stage / "stage_c_micro_ppo_started.json"
    journal = stage / "stage_c_micro_ppo_journal.json"
    claim = stage / "stage_c_micro_ppo.claim"
    if output.exists() or started.exists() or claim.exists():
        raise FileExistsError("Stage C micro PPO is single-use")
    with claim.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        def budget():
            return json.loads((stage / "budget.json").read_text(encoding="utf-8"))
        def stop_work():
            try:
                check_stage_c_budget(budget(), now=int(time.time()))
            except TimeoutError:
                return True
            return False

        check_stage_c_budget(budget(), now=int(time.time()))
        representation_path = stage / "stage_c_representation.json"
        representation = json.loads(representation_path.read_text(encoding="utf-8"))
        if (representation.get("status") != "complete" or
                representation.get("representation_pass") is not True or
                representation.get("test_opened") is not False or
                representation.get("ppo_started") is not False):
            raise ValueError("successful Stage C representation identity required")
        source_paths = [root / name for name in representation["source_hashes"]]
        for path in source_paths:
            name = str(path.relative_to(root))
            if file_sha256(path) != representation["source_hashes"][name]:
                raise ValueError(f"Stage C representation source changed: {name}")
        own_paths = [Path(__file__), root / "src/vehicle_task_rl/rebuild/v3_micro_ppo.py",
                     representation_path]
        own_hashes = {str(path.relative_to(root)): file_sha256(path) for path in own_paths}
        bank_path = root / "results/tiny_overfit_probe_20261006/tiny_days.json"
        days = load_bank(bank_path, BANK_HASH)
        if len(days) != 6 or [day.n_tasks for day in days] != [4, 4, 6, 6, 8, 8]:
            raise ValueError("frozen micro bank identity changed")
        norm_path = root / "data/synthetic/real_templates_day_v31_20261110/normalization.json"
        normalization = json.loads(norm_path.read_text(encoding="utf-8"))
        schema = V3GraphSchema(FeatureSchema(
            tuple(normalization["vehicle_categories"]), tuple(normalization["task_types"]),
            normalization["continuous_mean"], normalization["continuous_std"]), TONNAGE_LEVELS)
        initial_graph = build_v3_state_graph(days[0], VehicleTaskEnv(
            balance_lambda=0., reward_scale_min=720., day_horizon_min=None).reset(days[0]), schema)
        _atomic_json(started, {"start_utc_epoch": START, "seeds": SEEDS,
                               "updates_per_seed": UPDATES, "repeats_per_case": REPEATS,
                               "epochs": EPOCHS, "microbatch": MICROBATCH,
                               "effective_batch": EFFECTIVE_BATCH,
                               "learning_rate": LEARNING_RATE,
                               "target_complete_categorical_kl": TARGET_COMPLETE_KL,
                               "min_relative_reduction": MIN_RELATIVE_REDUCTION,
                               "max_six_case_tardiness": MAX_SIX_CASE_TARDINESS,
                               "four_task_exact": FOUR_TASK_EXACT,
                               "source_hashes": own_hashes,
                               "test_opened": False, "confirmation_opened": False,
                               "oracle_in_gradients": False, "certificate_used": False})
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        reports = []
        try:
            for seed in SEEDS:
                if stop_work():
                    raise TimeoutError("Stage C safety tail reached before seed")
                print(f"micro PPO seed={seed} start", flush=True)
                with torch.random.fork_rng(devices=[0] if device.startswith("cuda") else []):
                    torch.manual_seed(seed)
                    model = V3ActorCritic(initial_graph.base.vehicle_x.shape[1],
                                          initial_graph.base.task_x.shape[1],
                                          initial_graph.context.shape[1],
                                          hidden_size=128, layers=2).to(device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
                    rng = np.random.default_rng(seed)
                    initial = greedy_micro_eval(model, days, schema, device=device,
                                                should_stop=stop_work)
                    history = []
                    for update in range(1, UPDATES + 1):
                        if stop_work():
                            raise TimeoutError("Stage C safety tail reached during micro PPO")
                        entries, rollout_tardiness = collect_micro_rollout(
                            model, days, schema, repeats=REPEATS, rng=rng, device=device,
                            should_stop=stop_work)
                        if len(entries) < EFFECTIVE_BATCH or len(rollout_tardiness) != 24:
                            raise ValueError("incomplete micro PPO physical exposure")
                        stats = micro_ppo_update(model, optimizer, entries, epochs=EPOCHS,
                            microbatch=MICROBATCH, effective_batch=EFFECTIVE_BATCH,
                            target_kl=TARGET_COMPLETE_KL, rng=rng, should_stop=stop_work)
                        stats.update({"update": update, "days": len(rollout_tardiness),
                                      "rollout_tardiness_mean": float(np.mean(rollout_tardiness))})
                        history.append(stats)
                        if update % 10 == 0 or update == UPDATES:
                            _atomic_json(journal, {"completed_seeds": reports,
                                "active_seed": seed, "active_updates": update,
                                "active_history": history,
                                "test_opened": False, "oracle_in_gradients": False})
                            print(f"seed={seed} update={update} rollout_mean={stats['rollout_tardiness_mean']:.2f} coverage={stats['optimization_coverage']:.3f}", flush=True)
                    final = greedy_micro_eval(model, days, schema, device=device,
                                              should_stop=stop_work)
                    checkpoint = root / "checkpoints/ppo_rebuild_stage_c_20261110" / f"micro_seed_{seed}.pt"
                    temporary = checkpoint.with_suffix(".tmp")
                    torch.save({"state_dict": model.state_dict(), "seed": seed,
                                "updates": UPDATES, "supervised_initialized": False,
                                "test_opened": False}, temporary)
                    temporary.replace(checkpoint)
                    finite_weights = all(torch.isfinite(tensor).all().item()
                                         for tensor in model.state_dict().values())
                    if not finite_weights:
                        raise FloatingPointError("nonfinite micro PPO checkpoint")
                    report = {"seed": seed, "updates": UPDATES,
                              "sampled_days": UPDATES * 24,
                              "sampled_transitions": sum(row["transitions"] for row in history),
                              "optimization_coverage_mean": float(np.mean(
                                  [row["optimization_coverage"] for row in history])),
                              "max_complete_categorical_kl": max(
                                  row["max_complete_categorical_kl"] for row in history),
                              "kl_stopped_updates": sum(row["kl_stopped"] for row in history),
                              "initial": initial, "final": final,
                              "initial_six_case_total": sum(x["tardiness_min"] for x in initial.values()),
                              "final_six_case_total": sum(x["tardiness_min"] for x in final.values()),
                              "seed_pass": micro_seed_gate(initial, final),
                              "checkpoint_sha256": file_sha256(checkpoint),
                              "finite_weights": True,
                              "oracle_in_gradients": False, "certificate_used": False}
                    reports.append(report)
                    _atomic_json(journal, {"completed_seeds": reports,
                                           "active_seed": None, "active_updates": None,
                                           "test_opened": False,
                                           "oracle_in_gradients": False})
                    print(f"micro PPO seed={seed} pass={report['seed_pass']} final={report['final_six_case_total']:.2f}", flush=True)
                    del optimizer, model
        finally:
            torch.set_num_threads(old_threads)
        for path in source_paths:
            name = str(path.relative_to(root))
            if file_sha256(path) != representation["source_hashes"][name]:
                raise ValueError(f"Stage C representation source changed after PPO: {name}")
        if any(file_sha256(path) != own_hashes[str(path.relative_to(root))]
               for path in own_paths):
            raise ValueError("Stage C micro PPO source or representation changed")
        check_stage_c_budget(budget(), now=int(time.time()))
        _atomic_json(output, {"status": "complete", "stage_c_micro_pass":
            len(reports) == len(SEEDS) and all(row["seed_pass"] for row in reports),
            "seeds": reports, "source_hashes_before_after_equal": True,
            "source_hashes": own_hashes, "test_opened": False,
            "confirmation_opened": False, "supervised_initialized": False,
            "oracle_in_gradients": False, "certificate_used": False,
            "budget_remains_active": True})
    finally:
        claim.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
