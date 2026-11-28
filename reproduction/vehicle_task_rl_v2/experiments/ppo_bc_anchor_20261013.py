"""Frozen TRAIN-only drift gate for the BC-reference PPO experiment.

The gate is descriptive. It cannot establish that policy drift caused the
previous validation loss, and it never reads validation or test outcomes.
"""

from __future__ import annotations

import math
import argparse
import copy
from contextlib import contextmanager
from pathlib import Path
import time

import numpy as np
import torch


RUN = "ppo_bc_anchor_20261013"
START = 1791854483
DEADLINE = 1791868883
NO_NEW_COMPUTE = DEADLINE - 1200
PARENT_SHA = "4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3"
OLD_PPO_SHA = "f05e5305a69622f524db6fba20b055a43d8b29bff9eb295add1fe86513215302"
SEED = 13101301
NAMES = ("control", "anchored")


def launch_allowed(report: dict, *, now: float) -> bool:
    if not math.isfinite(now) or now < START or now >= NO_NEW_COMPUTE:
        raise TimeoutError("Original stage window has no formal-compute allowance")
    if (report.get("gate", {}).get("passed") is not True
            or report.get("train_only") is not True
            or report.get("test_days_read") is not False):
        raise ValueError("Frozen TRAIN-only drift gate did not pass")
    return True


def make_arms(parent, schema, should_stop=lambda: False):
    from experiments.ppo_bc_anchor_kernel_20261013 import AnchoredPPO
    arms = {}
    for name in NAMES:
        model = copy.deepcopy(parent)
        reference = copy.deepcopy(parent)
        for parameter in model.parameters():
            parameter.requires_grad_(True)
            parameter.grad = None
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
        policy = AnchoredPPO(model, optimizer, schema, reference=reference,
                             beta=float(name == "anchored"), top_k=5,
                             clip_ratio=.2, entropy_coefficient=.01,
                             value_coefficient=.5, max_grad_norm=.5, epochs=4,
                             minibatch_size=32, action_time_features=True,
                             target_kl=.02, full_buffer_diagnostics=True,
                             should_stop=should_stop)
        arms[name] = {"model": model, "optimizer": optimizer,
                      "ppo": policy, "counts": [0] * 12}
    return arms


def source_paths(root: Path) -> list[Path]:
    root = Path(root)
    # Capture the original implementation before borrowing its module globals.
    original = _ORIGINAL_GAIN_SOURCE
    old_diagnostics = root / "diagnostics/ppo_actor_baseline_gain_20261010"
    borrowed_diagnostics = root / "diagnostics" / _gain.RUN
    stable = [p for p in original(root) if p.parent != borrowed_diagnostics]
    return sorted(set([*stable, old_diagnostics / "coordinator.py",
                       old_diagnostics / "protocol_frozen.json",
                       root / "experiments/ppo_bc_anchor_20261013.py",
                       root / "experiments/ppo_bc_anchor_kernel_20261013.py",
                       root / "tests/day/test_ppo_bc_anchor_20261013.py",
                       root / "diagnostics/ppo_bc_anchor_20261013/设计冻结.md",
                       root / "docs/superpowers/plans/2026-10-13-ppo-bc-anchor.md"]))


def anchor_comparisons(report: dict) -> dict:
    from experiments import ppo_progress_batch_probe_20261009 as progress
    return {"comparisons": {split: {name: progress.paired_comparison(
        report["arms"][name][split], report["initial"][split]) for name in NAMES}
        for split in ("train", "validation")},
        "treatment_vs_control": {split: progress.paired_comparison(
            report["arms"]["anchored"][split], report["arms"]["control"][split])
            for split in ("train", "validation")},
        "screening": {name: progress.screening_gate(report["arms"][name], report["initial"])
                      for name in NAMES},
        "single_seed_only": True, "stable_gain_claim": False,
        "causal_failure_explanation_proven": False, "test_evaluation": False}


from experiments import ppo_actor_baseline_gain_20261010 as _gain
_ORIGINAL_GAIN_SOURCE = _gain.source_paths


@contextmanager
def borrowed_runtime():
    """Scope the already-tested paired collection/checkpoint code; restore it."""
    gain = _gain
    values = dict(RUN=RUN, EPOCH=START, LIMIT=14400, DEADLINE=DEADLINE,
                  SEED=SEED, NAMES=NAMES, make_arms=make_arms,
                  source_paths=source_paths, gain_comparisons=anchor_comparisons)
    before = {key: getattr(gain, key) for key in values}
    try:
        for key, value in values.items():
            setattr(gain, key, value)
        with gain.runtime(), gain.progress_runtime():
            yield
    finally:
        for key, value in before.items():
            setattr(gain, key, value)


def publication_gate(summary: dict, budget: dict, *, owner_pid: int,
                     observed_pid: int, observed_returncode: int,
                     locks_clear: bool, now: float) -> dict:
    if (type(owner_pid) is not int or owner_pid <= 0 or observed_pid != owner_pid
            or type(observed_returncode) is not int or observed_returncode != 0
            or locks_clear is not True):
        raise ValueError("Actual matching worker exit0 and clear lock required")
    if (budget.get("epoch") != START or budget.get("deadline") != DEADLINE
            or budget.get("limit_seconds") != 14400
            or budget.get("session_start_utc") is not None
            or budget.get("sessions") != 1):
        raise ValueError("Original closed continuous ledger required")
    elapsed = budget.get("elapsed_seconds")
    if (not math.isfinite(now) or now >= DEADLINE or now < START
            or type(elapsed) not in (float, int) or not math.isfinite(elapsed)
            or max(elapsed, now - START) >= 14400):
        raise TimeoutError("Original four-hour publication deadline exhausted")
    if (summary.get("status") != "verified_pending_exit"
            or summary.get("training_complete") is not True
            or summary.get("safety_verified") is not True
            or summary.get("formal_data_modified") is not False
            or summary.get("blocks_completed") != 6
            or summary.get("complete") is not False):
        raise ValueError("Only safe complete paired pending run may publish")
    return {**summary, "status": "complete", "complete": True,
            "owner_exit_verified": True, "worker_exit_verified": True}


def categorical_reference_kl(
    reference_logits: torch.Tensor,
    current_logits: torch.Tensor,
    counts: list[int] | tuple[int, ...],
) -> torch.Tensor:
    """Return exact KL(reference || current) on each identical action support."""
    if (reference_logits.ndim != 1 or current_logits.ndim != 1
            or reference_logits.shape != current_logits.shape
            or reference_logits.device != current_logits.device
            or not counts or any(type(n) is not int or n <= 0 for n in counts)
            or sum(counts) != reference_logits.numel()
            or not torch.isfinite(reference_logits).all()
            or not torch.isfinite(current_logits).all()):
        raise ValueError("Identical finite nonempty categorical supports required")
    rows = []
    offset = 0
    frozen = reference_logits.detach()
    for count in counts:
        ref = torch.log_softmax(frozen[offset:offset + count], dim=0)
        now = torch.log_softmax(current_logits[offset:offset + count], dim=0)
        rows.append(torch.sum(ref.exp() * (ref - now)))
        offset += count
    result = torch.stack(rows)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite complete-distribution KL")
    return result


def drift_gate(values: list[float] | np.ndarray) -> dict[str, float | bool | int]:
    """Frozen 48-state pretraining screen, never tuned to its answer."""
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (48,) or not np.isfinite(array).all() or (array < -1e-7).any():
        raise ValueError("Exactly 48 finite nonnegative TRAIN KL values required")
    mean = float(array.mean())
    p95 = float(np.quantile(array, .95))
    if not all(math.isfinite(x) for x in (mean, p95)):
        raise FloatingPointError("Nonfinite drift statistics")
    return {"states": 48, "mean_kl": mean, "p95_kl": p95,
            "passed": bool(mean >= .02 and p95 >= .05)}


def run_gate(root: Path) -> int:
    """Single-use old-TRAIN/old-checkpoint gate; no optimization or VAL/TEST."""
    from experiments.critic_probe.runner import atomic_json, load_probe_checkpoint
    from experiments.critic_probe.trajectory import load_day_verified, load_frozen_parent, sha
    from experiments.ppo_action_branch_audit_20261010 import restore_prefix
    from experiments.ppo_gradient_components_20261009 import validate_record
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.domain import DatasetSplit
    from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
    from vehicle_task_rl.synthetic.day_audit import load_day_instances

    root = Path(root).resolve()
    out = root / "results" / RUN
    if out.exists():
        raise FileExistsError("Frozen gate already attempted; no retry")
    out.mkdir(parents=True)
    summary = {"run": RUN, "status": "gate_running", "complete": False,
               "training_started": False, "test_days_read": False, "started_utc": START}
    atomic_json(out / "summary.json", summary)
    try:
        if time.time() >= NO_NEW_COMPUTE:
            raise TimeoutError("Original four-hour authorization no longer has training allowance")
        torch.set_num_threads(2)
        cfg = ExperimentConfig.load(root / "configs/train_day_v2.yaml")
        parent_path = cfg.checkpoints_dir / "best_validation.pt"
        old_path = root / "checkpoints/real_template_day_v2_ppo_20261006/latest.pt"
        if sha(parent_path) != PARENT_SHA or sha(old_path) != OLD_PPO_SHA:
            raise ValueError("Frozen BC4/old PPO checkpoint SHA changed")
        old_state = torch.load(old_path, map_location="cpu", weights_only=False)
        if (old_state.get("metadata", {}).get("update") != 80
                or old_state["metadata"].get("phase") != "complete"
                or len(old_state.get("model_state", {})) != 66
                or any(not torch.isfinite(t).all() for t in old_state["model_state"].values())):
            raise ValueError("Finite original PPO80 final model required")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        parent, schema, _ = load_frozen_parent(cfg, parent_path, PARENT_SHA, device)
        old = copy.deepcopy(parent)
        old.load_state_dict(old_state["model_state"], strict=True)
        old.eval()
        for parameter in old.parameters():
            parameter.requires_grad_(False)
        cache_pointer = root / "checkpoints/critic_warmup_probe_20261006/latest.pt"
        cache = load_probe_checkpoint(cache_pointer)
        if cache.get("phase") != "terminal" or len(cache.get("collected", [])) != 300:
            raise ValueError("Complete original TRAIN cache required")
        collected = {row["instance_id"]: row for row in cache["collected"]}
        if len(collected) != 300:
            raise ValueError("Unique complete cache-day identity required")
        all_train = load_day_instances(cfg.processed_dir, "train")
        selected = []
        for scale in (60, 80, 100):
            group = sorted((day for day in all_train if day.n_tasks == scale),
                           key=lambda day: day.instance_id)
            if len(group) != 100 or any(day.split != DatasetSplit.TRAIN for day in group):
                raise ValueError("Frozen scale-balanced TRAIN pool changed")
            selected.extend(group[:4])
        cache_root = root / "diagnostics/critic_warmup_probe_20261006/trajectories"
        input_files = [parent_path, old_path, cache_pointer,
                       root / "configs/train_day_v2.yaml", cfg.processed_dir / "normalization.json"]
        rows = []
        with torch.no_grad():
            for day in selected:
                if time.time() >= NO_NEW_COMPUTE:
                    raise TimeoutError("Frozen gate allowance exhausted")
                pointer = collected[day.instance_id]
                path = cache_root / pointer["file"]
                record = load_day_verified(path, pointer["sha256"])
                validate_record(record)
                if record["instance_id"] != day.instance_id or record["scale"] != day.n_tasks:
                    raise ValueError("Foreign TRAIN cache day")
                input_files.append(path)
                template = build_state_graph_template(day, schema)
                for step in (0, day.n_tasks // 4, day.n_tasks // 2, 3 * day.n_tasks // 4):
                    env, observation, _ = restore_prefix(day, record["actions"][:step],
                                                         lambda: time.time() >= NO_NEW_COMPUTE)
                    graph = build_state_graph(day, observation, schema, 5, template=template,
                                              action_time_features=True)
                    if (not np.array_equal(graph.action_pairs, env.feasible_actions())
                            or not np.array_equal(graph.action_pairs, record["allowed_actions"][step])):
                        raise ValueError("Frozen complete action support differs")
                    ref_logits, _ = parent(graph.to(device))
                    old_logits, _ = old(graph.to(device))
                    kl = categorical_reference_kl(ref_logits.reshape(-1), old_logits.reshape(-1),
                                                  [len(graph.action_pairs)])
                    rows.append({"instance_id": day.instance_id, "scale": day.n_tasks,
                                 "step": step, "candidate_count": len(graph.action_pairs),
                                 "kl_bc_to_ppo80": float(kl.item())})
        verdict = drift_gate([row["kl_bc_to_ppo80"] for row in rows])
        before = {str(p.resolve()): sha(p) for p in input_files}
        if {str(p.resolve()): sha(p) for p in input_files} != before:
            raise ValueError("Frozen gate inputs changed")
        report = {"run": RUN, "gate": verdict, "rows": rows,
                  "input_sha256": before, "parent_sha256": PARENT_SHA,
                  "old_ppo_pointer_sha256": OLD_PPO_SHA,
                  "device": device, "train_only": True, "test_days_read": False,
                  "sampling_calls": 0, "optimization_calls": 0,
                  "causal_claim": False, "gate_finished_utc": time.time()}
        atomic_json(out / "drift_gate.json", report)
        summary.update(status="gate_passed" if verdict["passed"] else "stopped_pretraining_gate",
                       gate_passed=verdict["passed"], gate_sha256=sha(out / "drift_gate.json"),
                       gate_states=48, elapsed_seconds=time.time() - START)
        atomic_json(out / "summary.json", summary)
        print({"gate": verdict, "device": device}, flush=True)
        return 0
    except BaseException as exc:
        summary.update(status="gate_failed", error=f"{type(exc).__name__}: {exc}",
                       gate_passed=False, elapsed_seconds=time.time() - START)
        atomic_json(out / "summary.json", summary)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", action="store_true", required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    arguments = parser.parse_args()
    raise SystemExit(run_gate(arguments.root))
