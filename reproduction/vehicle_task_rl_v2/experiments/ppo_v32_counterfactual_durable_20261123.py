"""Durable continuation of the sealed V3.2 four-arm TRAIN campaign.

The prior run is forensic evidence, not a resume source. This entry point
starts a new independent run and commits all four arms and RNGs together.
TEST and confirmation are never loaded.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from experiments import ppo_v32_counterfactual_20261122 as frozen
from vehicle_task_rl.rebuild.v32_counterfactual_ppo import (
    collect_counterfactual_rollout, counterfactual_ppo_update,
    vcritic_ppo_update,
)
from vehicle_task_rl.rebuild.v32_counterfactual_run import (
    build_arm_models, evaluate_actor_only,
)
from vehicle_task_rl.rebuild.v32_durable_state import (
    append_missing_rows, capture_rng, exclusive_run_lock, load_checkpoint,
    restore_rng, save_checkpoint, validate_bundle, verify_journal,
)
from vehicle_task_rl.rebuild.v32_reader import load_v32_cohort
from vehicle_task_rl.domain import DatasetSplit


ARMS = "ABCD"
SEEDS = tuple(frozen.CONFIG["formal_seeds"])
UPDATES = frozen.CONFIG["formal_updates_per_seed_arm"]
SOURCE_FILES = tuple(sorted({
    *(path.relative_to(ROOT).as_posix()
      for path in (ROOT / "src" / "vehicle_task_rl").rglob("*.py")),
    *frozen.SOURCE_FILES,
    "experiments/ppo_v32_counterfactual_durable_20261123.py",
    "experiments/launch_v32_durable_20261123.ps1",
    "experiments/watch_v32_durable_20261123.ps1",
}))


def _identity() -> dict:
    manifest = frozen.DATA_ROOT / "manifest.json"
    manifest_sha = frozen._sha256(manifest)
    if manifest_sha != frozen.EXPECTED_MANIFEST_SHA256:
        raise ValueError("sealed V3.2 dataset manifest has changed")
    source_sha = {name: frozen._sha256(ROOT / name) for name in SOURCE_FILES}
    digest = hashlib.sha256(json.dumps(source_sha, sort_keys=True).encode()).hexdigest()
    return {"manifest_sha": manifest_sha, "source_files_sha256": source_sha,
            "source_sha": digest,
            "normalization_sha": frozen._sha256(frozen.DATA_ROOT / "normalization.json"),
            "python_version": sys.version,
            "numpy_version": np.__version__, "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def _screen_gate(screen_path: Path, identity: dict) -> dict:
    path = screen_path.resolve()
    if not path.is_file() or path.parent.name != "ppo_v32_counterfactual_20261122_001":
        raise ValueError("screen gate must be the completed original TRAIN artifact")
    screen = json.loads(path.read_text(encoding="utf-8"))
    protocol = json.loads((path.parent / "protocol.json").read_text(encoding="utf-8"))
    old_sources = {name: identity["source_files_sha256"][name]
                   for name in frozen.SOURCE_FILES}
    if (screen.get("status") != "pass" or
            screen.get("screen_updates") != frozen.CONFIG["screen_updates"] or
            screen.get("test_read") is not False or
            screen.get("confirmation_read") is not False or
            protocol.get("dataset_manifest_sha256") != identity["manifest_sha"] or
            protocol.get("normalization_sha256") != identity["normalization_sha"] or
            protocol.get("source_sha256") != old_sources or
            protocol.get("config") != frozen.CONFIG):
        raise ValueError("original TRAIN-only screen gate or protocol differs")
    return {"path": str(path), "sha256": frozen._sha256(path),
            "status": "pass", "diagnostic_pairs": screen.get("diagnostic_pairs"),
            "pairwise_accuracy": screen.get("pairwise_accuracy")}


def _check_deadline(deadline: float) -> bool:
    return time.time() >= deadline


def _state_digest(state: dict) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all():
            raise ValueError("checkpoint contains nonfinite or non-tensor model state")
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _make_state(seed: int, graph, device: torch.device):
    models = build_arm_models(graph, seed=seed, device=device)
    optimizers = {arm: torch.optim.Adam(model.parameters(), lr=3e-5)
                  for arm, model in models.items()}
    sampling = np.random.default_rng(seed + 101)
    actors = {arm: torch.Generator(device=device).manual_seed(seed + 2001)
              for arm in ARMS}
    update_rng = {arm: np.random.default_rng(seed + 3001) for arm in ARMS}
    return models, optimizers, sampling, actors, update_rng


def _commit(run_root: Path, *, seed: int, update: int, models: dict,
            optimizers: dict, sampling, actors: dict, update_rng: dict,
            rows: list[dict], identity: dict) -> None:
    journal = run_root / "formal_updates.jsonl"
    previous = journal.read_bytes() if journal.exists() else b""
    if previous and not previous.endswith(b"\n"):
        raise ValueError("journal must be repaired before a new checkpoint")
    new_lines = b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False)
                           + "\n").encode("utf-8") for row in rows)
    predicted_journal_sha = hashlib.sha256(previous + new_lines).hexdigest()
    bundle = {
        "seed": seed, "update": update,
        "manifest_sha": identity["manifest_sha"],
        "source_sha": identity["source_sha"],
        "models": {arm: models[arm].state_dict() for arm in ARMS},
        "optimizers": {arm: optimizers[arm].state_dict() for arm in ARMS},
        "rng": capture_rng(sampling, actors, update_rng),
        "rows": rows, "journal_sha256": predicted_journal_sha,
    }
    validate_bundle(bundle)
    save_checkpoint(run_root / "checkpoints" / f"seed-{seed}", bundle)
    append_missing_rows(journal, rows,
                        checkpoint_seed=seed, checkpoint_update=update)
    if frozen._sha256(journal) != predicted_journal_sha:
        raise ValueError("committed journal differs from checkpoint digest")
    frozen._atomic_json(run_root / "progress.json", {
        "seed": seed, "update": update, "status": "training",
        "test_read": False, "confirmation_read": False,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    })


def _run_update(*, seed: int, update: int, models: dict, optimizers: dict,
                sampling, actors: dict, update_rng: dict, train_days,
                schema, device: torch.device, train_deadline: float) -> list[dict]:
    sampled = [train_days[int(index)] for index in
               sampling.integers(0, len(train_days), size=4)]
    day_ids = [day.instance_id for day in sampled]
    collected = {}
    should_stop = lambda: _check_deadline(train_deadline)
    for arm in "ABC":
        collected[arm] = collect_counterfactual_rollout(
            models[arm], sampled, schema, arm=arm,
            day_rng=np.random.default_rng(seed * 10_000 + update),
            actor_rng=actors[arm], branch_seed=seed * 1_000_000 + update,
            branch_repeats=2, device=device, should_stop=should_stop)
    c_gate_ids = {row["instance_id"] for row in collected["C"][1]
                  if row["gate_found"]}
    collected["D"] = collect_counterfactual_rollout(
        models["D"], sampled, schema, arm="D",
        day_rng=np.random.default_rng(seed * 10_000 + update),
        actor_rng=actors["D"], branch_seed=seed * 1_000_000 + update,
        branch_repeats=2, matched_gate_ids=c_gate_ids, device=device,
        should_stop=should_stop)
    rows = []
    for arm in ARMS:
        entries, day_rows = collected[arm]
        if arm == "A":
            stats = vcritic_ppo_update(
                models[arm], optimizers[arm], entries, epochs=4,
                effective_batch=32, microbatch=2, target_kl=0.02,
                rng=update_rng[arm], should_stop=should_stop)
        else:
            stats = counterfactual_ppo_update(
                models[arm], optimizers[arm], entries, arm=arm,
                update_index=update, epochs=4, effective_batch=32,
                microbatch=2, target_kl=0.02, entropy_coefficient=0.01,
                value_coefficient=0.5, q_coefficient=1.0,
                gradient_norm_clip=0.5, rng=update_rng[arm],
                should_stop=should_stop)
        rows.append({
            "seed": seed, "arm": arm, "update": update,
            "sampled_ids": day_ids,
            "gate_days": sum(bool(x["gate_found"]) for x in day_rows),
            "branch_days": sum(x["branch_receipt"] is not None for x in day_rows),
            "mean_tardiness_min": float(np.mean(
                [x["total_tardiness_min"] for x in day_rows])),
            **stats, "committed_at_epoch": time.time(),
        })
    return rows


def run_campaign(run_root: Path, screen_path: Path, *,
                 wall_hours: float = 96.0, device_name: str = "cuda") -> dict:
    run_root = Path(run_root).resolve()
    if run_root.drive.upper() != "D:":
        raise ValueError("run products must be on D:")
    if not math.isfinite(wall_hours) or not 48.0 <= wall_hours <= 168.0:
        raise ValueError("wall-hours must be between 48 and 168")
    if device_name != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("this formal campaign requires CUDA")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("deterministic cuBLAS workspace setting is required")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    identity = _identity()
    screen = _screen_gate(screen_path, identity)
    run_root.mkdir(parents=True, exist_ok=True)
    with exclusive_run_lock(run_root / "campaign.lock"):
        protocol_path = run_root / "protocol.json"
        if protocol_path.exists():
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            if (protocol.get("identity") != identity or
                    protocol.get("screen") != screen or
                    protocol.get("config") != frozen.CONFIG or
                    protocol.get("wall_hours") != wall_hours):
                raise ValueError("resume protocol differs from frozen run identity")
        else:
            if any(path.name != "campaign.lock" for path in run_root.iterdir()):
                raise ValueError("nonempty directory lacks protocol; refusing resume")
            protocol = {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "started_epoch": time.time(), "wall_hours": wall_hours,
                "identity": identity, "screen": screen,
                "config": frozen.CONFIG, "device": device_name,
                "test_read": False, "confirmation_read": False,
                "resume_rule": "one atomic four-arm bundle per seed/update; RNG restored",
                "interpretation": "candidate only; no superiority claim",
            }
            frozen._atomic_json(protocol_path, protocol)
        deadline = protocol["started_epoch"] + wall_hours * 3600
        train_deadline = deadline - 8 * 3600
        state_path = run_root / "campaign_state.json"
        prior = (json.loads(state_path.read_text(encoding="utf-8"))
                 if state_path.exists() else {})
        if prior.get("status") == "complete":
            return json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
        if prior.get("status") == "incomplete":
            raise RuntimeError("campaign reached its fixed wall deadline")
        if prior.get("status") == "failed" and int(prior.get("attempts", 0)) >= 6:
            raise RuntimeError("six failed attempts; manual diagnosis required")
        attempts = int(prior.get("attempts", 0)) + 1
        frozen._atomic_json(state_path, {
            "status": "running", "attempts": attempts, "pid": os.getpid(),
            "started_epoch": protocol["started_epoch"],
            "attempt_started_epoch": time.time(),
            "test_read": False, "confirmation_read": False,
        })
        try:
            random.seed(20261122)
            np.random.seed(20261122)
            torch.manual_seed(20261122)
            torch.cuda.manual_seed_all(20261122)
            torch.set_num_threads(1)
            train_days = load_v32_cohort(frozen.DATA_ROOT, "train")
            if len(train_days) != 3000 or any(day.split.value != "train"
                                               for day in train_days):
                raise ValueError("TRAIN identity/count differs")
            train_days = sorted(train_days, key=lambda day: day.instance_id)
            norm = json.loads((frozen.DATA_ROOT / "normalization.json").read_text(
                encoding="utf-8"))
            if norm.get("fit_split") != "train":
                raise ValueError("normalization was not fitted on TRAIN")
            schema, graph = frozen._schema_and_probe(train_days, norm)
            device = torch.device(device_name)
            journal = run_root / "formal_updates.jsonl"
            checkpoints = {
                seed: load_checkpoint(run_root / "checkpoints" / f"seed-{seed}",
                                      seed=seed,
                                      manifest_sha=identity["manifest_sha"],
                                      source_sha=identity["source_sha"])
                for seed in SEEDS
            }
            highest = next((checkpoints[seed] for seed in reversed(SEEDS)
                            if checkpoints[seed] is not None), None)
            if highest is not None:
                append_missing_rows(journal, highest["rows"],
                                    checkpoint_seed=highest["seed"],
                                    checkpoint_update=highest["update"])
                if frozen._sha256(journal) != highest.get("journal_sha256"):
                    raise ValueError("historical journal digest differs from checkpoint")
            verify_journal(journal, {seed: cp["update"] for seed, cp in
                                     checkpoints.items() if cp is not None})
            for seed in SEEDS:
                models, optimizers, sampling, actors, update_rng = _make_state(
                    seed, graph, device)
                cp = checkpoints[seed]
                completed = 0
                if cp is not None:
                    completed = cp["update"]
                    if completed > UPDATES:
                        raise ValueError("checkpoint exceeds frozen update count")
                    for arm in ARMS:
                        models[arm].load_state_dict(cp["models"][arm], strict=True)
                        optimizers[arm].load_state_dict(cp["optimizers"][arm])
                    restore_rng(cp["rng"], sampling, actors, update_rng)
                    append_missing_rows(journal, cp["rows"],
                                        checkpoint_seed=seed,
                                        checkpoint_update=completed)
                for update in range(completed + 1, UPDATES + 1):
                    if _check_deadline(train_deadline):
                        raise TimeoutError("training deadline reached before fixed updates")
                    rows = _run_update(
                        seed=seed, update=update, models=models,
                        optimizers=optimizers, sampling=sampling, actors=actors,
                        update_rng=update_rng, train_days=train_days,
                        schema=schema, device=device,
                        train_deadline=train_deadline)
                    _commit(run_root, seed=seed, update=update, models=models,
                            optimizers=optimizers, sampling=sampling,
                            actors=actors, update_rng=update_rng,
                            rows=rows, identity=identity)
                    print(f"committed seed={seed} update={update}/{UPDATES} "
                          f"elapsed_h={(time.time()-protocol['started_epoch'])/3600:.2f}",
                          flush=True)
            verify_journal(journal, {seed: UPDATES for seed in SEEDS})
            if _check_deadline(deadline - 3600):
                raise TimeoutError("no safety reserve for DEVELOPMENT evaluation")
            dev_days = load_v32_cohort(frozen.DATA_ROOT, "development")
            if len(dev_days) != 150 or any(day.split != DatasetSplit.VALIDATION
                                           for day in dev_days):
                raise ValueError("DEVELOPMENT identity/count differs")
            dev_days = sorted(dev_days, key=lambda day: day.instance_id)
            result_dir = run_root / "development"
            result_dir.mkdir(exist_ok=True)
            final_rows = {}
            for seed in SEEDS:
                cp = load_checkpoint(run_root / "checkpoints" / f"seed-{seed}",
                                     seed=seed, manifest_sha=identity["manifest_sha"],
                                     source_sha=identity["source_sha"])
                if cp is None or cp["update"] != UPDATES:
                    raise ValueError("DEVELOPMENT preceded fixed training completion")
                models = build_arm_models(graph, seed=seed, device=device)
                for arm in ARMS:
                    path = result_dir / f"seed-{seed}-arm-{arm}.json"
                    model_sha = _state_digest(cp["models"][arm])
                    if path.exists():
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        if (payload.get("seed") != seed or payload.get("arm") != arm or
                                payload.get("manifest_sha") != identity["manifest_sha"] or
                                payload.get("source_sha") != identity["source_sha"] or
                                payload.get("model_sha") != model_sha or
                                payload.get("test_read") is not False or
                                payload.get("confirmation_read") is not False or
                                [row.get("instance_id") for row in payload.get("rows", [])] !=
                                [day.instance_id for day in dev_days] or
                                any(not math.isfinite(row.get("total_tardiness_min", float("nan")))
                                    or not math.isfinite(row.get("max_completion_min", float("nan")))
                                    or row.get("completed") is not True
                                    or row.get("within_720") is not
                                       (row.get("max_completion_min", float("inf")) <= 720.0)
                                    or len(row.get("action_pairs", [])) != dev_days[i].n_tasks
                                    for i, row in enumerate(payload["rows"]))):
                            raise ValueError("existing DEVELOPMENT result identity differs")
                    else:
                        models[arm].load_state_dict(cp["models"][arm], strict=True)
                        rows = evaluate_actor_only(
                            models[arm], dev_days, schema, device=device,
                            should_stop=lambda: _check_deadline(deadline - 1800))
                        if ([r["instance_id"] for r in rows] !=
                                [day.instance_id for day in dev_days] or
                                not all(math.isfinite(r["total_tardiness_min"]) and
                                        math.isfinite(r["max_completion_min"])
                                        for r in rows)):
                            raise ValueError("nonfinite/incomplete DEVELOPMENT rows")
                        payload = {"seed": seed, "arm": arm,
                                   "manifest_sha": identity["manifest_sha"],
                                   "source_sha": identity["source_sha"],
                                   "model_sha": model_sha,
                                   "rows": rows, "test_read": False,
                                   "confirmation_read": False}
                        frozen._atomic_json(path, payload)
                        print(f"development seed={seed} arm={arm} complete", flush=True)
                    final_rows[f"{seed}-{arm}"] = payload["rows"]
            if _check_deadline(deadline - 600):
                raise TimeoutError("no safety reserve for final publication")
            summary = {"status": "complete", "fixed_updates_per_seed_arm": UPDATES,
                       "seeds": list(SEEDS), "arms": ARMS,
                       "development_days_per_seed_arm": 150,
                       "mean_tardiness_min": {
                           key: float(np.mean([r["total_tardiness_min"] for r in rows]))
                           for key, rows in final_rows.items()},
                       "within_720_count": {
                           key: sum(bool(r["within_720"]) for r in rows)
                           for key, rows in final_rows.items()},
                       "test_read": False, "confirmation_read": False,
                       "completed_epoch": time.time()}
            frozen._atomic_json(run_root / "summary.json", summary)
            frozen._atomic_json(state_path, {"status": "complete", "attempts": attempts,
                                             "pid": os.getpid(),
                                             "started_epoch": protocol["started_epoch"],
                                             "completed_epoch": time.time(),
                                             "test_read": False,
                                             "confirmation_read": False})
            return summary
        except BaseException as exc:
            frozen._atomic_json(state_path, {
                "status": "incomplete" if isinstance(exc, TimeoutError) else "failed",
                "attempts": attempts, "pid": os.getpid(),
                "started_epoch": protocol["started_epoch"],
                "failed_epoch": time.time(), "error": repr(exc),
                "traceback": traceback.format_exc(),
                "test_read": False, "confirmation_read": False,
            })
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--screen-path", required=True)
    parser.add_argument("--wall-hours", type=float, default=96.0)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    result = run_campaign(Path(args.run_root), Path(args.screen_path),
                          wall_hours=args.wall_hours, device_name=args.device)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
