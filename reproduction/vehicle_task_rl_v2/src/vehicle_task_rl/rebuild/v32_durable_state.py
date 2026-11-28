"""Crash-safe state and journal primitives for the V3.2 training campaign."""

from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch


def validate_bundle(bundle: dict) -> None:
    """A resume point is valid only after one complete four-arm update."""

    if not isinstance(bundle, dict) or not isinstance(bundle.get("update"), int):
        raise ValueError("invalid checkpoint bundle")
    if set(bundle.get("models", {})) != set("ABCD") or \
            set(bundle.get("optimizers", {})) != set("ABCD"):
        raise ValueError("checkpoint does not contain all four arms")
    rows = bundle.get("rows", [])
    if (len(rows) != 4 or {row.get("arm") for row in rows} != set("ABCD")
            or any(row.get("seed") != bundle.get("seed") or
                   row.get("update") != bundle["update"] for row in rows)):
        raise ValueError("checkpoint rows do not contain all four arms")
    if not isinstance(bundle.get("rng"), dict) or "sampling" not in bundle["rng"]:
        raise ValueError("checkpoint lacks RNG state")


def save_checkpoint(directory: Path, payload: dict) -> None:
    """Atomically publish latest and a byte-independent mirror before journaling."""

    directory.mkdir(parents=True, exist_ok=True)
    latest = directory / "latest.pt"
    previous = directory / "previous.pt"
    temporary = directory / "latest.pt.tmp"
    mirror_temp = directory / "previous.pt.tmp"
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, latest)
    with latest.open("rb") as source, mirror_temp.open("wb") as mirror:
        shutil.copyfileobj(source, mirror, length=1024 * 1024)
        mirror.flush()
        os.fsync(mirror.fileno())
    os.replace(mirror_temp, previous)


def load_checkpoint(directory: Path, *, seed: int, manifest_sha: str,
                    source_sha: str) -> dict | None:
    """Use the last valid complete update, never a partial temporary file."""

    candidates = (directory / "latest.pt", directory / "previous.pt")
    if not any(path.exists() for path in candidates):
        return None
    failures = []
    for path in candidates:
        if not path.exists():
            continue
        try:
            value = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            failures.append(f"{path.name}: {exc!r}")
            continue
        if (not isinstance(value, dict) or value.get("seed") != seed
                or value.get("manifest_sha") != manifest_sha
                or value.get("source_sha") != source_sha):
            raise ValueError("checkpoint identity differs from this campaign")
        if not isinstance(value.get("update"), int) or value["update"] < 0:
            raise ValueError("checkpoint update is invalid")
        validate_bundle(value)
        return value
    raise RuntimeError("no readable checkpoint: " + "; ".join(failures))


def capture_rng(sampling: np.random.Generator,
                actors: dict[str, torch.Generator],
                optimizers: dict[str, np.random.Generator]) -> dict:
    """Capture every stateful random stream used across formal updates."""

    return {
        "sampling": copy.deepcopy(sampling.bit_generator.state),
        "actors": {arm: gen.get_state().clone() for arm, gen in actors.items()},
        "optimizers": {arm: copy.deepcopy(gen.bit_generator.state)
                       for arm, gen in optimizers.items()},
        "python": random.getstate(),
        "numpy_global": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": ([state.clone() for state in torch.cuda.get_rng_state_all()]
                       if torch.cuda.is_initialized() else None),
    }


def restore_rng(state: dict, sampling: np.random.Generator,
                actors: dict[str, torch.Generator],
                optimizers: dict[str, np.random.Generator]) -> None:
    if set(state["actors"]) != set(actors) or set(state["optimizers"]) != set(optimizers):
        raise ValueError("RNG arm identity differs from checkpoint")
    sampling.bit_generator.state = state["sampling"]
    for arm, gen in actors.items():
        gen.set_state(state["actors"][arm])
    for arm, gen in optimizers.items():
        gen.bit_generator.state = state["optimizers"][arm]
    random.setstate(state["python"])
    np.random.set_state(state["numpy_global"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def append_missing_rows(journal: Path, rows: list[dict], *,
                        checkpoint_seed: int, checkpoint_update: int) -> None:
    """Repair a checkpointed update's journal without duplicating its arms."""

    if any(row.get("seed") != checkpoint_seed or
           row.get("update") != checkpoint_update for row in rows):
        raise ValueError("journal rows do not match checkpoint")
    journal.parent.mkdir(parents=True, exist_ok=True)
    raw = journal.read_bytes() if journal.exists() else b""
    if raw and not raw.endswith(b"\n"):
        last_newline = raw.rfind(b"\n")
        tail = raw[last_newline + 1:]
        try:
            json.loads(tail)
        except (json.JSONDecodeError, UnicodeDecodeError):
            (journal.parent / (journal.name + ".partial")).write_bytes(tail)
            raw = raw[:last_newline + 1]
            temporary = journal.with_name(journal.name + ".repair.tmp")
            with temporary.open("wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, journal)
    existing = {}
    for line in raw.splitlines():
        record = json.loads(line)
        key = (record["seed"], record["update"], record["arm"])
        if key in existing and existing[key] != record:
            raise ValueError("conflicting duplicate journal row")
        existing[key] = record
        if record["seed"] == checkpoint_seed and record["update"] > checkpoint_update:
            raise ValueError("journal is ahead of checkpoint")
    with journal.open("a", encoding="utf-8", newline="\n") as stream:
        if raw and not raw.endswith(b"\n"):
            stream.write("\n")
        for row in rows:
            key = (row["seed"], row["update"], row["arm"])
            if key in existing:
                if existing[key] != row:
                    raise ValueError("journal differs from checkpoint")
                continue
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def verify_journal(journal: Path, completed_by_seed: dict[int, int]) -> None:
    """Require exactly one contiguous A/B/C/D record per committed update."""

    raw = journal.read_bytes() if journal.exists() else b""
    if raw and not raw.endswith(b"\n"):
        raise ValueError("journal has a torn final line")
    seen = set()
    for line in raw.splitlines():
        record = json.loads(line)
        key = (record["seed"], record["update"], record["arm"])
        if key in seen:
            raise ValueError("journal has duplicate update rows")
        seen.add(key)
    expected = {(seed, update, arm)
                for seed, completed in completed_by_seed.items()
                for update in range(1, completed + 1) for arm in "ABCD"}
    if seen != expected:
        raise ValueError("journal lacks contiguous four-arm history")


@contextmanager
def exclusive_run_lock(path: Path):
    """Hold an OS file lock; a stale text file cannot block a restart."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("campaign already running") from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("campaign already running") from exc
        try:
            stream.seek(0)
            stream.write(f"pid={os.getpid()}\n".encode("ascii"))
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
