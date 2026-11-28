"""Immutable, hash-bound training generations for the new entropy A/B."""

import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import uuid
from collections import Counter

import numpy as np
import torch


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new(path: Path, payload: bytes) -> None:
    with Path(path).open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _json_bytes(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def _read_json(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(value) is not dict:
        raise ValueError("Journal JSON object required")
    return value


def _finite66(model_state: dict) -> bool:
    return (isinstance(model_state, dict) and len(model_state) == 66
            and all(type(name) is str and isinstance(value, torch.Tensor)
                    and bool(torch.isfinite(value).all())
                    for name, value in model_state.items()))


def _finite_optimizer(value: dict) -> bool:
    """Reject invalid Adam moments before they become a durable restart point."""
    if type(value) is not dict or set(value) != {"state", "param_groups"}:
        return False
    if type(value["state"]) is not dict or type(value["param_groups"]) is not list:
        return False

    def finite(item):
        if isinstance(item, torch.Tensor):
            return bool(torch.isfinite(item).all())
        if isinstance(item, np.ndarray):
            return bool(np.isfinite(item).all())
        if type(item) is float:
            return math.isfinite(item)
        if type(item) in (int, str, bool) or item is None:
            return True
        if type(item) is dict:
            return all(finite(key) and finite(part)
                       for key, part in item.items())
        if type(item) in (list, tuple):
            return all(finite(part) for part in item)
        return False

    return finite(value)


def _record(folder: Path, pointer: dict) -> dict:
    generation = pointer.get("generation")
    digest = pointer.get("generation_sha256")
    if (type(generation) is not str or not generation.startswith("generation-")
            or "/" in generation or "\\" in generation
            or type(digest) is not str or len(digest) != 64):
        raise ValueError("Invalid journal pointer")
    directory = folder / generation
    manifest_path = directory / "manifest.json"
    if _sha(manifest_path) != digest:
        raise ValueError("Committed generation checksum differs")
    manifest = _read_json(manifest_path)
    if (manifest.get("generation") != generation
            or manifest.get("update") != pointer.get("update")
            or type(manifest.get("previous_sha256")) is not str
            or len(manifest["previous_sha256"]) != 64
            or type(manifest.get("receipt_sha256")) is not str
            or type(manifest.get("state_sha256")) is not str
            or _sha(directory / "receipt.json") != manifest["receipt_sha256"]
            or _sha(directory / "state.pt") != manifest["state_sha256"]):
        raise ValueError("Committed receipt or model checksum differs")
    receipt = _read_json(directory / "receipt.json")
    state = torch.load(directory / "state.pt", map_location="cpu",
                       weights_only=False)
    if (type(state) is not dict or not _finite66(state.get("model_state"))
            or not _finite_optimizer(state.get("optimizer_state"))
            or type(state.get("exposure")) is not list
            or len(state["exposure"]) != 300
            or any(type(count) is not int or count < 0 or count > 6
                   for count in state["exposure"])
            or state.get("update") != manifest["update"]
            or state.get("run") != receipt.get("run")
            or receipt.get("previous_sha256") != manifest["previous_sha256"]):
        raise ValueError("Committed training state differs")
    numpy_rng = state.get("numpy_rng_state")
    python_rng = state.get("python_rng_state")
    cuda_rng = state.get("cuda_rng_state")
    torch_rng = state.get("torch_rng_state")
    if (not isinstance(torch_rng, torch.Tensor)
            or torch_rng.dtype != torch.uint8 or torch_rng.numel() == 0
            or type(cuda_rng) is not list
            or (torch.cuda.is_available()
                and len(cuda_rng) != torch.cuda.device_count())
            or any(not isinstance(value, torch.Tensor)
                   or value.dtype != torch.uint8 or value.numel() == 0
                   for value in cuda_rng)
            or type(numpy_rng) is not tuple or len(numpy_rng) != 5
            or type(numpy_rng[0]) is not str
            or not isinstance(numpy_rng[1], np.ndarray)
            or type(python_rng) is not tuple or len(python_rng) != 3
            or type(python_rng[0]) is not int
            or type(python_rng[1]) is not tuple):
        raise ValueError("Committed random generator state differs")
    return {"update": manifest["update"], "generation_sha256": digest,
            "receipt_sha256": manifest["receipt_sha256"],
            "receipt": receipt, "state": state, "exposure": state["exposure"],
            "manifest": manifest}


def _predecessor_path(folder: Path, *, update: int, digest: str) -> Path:
    matches = [path for path in folder.glob(
        f"generation-{update:04d}-*/manifest.json")
        if _sha(path) == digest]
    if len(matches) != 1:
        raise ValueError("Committed journal chain predecessor differs")
    return matches[0]


def _verify_manifest_chain(folder: Path, manifest: dict) -> None:
    """Refuse new writes onto a missing or redirected predecessor chain."""
    current = manifest
    while current["update"] > 0:
        path = _predecessor_path(
            folder, update=current["update"] - 1,
            digest=current["previous_sha256"])
        ancestor = _read_json(path)
        if (ancestor.get("update") != current["update"] - 1
                or ancestor.get("generation") != path.parent.name
                or type(ancestor.get("previous_sha256")) is not str):
            raise ValueError("Committed journal chain metadata differs")
        current = ancestor
    if current.get("previous_sha256") != "0" * 64:
        raise ValueError("Committed journal chain root differs")


def commit_update(folder: Path, *, update: int, previous_sha256: str,
                  receipt: dict, model_state: dict, optimizer_state: dict,
                  exposure: list[int]) -> dict:
    """Publish a fresh generation only after state and receipt reach disk."""
    folder = Path(folder)
    if (type(update) is not int or not 0 <= update <= 100
            or type(previous_sha256) is not str or len(previous_sha256) != 64
            or type(receipt) is not dict or type(receipt.get("run")) is not str
            or receipt.get("update") != update
            or receipt.get("previous_sha256") != previous_sha256
            or not _finite66(model_state)
            or not _finite_optimizer(optimizer_state)
            or type(exposure) is not list or len(exposure) != 300
            or any(type(count) is not int or count < 0 or count > 6
                   for count in exposure)
            or receipt.get("counts") != exposure):
        raise ValueError("Complete finite update state and receipt required")
    if update == 0:
        if previous_sha256 != "0" * 64 or (folder / "latest.json").exists():
            raise ValueError("Initial journal generation must be unique")
        if receipt.get("indices") != [] or exposure != [0] * 300:
            raise ValueError("Initial journal exposure must be zero")
    else:
        previous = _read_json(folder / "latest.json")
        if (previous.get("update") != update - 1
                or previous.get("generation_sha256") != previous_sha256):
            raise ValueError("Update must extend the committed predecessor")
        predecessor = _record(folder, previous)
        if predecessor["receipt"]["run"] != receipt["run"]:
            raise ValueError("Cannot change run within journal chain")
        _verify_manifest_chain(folder, predecessor["manifest"])
        indices = receipt.get("indices")
        if (type(indices) is not list or len(indices) != 16
                or any(type(index) is not int or not 0 <= index < 300
                       for index in indices)):
            raise ValueError("Exactly sixteen scheduled training indices required")
        delta = Counter(indices)
        if exposure != [predecessor["exposure"][index] + delta[index]
                        for index in range(300)]:
            raise ValueError("Update exposure differs from complete indices")
    folder.mkdir(parents=True, exist_ok=True)
    name = f"generation-{update:04d}-{uuid.uuid4().hex}"
    directory = folder / name
    directory.mkdir()
    state = {"run": receipt["run"], "update": update,
             "model_state": {key: value.detach().cpu().clone()
                             for key, value in model_state.items()},
             "optimizer_state": optimizer_state, "exposure": list(exposure),
             "torch_rng_state": torch.random.get_rng_state(),
             "cuda_rng_state": torch.cuda.get_rng_state_all()
             if torch.cuda.is_available() else [],
             "numpy_rng_state": np.random.get_state(),
             "python_rng_state": random.getstate()}
    buffer = io.BytesIO()
    torch.save(state, buffer)
    _write_new(directory / "state.pt", buffer.getvalue())
    _write_new(directory / "receipt.json", _json_bytes(receipt))
    manifest = {"generation": name, "update": update,
                "previous_sha256": previous_sha256,
                "receipt_sha256": _sha(directory / "receipt.json"),
                "state_sha256": _sha(directory / "state.pt")}
    _write_new(directory / "manifest.json", _json_bytes(manifest))
    pointer = {"generation": name, "update": update,
               "generation_sha256": _sha(directory / "manifest.json")}
    result = _record(folder, pointer)
    pending = folder / f"latest-{uuid.uuid4().hex}.tmp"
    _write_new(pending, _json_bytes(pointer))
    os.replace(pending, folder / "latest.json")
    return result


def load_committed(folder: Path, *, expected_run: str,
                   expected_schedule: tuple[int, ...]) -> dict:
    """Read the last published generation without changing global RNG."""
    folder = Path(folder)
    pointer = _read_json(folder / "latest.json")
    result = _record(folder, pointer)
    if (type(expected_schedule) is not tuple
            or len(expected_schedule) < result["update"] * 16
            or any(type(index) is not int or not 0 <= index < 300
                   for index in expected_schedule)):
        raise ValueError("Frozen schedule is incomplete")
    current = result
    while True:
        update = current["update"]
        counts = Counter(expected_schedule[:update * 16])
        expected_exposure = [counts[index] for index in range(300)]
        if (current["receipt"].get("run") != expected_run
                or current["receipt"].get("update") != update
                or current["receipt"].get("counts") != current["exposure"]
                or current["exposure"] != expected_exposure
                or current["receipt"].get("indices") != list(expected_schedule[
                    max(0, (update - 1) * 16):update * 16])):
            raise ValueError("Committed run, schedule or exposure differs")
        previous = current["manifest"]["previous_sha256"]
        if update == 0:
            if previous != "0" * 64:
                raise ValueError("Initial journal chain differs")
            break
        ancestor = _predecessor_path(folder, update=update - 1,
                                     digest=previous).parent
        current = _record(folder, {"generation": ancestor.name,
                                   "generation_sha256": previous,
                                   "update": update - 1})
    return result


def verify_chain(folder: Path, *, expected_run: str,
                 expected_schedule: tuple[int, ...], through: int) -> dict:
    result = load_committed(folder, expected_run=expected_run,
                            expected_schedule=expected_schedule)
    if result["update"] != through:
        raise ValueError("Committed update count differs")
    return result


def load_at_update(folder: Path, *, expected_run: str,
                   expected_schedule: tuple[int, ...], update: int,
                   expected_sha256: str | None = None) -> dict:
    """Load a historical model only when it is reachable from latest."""
    folder = Path(folder)
    latest = load_committed(folder, expected_run=expected_run,
                            expected_schedule=expected_schedule)
    if (type(update) is not int or not 0 <= update <= latest["update"]
            or (expected_sha256 is not None
                and (type(expected_sha256) is not str
                     or len(expected_sha256) != 64))):
        raise ValueError("Requested committed generation differs")
    current = latest
    while current["update"] > update:
        previous_sha256 = current["manifest"]["previous_sha256"]
        previous_path = _predecessor_path(
            folder, update=current["update"] - 1,
            digest=previous_sha256)
        current = _record(folder, {
            "generation": previous_path.parent.name,
            "generation_sha256": previous_sha256,
            "update": current["update"] - 1})
    if (expected_sha256 is not None
            and current["generation_sha256"] != expected_sha256):
        raise ValueError("Requested generation is not the sealed selection model")
    return current
