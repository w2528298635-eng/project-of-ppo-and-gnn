"""Verify this extracted handoff bundle using only the Python standard library."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    root = root.resolve()
    manifest_path = root / "SHA256SUMS.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["files"]
    total = 0
    for rel, spec in entries.items():
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or unsafe path: {rel}")
        if path.stat().st_size != spec["bytes"] or sha256(path) != spec["sha256"]:
            raise ValueError(f"Size/hash mismatch: {rel}")
        total += spec["bytes"]
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path != manifest_path
    }
    if actual != set(entries):
        raise ValueError(f"Unexpected/missing files: {sorted(actual ^ set(entries))[:20]}")
    return {"status": "pass", "files_verified": len(entries), "bytes_verified": total,
            "reserved_instances_deserialized": False, "training_started": False}


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).resolve().parents[1]), indent=2))
