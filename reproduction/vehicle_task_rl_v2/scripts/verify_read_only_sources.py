"""Create or verify the SHA-256 manifest for every read-only experiment input."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.data.raw import source_hashes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()

    cfg = ExperimentConfig.load(args.config)
    current = source_hashes(cfg)
    if args.write is not None:
        target = args.write.resolve()
        if not target.is_relative_to(cfg.project_root):
            raise ValueError("manifest output must remain inside project_root")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_hash": cfg.normalized_hash,
            "source_hashes": current,
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {len(current)} source hashes to {target}")
        return 0

    payload = json.loads(args.verify.read_text(encoding="utf-8"))
    expected = payload.get("source_hashes", {})
    if expected != current:
        missing = sorted(set(expected) - set(current))
        added = sorted(set(current) - set(expected))
        changed = sorted(
            name for name in set(expected) & set(current) if expected[name] != current[name]
        )
        print(f"FAILED missing={missing} added={added} changed={changed}")
        return 1
    print(f"verified {len(current)} unchanged read-only sources")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
