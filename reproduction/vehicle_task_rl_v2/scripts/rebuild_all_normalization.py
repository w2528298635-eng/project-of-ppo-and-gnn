"""Rebuild feature normalization from every retained daily instance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from vehicle_task_rl.data.prepare import _normalization
from vehicle_task_rl.training.trainer import load_all_instances


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, required=True)
    args = parser.parse_args()
    processed_dir = args.processed_dir.resolve()
    instances = load_all_instances(processed_dir)
    statistics = _normalization(instances)
    payload = json.dumps(statistics, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path = processed_dir / "normalization.json"
    path.write_text(payload, encoding="utf-8")
    summary = {
        "path": str(path),
        "instance_count": len(instances),
        "task_count": sum(instance.n_tasks for instance in instances),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
