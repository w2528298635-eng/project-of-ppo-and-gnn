"""Generate the V3.2 capacity/deadline data version once; never read old TEST."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vehicle_task_rl.rebuild.v32_main import build_v32


def main() -> None:
    manifest = build_v32(ROOT)
    print("V3.2 complete:", manifest["counts"], flush=True)


if __name__ == "__main__":
    main()
