"""One-use 2026-10-26 entropy window; scientific and owner code stay frozen."""

import os
from pathlib import Path
import subprocess
import sys

from experiments import ppo_entropy_launch_repair_20261024 as repair


RUN = "ppo_entropy_ab_window_20261026"
EPOCH = 1792945800
DEADLINE = 1792989000
NO_NEW_COMPUTE = 1792985400
ARMS = {
    "control_entropy_001": ("ppo_entropy_control_window_20261026", .01),
    "zero_entropy_000": ("ppo_entropy_zero_window_20261026", 0.),
}
ORIGINAL_SOURCE_PATHS = repair.source_paths
ORIGINAL_PRIOR_PATHS = repair.base.prior_paths
PREDECESSOR_DIAGNOSTICS = (
    "ppo_fullpool_longrun_20261024",
    "ppo_entropy_ab_20261024",
    "ppo_entropy_ab_launch_repair_20261024",
)


def source_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    own = (
        root / "experiments/ppo_entropy_window_20261026.py",
        root / "tests/day/test_ppo_entropy_window_20261026.py",
        root / "docs/superpowers/specs/2026-10-26-ppo-entropy-window-design.md",
        root / "docs/superpowers/plans/2026-10-26-ppo-entropy-window.md",
    )
    return tuple(sorted(set((*ORIGINAL_SOURCE_PATHS(root), *own))))


def prior_paths(root: Path) -> tuple[Path, ...]:
    """Seal complete prior audit trees, including nested snapshots and logs."""
    root = Path(root).resolve()
    paths = set(ORIGINAL_PRIOR_PATHS(root))
    for name in PREDECESSOR_DIAGNOSTICS:
        folder = root / "diagnostics" / name
        if folder.is_dir():
            paths.update(path for path in folder.rglob("*") if path.is_file()
                         and not repair.base.legacy._is_test_bytes(path))
    return tuple(sorted(paths))


def own_child(root: Path, arm: str, *, nonce: str, timeout: float) -> dict:
    root = Path(root).resolve()
    stage, _ = repair.base.stage_paths(root)
    identity = stage / f"worker_identity_{arm}.json"
    ack = stage / f"worker_ack_{arm}.json"
    if identity.exists() or ack.exists():
        raise FileExistsError("One actual Python worker per arm")
    with (stage / f"{arm}.stdout.log").open("x", encoding="utf-8") as out, (
            stage / f"{arm}.stderr.log").open("x", encoding="utf-8") as err:
        child = subprocess.Popen(
            [sys.executable, "-u", "-m", "experiments.ppo_entropy_window_20261026",
             "worker", "--root", str(root), "--arm", arm, "--nonce", nonce],
            cwd=root, stdout=out, stderr=err)
    return repair.wait_owned_child(child, identity, ack, arm=arm, nonce=nonce,
                                   parent_pid=os.getpid(), timeout=timeout)


def configure():
    """Configure this process only and restore both inherited modules later."""
    names = ("RUN", "EPOCH", "DEADLINE", "NO_NEW_COMPUTE", "ARMS",
             "source_paths", "own_child")
    saved = {name: getattr(repair, name) for name in names}
    saved_base_prior_paths = repair.base.prior_paths
    updates = {"RUN": RUN, "EPOCH": EPOCH, "DEADLINE": DEADLINE,
               "NO_NEW_COMPUTE": NO_NEW_COMPUTE, "ARMS": ARMS,
               "source_paths": source_paths, "own_child": own_child}
    for name, value in updates.items():
        setattr(repair, name, value)
    try:
        restore_base = repair.configure()
    except BaseException:
        for name, value in saved.items():
            setattr(repair, name, value)
        raise
    repair.base.prior_paths = prior_paths

    def restore():
        repair.base.prior_paths = saved_base_prior_paths
        restore_base()
        for name, value in saved.items():
            setattr(repair, name, value)

    return restore


def main(argv=None) -> int:
    restore = configure()
    try:
        return repair.base.main(argv)
    finally:
        restore()


if __name__ == "__main__":
    raise SystemExit(main())
