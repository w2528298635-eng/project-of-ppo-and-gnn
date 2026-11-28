"""One-use protection-repaired wrapper for the unchanged multi-position A/B.

The failed original stage is never imported as a mutable shared singleton:
its lifecycle source is executed in a fresh module namespace, then only the
new run identity, continuous budget and protection snapshot are rebound.
"""

import importlib.util
import json
from pathlib import Path

from experiments.critic_probe.runner import data_tree_identity
from experiments.critic_probe.trajectory import sha
from experiments.critic_warmup_probe import FORMAL_CONFIG
from experiments.tiny_overfit_probe_20261006 import file_hashes


RUN = "ppo_multistate_credit_repair_20261023"
EPOCH = 1792719480
DEADLINE = 1792748280
NO_NEW_COMPUTE = 1792744680

CHANGED_CURRENT = {
    "tests/day/test_sampling.py":
        "527B92ACC1012F6B681E6247A99972174CB726F68B993A8BC356E5562713111C",
    "tests/day/test_generation.py":
        "0FF0B7CC37ABCA04E184AB27072903F57771CFD7E8FC07EBAB1CACCB1B2E2D96",
    "tests/day/pipeline_fixture.py":
        "9D7FB42B9C91F9E8E79402D13D5E48FE002C0BAE522F400EE3CCAF6A31B3A73A",
}
MISSING_EXTERNAL = {
    r"C:\Users\Administrator\Desktop\外高桥\车辆分派记录10月.xls":
        "E8B8BABA543FD8BC117E09BAC699F504084CE1CC68DF518BA58991AD12DBBBE5",
    r"C:\Users\Administrator\Desktop\外高桥\车辆分派记录11月.xls":
        "336A13ACCA271E0F8A27A7D348A80AAA461DFC5DEE96627C3C228331623F2088",
    r"C:\Users\Administrator\Desktop\外高桥\车辆分派记录12月.xls":
        "D85ED3EBC4228C2A577584821C83942D1B4B76922A532DD74EF4332B53276AF8",
    r"C:\Users\Administrator\Desktop\location-1(3).json":
        "A6D65B78BF1FE2EB84DA9095397B469933AA5C1F0AA3179B3E3F6550C5A1A9AD",
}
MANIFEST_SHA256 = {
    "source_after_hashes.json": "99E6596F22411DAC1A8C62A28DF08AEB10CE679404F8AE450F2D57D0EE604139",
    "protected_inputs_hashes.json": "244A60EC49E7508E2AFFF991F711902A9030C34B811CD6C553345DC6C42EE403",
    "parent_artifact_hashes.json": "7DCE62B2996BEA0237BC72A213DD6F4E24195B6E326D9F81513159F30B81B1B5",
}


def verify_legacy_rows(root: Path, rows: list[dict], *, expected_count: int,
                       changed_current: dict[str, str],
                       absent_external: dict[str, str]) -> dict:
    """Name every historical exception; all other manifest hashes must match."""
    root = Path(root).resolve()
    if len(rows) != expected_count:
        raise ValueError("Legacy manifest count changed")
    changed, missing, seen = {}, [], set()
    expected_missing = {str(Path(path).resolve()).casefold(): digest.upper()
                        for path, digest in absent_external.items()}
    if len(expected_missing) != len(absent_external):
        raise ValueError("Duplicate missing external exception identity")
    for row in rows:
        raw = Path(row["path"])
        path = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
        identity = str(path).casefold()
        if identity in seen:
            raise ValueError(f"Duplicate legacy manifest identity: {path}")
        seen.add(identity)
        if not raw.is_absolute() and not path.is_relative_to(root):
            raise ValueError("Relative legacy manifest path escaped workspace")
        key = path.relative_to(root).as_posix() if path.is_relative_to(root) else None
        if not path.exists():
            if (not raw.is_absolute() or path.is_relative_to(root)
                    or expected_missing.get(identity) != row["sha256"].upper()):
                raise ValueError(f"Unexpected missing protected file: {path}")
            missing.append(str(path))
            continue
        actual = sha(path).upper()
        if key in changed_current:
            if actual != changed_current[key]:
                raise ValueError(f"Named current source changed: {path}")
            changed[key] = actual
        elif actual != row["sha256"].upper():
            raise ValueError(f"Unexpected legacy protected mismatch: {path}")
    if set(changed) != set(changed_current) or {path.casefold() for path in missing} != set(expected_missing):
        raise ValueError("Historical exception inventory changed")
    if len(missing) != len(absent_external):
        raise ValueError("Duplicate or ambiguous missing external identity")
    return {"count": len(rows), "changed": changed, "missing": sorted(missing),
            "historical_verified": len(rows) - len(changed) - len(missing)}


def capture_protected(root: Path) -> dict:
    root = Path(root).resolve()
    base = root / "snapshots/ppo_stage_20261006"
    specs = (
        ("source_after_hashes.json", 154, CHANGED_CURRENT, {}),
        ("protected_inputs_hashes.json", 1321, {}, MISSING_EXTERNAL),
        ("parent_artifact_hashes.json", 21, {}, {}),
    )
    verified = {}
    for name, count, changed, missing in specs:
        manifest = base / name
        manifest_sha = sha(manifest).upper()
        if manifest_sha != MANIFEST_SHA256[name]:
            raise ValueError(f"Historical manifest changed: {manifest}")
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        verified[name] = {"manifest_sha256": manifest_sha,
                          **verify_legacy_rows(root, rows, expected_count=count,
                                               changed_current=changed,
                                               absent_external=missing)}
    rows, aggregate = data_tree_identity(root / "data/synthetic/real_templates_day_v2")
    if len(rows) != 2223 or aggregate != FORMAL_CONFIG["data_hash"]:
        raise ValueError("Frozen complete synthetic data tree changed")
    verified["data_tree"] = {"count": len(rows), "aggregate_sha256": aggregate}
    return verified


_source = Path(__file__).with_name("ppo_multistate_credit_ab_20261023.py")
_spec = importlib.util.spec_from_file_location(
    "experiments._ppo_multistate_credit_repair_engine_20261023", _source)
if _spec is None or _spec.loader is None:
    raise ImportError("Original frozen lifecycle source is unavailable")
runtime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runtime)
runtime.RUN = RUN
runtime.EPOCH = EPOCH
runtime.DEADLINE = DEADLINE
runtime.NO_NEW_COMPUTE = NO_NEW_COMPUTE
_old_source_paths = runtime.source_paths


def source_paths(root: Path) -> tuple[Path, ...]:
    root = Path(root).resolve()
    additions = (root / "experiments/ppo_multistate_credit_repair_20261023.py",
                 root / "tests/day/test_ppo_multistate_credit_repair_20261023.py",
                 root / "docs/superpowers/specs/2026-10-23-ppo-multistate-credit-protection-repair.md")
    return tuple(sorted(set((*_old_source_paths(root), *additions))))


def capture_baseline(root: Path) -> dict:
    root = Path(root).resolve()
    return {"source": runtime._hashes(source_paths(root)),
            "protected": capture_protected(root),
            "prior": file_hashes(runtime.prior_paths(root))}


runtime.source_paths = source_paths
runtime.capture_baseline = capture_baseline


def run_owned(root: Path) -> int:
    return runtime.run_owned(root)


def finalize(root: Path, **kwargs) -> dict:
    return runtime.finalize(root, **kwargs)


def main(argv=None) -> int:
    return runtime.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
