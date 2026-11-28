"""Read one frozen BC4 from already sealed TRAIN artifacts without raw-source reapproval.

This is deliberately narrower than production ``load_frozen_parent``: it cannot
reconstruct the original day-generation audit when the Desktop raw files are
absent. It only binds the checkpoint to its existing stored seals and verifies
the TRAIN instance bytes actually consumed by the mechanism screen.
"""

import json
from pathlib import Path

import torch

from experiments.critic_probe.trajectory import REWARD_SCALE, sha
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.synthetic.templates import stable_hash
from vehicle_task_rl.training.trainer import load_feature_schema, _tree_hashes


AUDIT_SHA256 = "df6a053fd054da4c0e88ad2b6654365eba98574346e2c335ec54cfdb8ea9484e"


def verify_stored_approval(processed_dir: Path, day_config: Path,
                           expected: dict) -> dict:
    """Bind stored approval values, not unavailable original raw-source bytes."""
    processed_dir, day_config = Path(processed_dir), Path(day_config)
    audit_path = processed_dir / "audit_after.json"
    manifest_path = processed_dir / "manifest.json"
    if sha(audit_path) != AUDIT_SHA256:
        raise ValueError("Stored day approval audit hash differs")
    if sha(manifest_path) != expected.get("manifest_hash"):
        raise ValueError("Stored manifest approval hash differs")
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if report.get("passed") is not True:
        raise ValueError("Stored day approval was not passed")
    actual = {
        "dataset_seal": report.get("fingerprint"),
        "day_settings": sha(day_config),
        "manifest_hash": sha(manifest_path),
        "code_fingerprint": stable_hash(manifest["code_hashes"]),
    }
    if expected != actual:
        raise ValueError("Stored dataset approval seal differs from frozen parent")
    return actual


def authenticate_sealed_parent(config, parent_path: Path,
                               expected_hash: str) -> tuple[dict, object, dict]:
    """Authenticate checkpoint and stored approval before any day pickle is read."""
    parent_path = Path(parent_path)
    if sha(parent_path) != expected_hash:
        raise ValueError("Parent hash mismatch")
    if parent_path.resolve() != (config.checkpoints_dir / "best_validation.pt").resolve():
        raise ValueError("Parent path mismatch")
    payload = torch.load(parent_path, map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    approval = verify_stored_approval(config.processed_dir,
        Path(config.improvement["day_data_config"]), metadata["dataset_approval"])
    schema, normalization, normalization_hash = load_feature_schema(
        config.processed_dir / "normalization.json")
    expected = {
        "config_hash": config.normalized_hash,
        "dataset_approval": approval,
        "normalization_stats": normalization,
        "normalization_hash": normalization_hash,
        "code_hashes": _tree_hashes(config.project_root / "src"),
        "update": 0,
        "phase": "imitation",
        "teacher_cursor": 300,
        "day_version": 2,
        "day_smoke": False,
        "day_horizon_min": 720,
    }
    if (any(metadata.get(key) != value for key, value in expected.items())
            or metadata["bc_cursor"]["epoch"] != 4):
        raise ValueError("Parent code/data/config/BC metadata differs")
    weights = payload["model_state"]
    if len(weights) != 66 or any(not torch.isfinite(t).all() for t in weights.values()):
        raise ValueError("Parent nonfinite or non-BC4 weights")
    if sha(parent_path) != expected_hash:
        raise ValueError("Parent hash changed during authentication")
    return payload, schema, approval


def load_sealed_bc4(config, parent_path: Path, expected_hash: str,
                    device: str) -> tuple[HeteroActorCritic, object, dict]:
    """Verify the existing BC4/checkpoint/TRAIN seal and return a frozen actor."""
    payload, schema, approval = authenticate_sealed_parent(config, parent_path,
                                                             expected_hash)
    weights = payload["model_state"]
    instance = load_day_instances(config.processed_dir, "train")[0]
    env = VehicleTaskEnv(0, reward_scale_min=REWARD_SCALE, day_horizon_min=720)
    graph = build_state_graph(instance, env.reset(instance), schema, config.top_k,
                              action_time_features=config.action_time_features)
    model = HeteroActorCritic(
        graph.vehicle_x.shape[1], graph.task_x.shape[1],
        config.ppo.hidden_size, config.ppo.message_passing_layers,
        candidate_feature_size=graph.candidate_attr.shape[1],
    ).to(device)
    model.load_state_dict(weights, strict=True)
    model.eval()
    model.requires_grad_(False)
    for parameter in model.parameters():
        parameter.grad = None
    if sha(parent_path) != expected_hash:
        raise ValueError("Parent hash changed during offline load")
    return model, schema, approval
