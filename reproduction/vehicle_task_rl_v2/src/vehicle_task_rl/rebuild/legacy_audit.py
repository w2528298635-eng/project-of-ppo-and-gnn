"""Read-only authentication of the frozen BC4 for versioned rebuild audits."""

from pathlib import Path
import hashlib

import torch

from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.training.trainer import load_feature_schema


BC4_SHA256 = "4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_historical_sources(source_root: Path, expected_hashes: dict[str, str]) -> int:
    """Check every file in the original seal, without treating new files as old edits."""
    if not expected_hashes:
        raise ValueError("historical source manifest is empty")
    root = Path(source_root).resolve()
    for name, expected in expected_hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"historical source changed or disappeared: {name}")
    return len(expected_hashes)


def load_bc4_for_audit(config, *, device: str = "cpu"):
    """Verify old bytes and stored seals, then load frozen weights for inference."""
    from experiments.ppo_first_multi_alt_offline_loader_20261017 import verify_stored_approval

    parent = Path(config.checkpoints_dir) / "best_validation.pt"
    if file_sha256(parent) != BC4_SHA256:
        raise ValueError("frozen BC4 parent hash mismatch")
    payload = torch.load(parent, map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    approval = verify_stored_approval(config.processed_dir,
        Path(config.improvement["day_data_config"]), metadata["dataset_approval"])
    schema, normalization, normalization_hash = load_feature_schema(
        Path(config.processed_dir) / "normalization.json")
    sealed_source_count = verify_historical_sources(
        Path(config.project_root) / "src", metadata["code_hashes"])
    expected = {"config_hash": config.normalized_hash,
                "dataset_approval": approval,
                "normalization_stats": normalization,
                "normalization_hash": normalization_hash,
                "update": 0, "phase": "imitation", "teacher_cursor": 300,
                "day_version": 2, "day_smoke": False, "day_horizon_min": 720}
    if any(metadata.get(name) != value for name, value in expected.items()):
        raise ValueError("frozen BC4 metadata differs from stored seal")
    if metadata["bc_cursor"]["epoch"] != 4:
        raise ValueError("frozen BC4 training cursor differs")
    weights = payload["model_state"]
    if len(weights) != 66 or any(not torch.isfinite(tensor).all() for tensor in weights.values()):
        raise ValueError("frozen BC4 tensor inventory is invalid")
    first_train = load_day_instances(config.processed_dir, "train")[0]
    env = VehicleTaskEnv(balance_lambda=0, reward_scale_min=720)
    graph = build_state_graph(first_train, env.reset(first_train), schema, config.top_k,
                              action_time_features=config.action_time_features)
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1],
                              config.ppo.hidden_size, config.ppo.message_passing_layers,
                              candidate_feature_size=graph.candidate_attr.shape[1]).to(device)
    model.load_state_dict(weights, strict=True)
    model.eval()
    model.requires_grad_(False)
    for parameter in model.parameters():
        parameter.grad = None
    if file_sha256(parent) != BC4_SHA256:
        raise ValueError("frozen BC4 parent changed during load")
    return model, schema, {"parent_sha256": BC4_SHA256,
                           "historical_source_file_count": sealed_source_count,
                           "normalization_sha256": normalization_hash,
                           "stored_approval": approval}
