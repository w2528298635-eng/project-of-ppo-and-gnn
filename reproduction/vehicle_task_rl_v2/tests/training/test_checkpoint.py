from __future__ import annotations

import random

import numpy as np
import torch
import pytest

from vehicle_task_rl.training.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_round_trip_restores_training_and_rng_state(tmp_path) -> None:
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    expected_parameters = [parameter.detach().clone() for parameter in model.parameters()]
    path = tmp_path / "checkpoint.pt"
    metadata = {
        "curriculum_stage": "overfit10",
        "curriculum_stage_index": 0,
        "stage_update": 3,
        "trainer_rng_state": random.Random(5).getstate(),
        "update": 3,
        "best_training_score": 1.25,
        "config_hash": "config",
        "source_hashes": {"source": "hash"},
        "road_hashes": {"road": "hash"},
        "cache_fingerprint": "cache",
        "cache_version": "v1",
        "normalization_stats": {"mean": 1.0},
        "normalization_hash": "norm",
        "code_hashes": {"code": "hash"},
    }
    save_checkpoint(path, model, optimizer, metadata)
    expected_random = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(1)

    for parameter in model.parameters():
        parameter.data.zero_()
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    restored = load_checkpoint(path, model, optimizer, device="cpu")

    assert restored == metadata
    for actual, expected in zip(model.parameters(), expected_parameters):
        torch.testing.assert_close(actual, expected)
    assert random.random() == expected_random
    assert np.random.random() == expected_numpy
    torch.testing.assert_close(torch.rand(1), expected_torch)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_checkpoint_load_restores_cpu_rng_without_device_error(tmp_path) -> None:
    model = torch.nn.Linear(2, 1).cuda()
    optimizer = torch.optim.Adam(model.parameters())
    metadata = {
        "curriculum_stage": "smoke",
        "curriculum_stage_index": 0,
        "stage_update": 1,
        "trainer_rng_state": random.Random(5).getstate(),
        "update": 1,
        "best_training_score": 2.0,
        "config_hash": "config",
        "source_hashes": {},
        "road_hashes": {},
        "cache_fingerprint": "cache",
        "cache_version": "v1",
        "normalization_stats": {},
        "normalization_hash": "norm",
        "code_hashes": {},
    }
    path = tmp_path / "cuda.pt"
    save_checkpoint(path, model, optimizer, metadata)
    load_checkpoint(path, model, optimizer, device="cuda")
