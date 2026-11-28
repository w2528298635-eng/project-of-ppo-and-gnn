import pytest
import torch

from .test_trainer import trainer_config
from vehicle_task_rl.training.day_trainer import DayTrainer
from vehicle_task_rl.training.day_probe import probe_model_batches, select_safe_batch


def test_probe_cannot_change_formal_model(trainer_config):
    trainer = DayTrainer(trainer_config, 'cpu')
    before = [p.detach().clone() for p in trainer.model.parameters()]
    budget = dict(trainer.budget.state)
    result = probe_model_batches(trainer.model, trainer.training_instances, trainer.schema, top_k=2)
    assert result['selected_minibatch_size'] == 32
    assert result['batches']['32']['max_logprob_difference'] <= 1e-5
    assert result['batches']['32']['finite']
    for a, b in zip(before, trainer.model.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert trainer.budget.state == budget and not trainer.optimizer.state


def test_batch_fallback_only_for_explicit_oom():
    safe = {'finite': True, 'max_logprob_difference': 1e-7, 'error_type': None}
    assert select_safe_batch({'16': safe, '32': safe}) == 32
    assert select_safe_batch({'16': safe, '32': {'finite': False, 'error_type': 'out_of_memory'}}) == 16
    for failure in ({'finite': False, 'error_type': 'numerical'},
                    {'finite': True, 'max_logprob_difference': 1e-3, 'error_type': None}):
        with pytest.raises(ValueError):
            select_safe_batch({'16': safe, '32': failure})
