from dataclasses import replace
import json

import pandas as pd
import pytest

from .test_trainer import trainer_config
from vehicle_task_rl.training.day_trainer import DayTrainer
from vehicle_task_rl.training.day_evaluation import POLICIES, evaluate_day_v2, summarize_comparison, paired_results


def prepared(cfg):
    trainer = DayTrainer(cfg, 'cpu')
    trainer._monitor()
    return trainer


def test_complete_instance_commit_and_partial_resume(trainer_config, monkeypatch):
    import vehicle_task_rl.training.day_evaluation as module
    trainer = prepared(trainer_config)
    original = trainer._final_instances()[0]
    instances = [original, replace(original, instance_id='test-1')]
    monkeypatch.setattr(trainer, '_final_instances', lambda: instances)
    real = module._instance_rows
    monkeypatch.setattr(module, '_instance_rows', lambda t, i, b: None if i.instance_id == 'test-1' else real(t, i, b))
    first = evaluate_day_v2(trainer, limit_seconds=60)
    assert len(first) == 7 and set(first.policy) == POLICIES
    state = json.loads((trainer.cfg.results_dir / 'evaluation_summary.json').read_text(encoding='utf-8'))
    assert state['status'] == 'partial' and state['completed_instances'] == 1
    monkeypatch.setattr(module, '_instance_rows', real)
    full = evaluate_day_v2(trainer, limit_seconds=60)
    assert len(full) == 14 and full.all_tasks_completed.all() and full.day_feasible.all()
    assert (full.makespan <= 720).all() and (full.guard_seconds >= 0).all()
    assert full.equals(evaluate_day_v2(trainer, limit_seconds=60))
    for _, rows in full.groupby('instance_id'):
        seconds = rows.set_index('policy').inference_seconds
        assert seconds.best_heuristic >= sum(seconds[r] for r in ('ect', 'edd', 'min_slack'))
        assert seconds.hybrid >= seconds.best_heuristic + seconds.model_best_of_8
        guard = rows.set_index('policy').guard_seconds
        assert guard.best_heuristic >= sum(guard[r] for r in ('ect', 'edd', 'min_slack'))
        assert guard.hybrid >= guard.best_heuristic + guard.model_best_of_8


@pytest.mark.parametrize('change', ['weights', 'guard', 'test'])
def test_evaluation_refuses_changed_frozen_evidence(trainer_config, monkeypatch, change):
    trainer = prepared(trainer_config)
    evaluate_day_v2(trainer, limit_seconds=60)
    if change == 'weights':
        trainer._save('best_validation.pt')  # serialized RNG or model state may be same; change tensor explicitly
        with __import__('torch').no_grad():
            next(trainer.model.parameters()).add_(1)
        trainer._save('best_validation.pt')
    elif change == 'guard':
        path = trainer.cfg.results_dir / 'evaluation_state.json'
        state = json.loads(path.read_text(encoding='utf-8'))
        state['frozen']['guard_version'] = 'changed'
        path.write_text(json.dumps(state), encoding='utf-8')
    else:
        instance = trainer._final_instances()[0]
        monkeypatch.setattr(trainer, '_final_instances', lambda: [replace(instance, instance_id='other-test')])
    with pytest.raises(ValueError, match='frozen'):
        evaluate_day_v2(trainer, limit_seconds=60)


def test_invalid_or_incomplete_saved_rows_refused(trainer_config):
    trainer = prepared(trainer_config)
    frame = evaluate_day_v2(trainer, limit_seconds=60)
    frame.loc[0, 'makespan'] = 721
    frame.to_csv(trainer.cfg.results_dir / 'final_comparison.csv', index=False)
    with pytest.raises(ValueError, match='invalid'):
        evaluate_day_v2(trainer, limit_seconds=60)


def test_weighted_on_time_and_paired_wins():
    frame = pd.DataFrame([{'instance_id': str(n), 'policy': p, 'task_count': n, 'on_time_rate': on,
                           'total_tardiness': cost, 'final_imbalance': 1, 'total_empty_travel': 1,
                           'inference_seconds': 1, 'guard_seconds': .1, 'day_feasible': True,
                           'all_tasks_completed': True, 'blocked_action_fraction': .1}
                          for n, on in ((60, 1), (100, 0)) for p, cost in (('model_greedy', 1), ('ect', 2))])
    summary = summarize_comparison(frame)
    assert summary.loc['ect', 'on_time_rate'] == pytest.approx(60 / 160)
    paired = paired_results(frame)
    assert paired.loc[('model_greedy', 'ect'), 'wins'] == 2


def test_budget_overrun_never_commits_partial_instance(trainer_config, monkeypatch):
    trainer = prepared(trainer_config)
    import vehicle_task_rl.training.day_evaluation as module
    monkeypatch.setattr(module.RunBudget, 'expired', lambda self: True)
    frame = evaluate_day_v2(trainer, limit_seconds=60)
    assert frame.empty
    summary = json.loads((trainer.cfg.results_dir / 'evaluation_summary.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'partial'
