"""Behavior gates for the single-case isolation experiment."""
from dataclasses import asdict
import json

import pytest
import torch

from experiments.critic_probe.trajectory import sha
from experiments.single_case_probe_20261006 import (load_bank, collect_single_case,
    decision_trace, validate_start_state, periodic_evaluation, BANK_HASH)
from experiments.tiny_overfit_probe_20261006 import build_bank, new_env
from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def schema():
    return FeatureSchema(('叉车', '货车'), ('卡车运输',),
        {'origin_lon': 121.6, 'origin_lat': 31.3, 'destination_lon': 121.6,
         'destination_lat': 31.3}, {})


def fleet():
    return (Vehicle('a', '货车', 8, 'a'), Vehicle('b', '货车', 8, 'b'),
            Vehicle('c', '叉车', 10, 'c'))


def uniform_model(day):
    graph = build_state_graph(day, new_env().reset(day), schema(), 5, action_time_features=True)
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], 8, 2, 3)
    with torch.no_grad():
        for parameter in (*model.actor.parameters(), *model.critic.parameters()):
            parameter.zero_()
    return model


def test_frozen_bank_roundtrip_keeps_task_and_fleet_identity(tmp_path):
    # Rebuilding or slicing cases rather than reading their frozen fields breaks this.
    bank = build_bank(fleet())
    path = tmp_path / 'cases.json'
    path.write_text(json.dumps([asdict(day) for day in bank], ensure_ascii=False), encoding='utf-8')
    assert load_bank(path, sha(path)) == bank


def test_frozen_bank_rejects_hash_change_before_loading(tmp_path):
    path = tmp_path / 'cases.json'
    path.write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='hash'):
        load_bank(path, '0' * 64)


def test_single_case_buffer_has_only_nine_complete_target_days():
    # Mixing another case or not resetting daily state must fail these assertions.
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        day = build_bank(fleet())[0]
        buffer, rows = collect_single_case(uniform_model(day), day, schema())
        assert len(buffer) == 36
        assert len(rows) == 9
        assert sum(entry.done for entry in buffer.entries) == 9
        assert {entry.instance.instance_id for entry in buffer.entries} == {day.instance_id}
        assert all(row['complete'] and row['makespan'] < 720 for row in rows)
        assert [i for i, entry in enumerate(buffer.entries) if entry.done] == list(range(3, 36, 4))
    finally:
        torch.set_num_threads(old_threads)


def test_trace_uses_future_cost_and_stochastic_value_target_without_mutation():
    # Two 10-minute jobs, due at 5: split trucks costs 10; one truck costs 20.
    # Uniform policy chooses each second truck with 1/2 probability: expected 15.
    tasks = tuple(Task(str(i), str(i), '卡车运输', '货车', 8, 121.6, 31.3, 121.6,
                       31.3, 5, 0, 5, 5) for i in range(2))
    day = DailyInstance('hand_checked', DatasetSplit.TRAIN, fleet(), tasks,
                        ((0, 0), (0, 0), (0, 0)), ((0, 0), (0, 0)), 540)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = uniform_model(day)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        trace = decision_trace(model, day, schema())
        assert trace['exact_total_tardiness'] == 10
        assert trace['greedy_total_tardiness'] == 20
        assert trace['exact_policy_expected_tardiness'] == pytest.approx(15)
        assert trace['regret_sum'] == 10
        assert trace['first_positive_regret_step'] == 2
        assert [row['regret_min'] for row in trace['steps']] == [0, 10]
        assert trace['steps'][0]['critic_predicted_remaining_tardiness'] == 0
        assert trace['steps'][0]['exact_policy_remaining_tardiness'] == pytest.approx(15)
        assert trace['steps'][1]['exact_policy_remaining_tardiness'] == pytest.approx(10)
        assert trace['steps'][1]['selected_action'] == [0, 1]
        assert torch.equal(torch.get_rng_state(), rng)
        assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    finally:
        torch.set_num_threads(old_threads)


def test_trace_deadline_never_publishes_a_partial_exact_answer():
    day = build_bank(fleet())[0]
    with pytest.raises(TimeoutError):
        decision_trace(uniform_model(day), day, schema(), should_stop=lambda: True)


def test_start_state_rejects_trained_weights_or_changed_data():
    # It must never silently load the old trained best or a changed normalization.
    good = {'run': 'tiny_overfit_probe_20261006', 'update': 0, 'seed': 20261006,
            'case_hash': BANK_HASH, 'normalization_hash': 'n',
            'reward_scale': 1791.9045708233343,
            'model_state': {'parameter': torch.zeros(1)}}
    validate_start_state(good, 'n')
    for field, value in [('update', 775), ('run', 'old_formal_run'),
                         ('case_hash', 'wrong'), ('normalization_hash', 'changed')]:
        with pytest.raises(ValueError):
            validate_start_state({**good, field: value}, 'n')
    with pytest.raises(ValueError):
        validate_start_state({**good, 'model_state': {'parameter': torch.tensor(float('nan'))}}, 'n')


def test_single_case_rejects_other_task_counts_before_rollout():
    with pytest.raises(ValueError, match='four-task'):
        collect_single_case(None, build_bank(fleet())[2], schema())


def test_work_deadline_during_other_case_evaluation_returns_to_closure():
    bank = build_bank(fleet())
    count = 0
    def stop_in_second_case():
        nonlocal count
        count += 1
        return count > 4
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = uniform_model(bank[0])
        rng = torch.get_rng_state().clone()
        assert periodic_evaluation(model, bank, schema(), stop_in_second_case) is None
        assert torch.equal(torch.get_rng_state(), rng)
    finally:
        torch.set_num_threads(old_threads)


def test_freshness_rechecked_after_lock_without_overwriting_completed_run(tmp_path, monkeypatch):
    import experiments.single_case_probe_20261006 as probe
    from experiments.critic_probe.runner import atomic_json
    monkeypatch.setattr(probe, '__file__', str(tmp_path / 'experiments/probe.py'))
    original_check = probe.check_fresh
    old_budget = {'limit_seconds': 3600., 'elapsed_seconds': 25.,
                  'sessions': 1, 'session_start_utc': None}
    inserted = False
    def simulate_competing_finish(results, checkpoints, **kwargs):
        nonlocal inserted
        original_check(results, checkpoints, **kwargs)
        if not inserted:
            inserted = True
            atomic_json(results / 'budget.json', old_budget)
    monkeypatch.setattr(probe, 'check_fresh', simulate_competing_finish)
    with pytest.raises(ValueError, match='Existing probe'):
        probe.main(['--device', 'cpu'])
    results = tmp_path / 'results' / probe.RUN
    assert json.loads((results / 'budget.json').read_text()) == old_budget
    assert not (results / 'summary.json').exists()
    assert not (results / 'run.lock').exists()


def test_failure_preserves_primary_error_and_attempts_protected_post_audit(tmp_path, monkeypatch):
    import experiments.single_case_probe_20261006 as probe
    source = tmp_path / 'experiments/probe.py'
    source.parent.mkdir()
    source.write_text('# controlled source fixture', encoding='utf-8')
    test_source = tmp_path / 'tests/day/test_single_case_probe.py'
    test_source.parent.mkdir(parents=True)
    test_source.write_text('# controlled test fixture', encoding='utf-8')
    protected = tmp_path / 'protected.txt'
    protected.write_text('before', encoding='utf-8')
    monkeypatch.setattr(probe, '__file__', str(source))
    # Only replace the slow external identity reader; it still hashes a real file.
    monkeypatch.setattr(probe, 'capture_identity', lambda cfg: {
        'protected': {'fixture': sha(protected)}, 'old_artifacts': {}, 'data_hash': 'fixed'})
    def fail_loading(*args):
        protected.write_text('unexpected mutation', encoding='utf-8')
        raise RuntimeError('injected bank failure')
    monkeypatch.setattr(probe, 'load_bank', fail_loading)
    with pytest.raises(RuntimeError, match='injected bank failure'):
        probe.main(['--device', 'cpu'])
    results = tmp_path / 'results' / probe.RUN
    summary = json.loads((results / 'summary.json').read_text(encoding='utf-8'))
    audit = json.loads((results / 'safety_audit.json').read_text(encoding='utf-8'))
    assert summary['complete'] is False
    assert summary['error'] == 'RuntimeError: injected bank failure'
    assert summary['safety_verified'] is False
    assert summary['formal_data_modified'] is None
    assert 'changed' in summary['safety_error']
    assert audit['unchanged'] is False
    assert json.loads((results / 'budget.json').read_text())['session_start_utc'] is None
    assert not (results / 'run.lock').exists()
