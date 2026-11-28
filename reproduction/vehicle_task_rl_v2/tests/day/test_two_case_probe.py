"""Exposure matching and transactional three-arm diagnostic contracts."""
import copy
import importlib
import json
from pathlib import Path
import shutil

import pytest
import torch

from experiments.tiny_overfit_probe_20261006 import build_bank, new_env
from vehicle_task_rl.domain import Vehicle
from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def probe():
    return importlib.import_module('experiments.two_case_probe_20261007')


def fixture_inputs():
    schema = FeatureSchema(('叉车', '货车'), ('卡车运输',), {}, {})
    bank = build_bank((Vehicle('a', '货车', 8, 'a'), Vehicle('b', '货车', 8, 'b'),
                       Vehicle('c', '叉车', 10, 'c')))
    g = build_state_graph(bank[0], new_env().reset(bank[0]), schema, 5, action_time_features=True)
    torch.manual_seed(71)
    return schema, bank, HeteroActorCritic(g.vehicle_x.shape[1], g.task_x.shape[1], 8, 1, 3)


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('round_index', [1, 2, 3])
def test_round_schedule_matches_nine_days_per_case(round_index):
    # A mixed arm with only nine days would halve each case's practice.
    schedule = probe().round_schedule(round_index)
    assert schedule['single0'] == [(0,) * 9]
    assert schedule['single1'] == [(1,) * 9]
    assert len(schedule['joint']) == 2 and all(len(b) == 9 for b in schedule['joint'])
    assert [x for b in schedule['joint'] for x in b].count(0) == 9
    assert [x for b in schedule['joint'] for x in b].count(1) == 9
    assert all(a != b for a, b in zip(schedule['joint'][0], schedule['joint'][0][1:]))


def test_collection_uses_only_complete_four_task_days_and_fresh_rollouts():
    schema, bank, model = fixture_inputs()
    p = probe()
    buffer, rows = p.collect_batch(model, bank[:2], schema, (0, 1, 0, 1, 0, 1, 0, 1, 0), 1, [0, 0])
    assert len(buffer) == 36 and sum(e.done for e in buffer.entries) == 9
    assert [r['instance_id'] for r in rows].count('diagnostic_tiny_0_4') == 5
    assert all(r['complete'] and r['makespan'] <= 720 for r in rows)
    with pytest.raises(ValueError):
        p.collect_batch(model, (bank[0], bank[2]), schema, (0,) * 9, 1, [0, 0])
    with pytest.raises(ValueError):
        p.collect_batch(model, bank[:2], schema, (0,) * 8, 1, [0, 0])


def test_round_real_ppo_has_matched_exposure_independent_parameters_and_rng():
    schema, bank, parent = fixture_inputs()
    p = probe()
    arms = p.make_arms(parent, schema)
    before = copy.deepcopy(parent.state_dict())
    cpu, cuda = torch.get_rng_state().clone(), torch.cuda.get_rng_state_all()
    stats = p.run_round(arms, bank[:2], schema, 1)
    assert torch.equal(cpu, torch.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(cuda, torch.cuda.get_rng_state_all()))
    assert all(torch.equal(t, before[k]) for k, t in parent.state_dict().items())
    assert stats['single0']['case_complete_days'] == [9, 0]
    assert stats['single1']['case_complete_days'] == [0, 9]
    assert stats['joint']['case_complete_days'] == [9, 9]
    assert [stats[n]['ppo_updates'] for n in ('single0', 'single1', 'joint')] == [1, 1, 2]
    for row in stats.values():
        assert row['optimized_transitions'] > 0 and row['optimization_coverage'] == 1
    # Identical policy plus per-case/per-episode seeds reproduce first-batch actions.
    assert stats['joint']['batches'][0]['actions'][::2] == stats['single0']['batches'][0]['actions'][:5]
    assert len({id(next(a['model'].parameters())) for a in arms.values()}) == 3


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_nested_equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_nested_equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize('error', [TimeoutError, ValueError])
def test_last_optimization_failure_restores_every_model_and_nonempty_adam(error, monkeypatch):
    schema, bank, parent = fixture_inputs()
    p = probe()
    arms = p.make_arms(parent, schema)
    p.run_round(arms, bank[:2], schema, 1)
    saved = {n: (copy.deepcopy(a['model'].state_dict()), copy.deepcopy(a['optimizer'].state_dict()))
             for n, a in arms.items()}
    cpu = torch.get_rng_state().clone()
    actual, calls = arms['joint']['ppo'].update, 0
    def fail_last(buffer):
        nonlocal calls
        calls += 1
        result = actual(buffer)
        if calls == 2:
            raise error('last optimization boundary')
        return result
    monkeypatch.setattr(arms['joint']['ppo'], 'update', fail_last)
    if error is TimeoutError:
        assert p.run_round(arms, bank[:2], schema, 2) is None
    else:
        with pytest.raises(ValueError, match='last optimization'):
            p.run_round(arms, bank[:2], schema, 2)
    assert torch.equal(cpu, torch.get_rng_state())
    for n, arm in arms.items():
        assert_nested_equal(arm['model'].state_dict(), saved[n][0])
        assert_nested_equal(arm['optimizer'].state_dict(), saved[n][1])


def test_real_optimizer_deadline_rolls_back_whole_round(monkeypatch):
    schema, bank, parent = fixture_inputs()
    stopped = False
    def stop():
        return stopped
    arms = probe().make_arms(parent, schema, stop)
    saved = {n: copy.deepcopy(a['model'].state_dict()) for n, a in arms.items()}
    actual = arms['joint']['optimizer'].step
    def expire(*args, **kwargs):
        nonlocal stopped
        result = actual(*args, **kwargs)
        stopped = True
        return result
    monkeypatch.setattr(arms['joint']['optimizer'], 'step', expire)
    assert probe().run_round(arms, bank[:2], schema, 1, stop) is None
    for n, arm in arms.items():
        assert_nested_equal(arm['model'].state_dict(), saved[n])
        assert not arm['optimizer'].state


def test_assessment_requires_final_policy_quality_stability_and_full_safe_run():
    # A lucky greedy snapshot, unfinished budget, or forgotten second case is not a pass.
    good = {'final': {'days': [{'total_tardiness': 31.}, {'total_tardiness': 34.}]},
            'final_traces': [{'exact_policy_expected_tardiness': 31.1},
                             {'exact_policy_expected_tardiness': 34.1}]}
    reports = {n: copy.deepcopy(good) for n in ('single0', 'single1', 'joint')}
    history = [{n: [31., 34.] for n in reports} for _ in range(5)]
    p = probe()
    assert p.assess(reports, history, complete=True, safety=True) == 'joint_learning_supported_single_seed'
    assert p.assess(reports, history, complete=False, safety=True) == 'partial'
    assert p.assess(reports, history, complete=True, safety=False) == 'safety_failed'
    reports['joint']['final_traces'][1]['exact_policy_expected_tardiness'] = 50.
    assert p.assess(reports, history, complete=True, safety=True) == 'joint_difficulty_supported_in_this_setting'
    history[-1]['single1'][1] = 50.
    assert p.assess(reports, history, complete=True, safety=True) == 'inconclusive_single_case_not_learned'


def test_competing_run_cannot_reset_budget_between_fresh_check_and_lock(tmp_path, monkeypatch):
    p = probe()
    monkeypatch.setattr(p, '__file__', str(tmp_path / 'experiments/probe.py'))
    original, inserted = p.check_fresh, False
    old = {'limit_seconds': 7200., 'elapsed_seconds': 42., 'session_start_utc': None, 'sessions': 1}
    def competitor(results, checkpoints, **kw):
        nonlocal inserted
        original(results, checkpoints, **kw)
        if not inserted:
            inserted = True
            p.atomic_json(results / 'budget.json', old)
    monkeypatch.setattr(p, 'check_fresh', competitor)
    with pytest.raises(ValueError, match='Existing probe'):
        p.main(['--device', 'cpu'])
    results = tmp_path / 'results' / p.RUN
    assert json.loads((results / 'budget.json').read_text()) == old
    assert not (results / 'run.lock').exists()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_real_entrypoint_two_rounds_reload_and_closed_budget(tmp_path, monkeypatch, device):
    p = probe()
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from experiments.critic_probe.runner import load_probe_checkpoint
    root = Path(p.__file__).resolve().parents[1]
    cfg = p.ExperimentConfig.load(root / 'configs/train_day_v2.yaml')
    source = tmp_path / 'experiments/probe.py'
    source.parent.mkdir()
    shutil.copy2(p.__file__, source)
    tests = tmp_path / 'tests/day/test_two_case_probe.py'
    tests.parent.mkdir(parents=True)
    shutil.copy2(__file__, tests)
    for name in ('tiny_days.json', 'references.json'):
        target = tmp_path / 'results/tiny_overfit_probe_20261006' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / 'results/tiny_overfit_probe_20261006' / name, target)
    old = root / 'checkpoints/tiny_overfit_probe_20261006'
    target = tmp_path / 'checkpoints/tiny_overfit_probe_20261006'
    target.mkdir(parents=True)
    pointer = torch.load(old / 'initial.pt', map_location='cpu', weights_only=False)
    for name in ('initial.pt', pointer['generation']):
        shutil.copy2(old / name, target / name)
    monkeypatch.setattr(p, '__file__', str(source))
    monkeypatch.setattr(p, 'MAX_ROUNDS', 2)
    monkeypatch.setattr(p.ExperimentConfig, 'load', lambda path: cfg)
    monkeypatch.setattr(p, 'capture_identity', lambda cfg: {'old_artifacts': {}, 'data_hash': 'fixed'})
    actual = p.evaluate
    monkeypatch.setattr(p, 'evaluate', lambda *a, **kw: actual(*a, **{**kw, 'samples': min(kw.get('samples', 0), 2)}))
    assert p.main(['--device', device]) == 0
    results = tmp_path / 'results' / p.RUN
    summary = json.loads((results / 'summary.json').read_text(encoding='utf-8'))
    assert summary['complete'] and summary['safety_verified'] and summary['matched_rounds_completed'] == 2
    assert json.loads((results / 'budget.json').read_text())['session_start_utc'] is None
    assert not (results / 'run.lock').exists()
    schema, _, _ = p.load_feature_schema(cfg.processed_dir / 'normalization.json')
    bank = p.load_bank(tmp_path / 'results/tiny_overfit_probe_20261006/tiny_days.json', p.BANK_HASH)[:2]
    g = build_state_graph(bank[0], new_env().reset(bank[0]), schema, 5, action_time_features=True)
    for n, updates in [('single0', 2), ('single1', 2), ('joint', 4)]:
        state = load_probe_checkpoint(tmp_path / 'checkpoints' / p.RUN / n / 'latest.pt')
        assert state['ppo_updates'] == updates and len(state['model_state']) == 66
        model = HeteroActorCritic(g.vehicle_x.shape[1], g.task_x.shape[1], 128, 2, 3).to(device)
        model.load_state_dict(state['model_state'], strict=True)
        score = actual(model, bank, schema)
        assert score['total_tardiness'] == summary['arms'][n]['final']['total_tardiness']
    budget_bytes = (results / 'budget.json').read_bytes()
    with pytest.raises(ValueError, match='Existing probe'):
        p.main(['--device', device])
    assert (results / 'budget.json').read_bytes() == budget_bytes


@pytest.mark.parametrize('fault', ['load', 'source', 'stdout', 'summary', 'lock'])
def test_primary_failure_audit_and_clock_close(tmp_path, monkeypatch, fault):
    p = probe()
    source = tmp_path / 'experiments/probe.py'
    source.parent.mkdir()
    source.write_text('# source', encoding='utf-8')
    tests = tmp_path / 'tests/day/test_two_case_probe.py'
    tests.parent.mkdir(parents=True)
    tests.write_text('# test', encoding='utf-8')
    protected = tmp_path / 'protected.txt'
    protected.write_text('before', encoding='utf-8')
    monkeypatch.setattr(p, '__file__', str(source))
    audit_calls = []
    def audit(cfg):
        audit_calls.append(1)
        return {'old_artifacts': {}, 'data_hash': 'fixed', 'protected': protected.read_text()}
    monkeypatch.setattr(p, 'capture_identity', audit)
    def fail(*a):
        protected.write_text('after', encoding='utf-8')
        raise RuntimeError('original load failure')
    monkeypatch.setattr(p, 'load_bank', fail)
    if fault == 'source':
        def broken(*a):
            raise OSError('source failure')
        monkeypatch.setattr(p, 'file_hashes', broken)
    if fault == 'stdout':
        import builtins
        original = builtins.print
        def broken_print(*a, **kw):
            if a and 'closure_checks' in str(a[0]):
                raise BrokenPipeError('closure print failure')
            return original(*a, **kw)
        monkeypatch.setattr(p, 'print', broken_print, raising=False)
    if fault == 'summary':
        original, failed = p.atomic_json, False
        def broken_json(path, obj):
            nonlocal failed
            if path.name == 'summary.json' and not failed:
                failed = True
                raise OSError('summary failure')
            return original(path, obj)
        monkeypatch.setattr(p, 'atomic_json', broken_json)
    if fault == 'lock':
        original, failed = p.RunLock.__exit__, False
        def fail_release_once(self, *args):
            nonlocal failed
            if not failed:
                failed = True
                raise OSError('lock release failure')
            return original(self, *args)
        monkeypatch.setattr(p.RunLock, '__exit__', fail_release_once)
    expected = 'source failure' if fault == 'source' else 'original load failure'
    with pytest.raises((OSError, RuntimeError), match=expected):
        p.main(['--device', 'cpu'])
    results = tmp_path / 'results' / p.RUN
    summary = json.loads((results / 'summary.json').read_text(encoding='utf-8'))
    assert not summary['complete'] and not summary['safety_verified'] and expected in summary['error']
    assert audit_calls and not (results / 'run.lock').exists()
    assert json.loads((results / 'budget.json').read_text())['session_start_utc'] is None
    if fault == 'lock':
        assert 'lock release failure' in summary['lock_cleanup_error']


def test_success_body_lock_error_cannot_leave_a_complete_summary(tmp_path, monkeypatch):
    p = probe()
    original = p.RunLock.__exit__
    def fail_after_release(self, *args):
        original(self, *args)
        raise OSError('post-release I/O failure')
    monkeypatch.setattr(p.RunLock, '__exit__', fail_after_release)
    with pytest.raises(OSError, match='post-release'):
        with p.GuardedRunLock(tmp_path):
            p.atomic_json(tmp_path / 'summary.json', {'complete': True, 'status': 'matched_round_limit'})
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert not summary['complete'] and summary['status'] == 'lock_cleanup_failed'
    assert 'post-release' in summary['lock_cleanup_error']
    assert not (tmp_path / 'run.lock').exists()


@pytest.mark.parametrize('end_time, complete', [(10., True), (70., False)])
def test_lock_boundary_reconciles_budget_after_terminal_publication(tmp_path, monkeypatch, end_time, complete):
    p = probe()
    clock = [0.]
    monkeypatch.setattr(p.time, 'time', lambda: clock[0])
    with p.GuardedRunLock(tmp_path) as lock:
        budget = p.RunBudget(tmp_path / 'budget.json', 60.)
        budget.begin_session()
        lock.budget, lock.budget_started = budget, budget.state['session_start_utc']
        clock[0] = 2.
        budget.close_session()
        p.atomic_json(tmp_path / 'summary.json', {'complete': True, 'status': 'matched_round_limit', 'elapsed_seconds': 2.})
        clock[0] = end_time
    state = json.loads((tmp_path / 'budget.json').read_text())
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert state['elapsed_seconds'] == end_time and state['session_start_utc'] is None
    assert summary['elapsed_seconds'] == end_time and summary['complete'] is complete
    assert not (tmp_path / 'run.lock').exists()
