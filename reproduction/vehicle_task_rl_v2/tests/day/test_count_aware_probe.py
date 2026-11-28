"""Behavior gates for the isolated count-input comparison."""
import copy
import importlib
import math

import pytest
import torch

from experiments.tiny_overfit_probe_20261006 import build_bank, new_env
from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph, batch_state_graphs
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def probe():
    return importlib.import_module('experiments.count_aware_probe_20261007')


def schema():
    return FeatureSchema(('叉车', '货车'), ('卡车运输',), {}, {})


def fleet():
    return (Vehicle('a', '货车', 8, 'a'), Vehicle('b', '货车', 8, 'b'),
            Vehicle('c', '叉车', 10, 'c'))


def homogeneous(n):
    tasks = tuple(Task(str(i), str(i), '卡车运输', '货车', 8, 121.6, 31.3,
                       121.6, 31.3, 5, 0, 5, 5) for i in range(n))
    return DailyInstance(f'hand_{n}', DatasetSplit.TRAIN, fleet(), tasks,
        tuple(tuple(0. for _ in tasks) for _ in fleet()),
        tuple(tuple(0. for _ in tasks) for _ in tasks), 540.)


def graph(day):
    return build_state_graph(day, new_env().reset(day), schema(), 5,
                             action_time_features=True)


def original():
    torch.manual_seed(71)
    g = graph(homogeneous(2))
    return HeteroActorCritic(g.vehicle_x.shape[1], g.task_x.shape[1], 8, 1, 3)


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_zero_initialized_count_preserves_parent_policy_value_and_rng():
    # Nonzero/random count initialization or shared parameter aliases breaks this.
    parent = original()
    saved = copy.deepcopy(parent.state_dict())
    actor_saved = copy.deepcopy(parent.actor.state_dict())
    rng = torch.get_rng_state().clone()
    models = [probe().CountAwareActorCritic(parent, enabled=e) for e in (False, True)]
    assert torch.equal(torch.get_rng_state(), rng)
    for day in (homogeneous(2), homogeneous(4), build_bank(fleet())[2]):
        expected = parent(graph(day))
        for model in models:
            actual = model(graph(day))
            assert torch.equal(actual[0], expected[0])
            assert torch.equal(actual[1], expected[1])
    with torch.no_grad():
        next(models[0].actor.parameters()).add_(1)
    assert all(torch.equal(v, saved[k]) for k, v in parent.state_dict().items())
    assert all(torch.equal(v, actor_saved[k]) for k, v in models[1].actor.state_dict().items())
    assert not torch.equal(next(models[0].actor.parameters()), next(models[1].actor.parameters()))


def test_count_changes_only_value_and_uses_each_graph_task_nodes():
    # Counting candidate edges would return 4/8, not the hand-derived 2/4.
    parent = original()
    with torch.no_grad():
        for p in parent.critic.parameters():
            p.zero_()
    enabled = probe().CountAwareActorCritic(parent, enabled=True)
    masked = probe().CountAwareActorCritic(parent, enabled=False)
    with torch.no_grad():
        for model in (enabled, masked):
            model.critic.count_projection.weight[0, 0] = 8.
            model.critic.base[2].weight[0, 0] = 1.
    two, four = graph(homogeneous(2)), graph(homogeneous(4))
    for g, want in ((two, 2.), (four, 4.)):
        logits, value = enabled(g)
        assert torch.equal(logits, parent(g)[0])
        assert float(value) == want
        assert float(masked(g)[1]) == 0.
    assert enabled(batch_state_graphs([four, two]))[1].tolist() == [4., 2.]


def test_count_projection_gets_gradient_only_when_enabled():
    parent = original()
    with torch.no_grad():
        for p in parent.critic.parameters():
            p.zero_()
        parent.critic[0].bias[0] = 1.
        parent.critic[2].weight[0, 0] = 1.
    for enabled, want in ((False, 0.), (True, .25)):
        model = probe().CountAwareActorCritic(parent, enabled=enabled)
        model(graph(homogeneous(2)))[1].backward()
        assert float(model.critic.count_projection.weight.grad[0, 0]) == want


@pytest.mark.parametrize('scale', [0., -1., float('inf'), float('nan')])
def test_count_scale_rejects_nonpositive_or_nonfinite(scale):
    with pytest.raises(ValueError):
        probe().CountAwareActorCritic(original(), enabled=True, count_scale=scale)


def test_mixed_collection_has_six_complete_days_and_36_states():
    # Missing a scale, repeating one day or continuing across days violates this.
    buffer, rows = probe().collect_mixed(original(), build_bank(fleet()), schema(), update=1)
    assert len(buffer) == 36 and len(rows) == 6
    assert sum(e.done for e in buffer.entries) == 6
    counts = {}
    for entry in buffer.entries:
        counts[entry.instance.instance_id] = counts.get(entry.instance.instance_id, 0) + 1
    assert counts == {'diagnostic_tiny_0_4': 4, 'diagnostic_tiny_1_4': 4,
        'diagnostic_tiny_2_6': 6, 'diagnostic_tiny_3_6': 6,
        'diagnostic_tiny_4_8': 8, 'diagnostic_tiny_5_8': 8}
    assert all(r['complete'] and r['makespan'] <= 720 for r in rows)


def test_pair_optimizes_both_arms_with_identical_initial_sampling():
    arms = probe().make_arms(original(), schema())
    rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all()
    result = probe().run_pair(arms, build_bank(fleet()), schema(), update=1)
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))
    assert result['control']['action_hash'] == result['count']['action_hash']
    assert result['control']['order_ids'] == result['count']['order_ids']
    for name in ('control', 'count'):
        row = result[name]
        assert row['rollout_transitions'] == 36 and row['sampled_complete_days'] == 6
        assert row['optimized_transitions'] > 0 and row['ppo_minibatches'] > 0
        assert row['optimization_coverage'] == 1
        assert all(math.isfinite(v) for v in row.values() if isinstance(v, (int, float)))
    assert torch.count_nonzero(arms['control']['model'].critic.count_projection.weight) == 0
    assert torch.count_nonzero(arms['count']['model'].critic.count_projection.weight) > 0


@pytest.mark.parametrize('error', [TimeoutError, ValueError])
def test_second_arm_failure_rolls_back_the_whole_pair(error, monkeypatch):
    # Publishing one advanced arm would silently compare unequal training budgets.
    arms = probe().make_arms(original(), schema())
    before = {name: copy.deepcopy(arm['model'].state_dict()) for name, arm in arms.items()}
    rng = torch.get_rng_state().clone()
    actual = arms['count']['ppo'].update
    def fail_after_real_optimization(buffer):
        actual(buffer)
        raise error('injected second-arm publication boundary')
    monkeypatch.setattr(arms['count']['ppo'], 'update', fail_after_real_optimization)
    if error is TimeoutError:
        assert probe().run_pair(arms, build_bank(fleet()), schema(), update=1) is None
    else:
        with pytest.raises(ValueError, match='second-arm'):
            probe().run_pair(arms, build_bank(fleet()), schema(), update=1)
    assert torch.equal(torch.get_rng_state(), rng)
    for name, arm in arms.items():
        assert all(torch.equal(t, before[name][k]) for k, t in arm['model'].state_dict().items())
        assert not arm['optimizer'].state  # Adam was fresh before the discarded pair.


def test_real_mid_minibatch_deadline_is_partial_not_algorithm_failure(monkeypatch):
    stopped = False
    def stop():
        return stopped
    arms = probe().make_arms(original(), schema(), stop)
    before = {n: copy.deepcopy(a['model'].state_dict()) for n, a in arms.items()}
    actual_step = arms['count']['optimizer'].step
    def expire_after_real_step(*args, **kwargs):
        nonlocal stopped
        result = actual_step(*args, **kwargs)
        stopped = True
        return result
    monkeypatch.setattr(arms['count']['optimizer'], 'step', expire_after_real_step)
    assert probe().run_pair(arms, build_bank(fleet()), schema(), update=1, should_stop=stop) is None
    for name, arm in arms.items():
        assert all(torch.equal(t, before[name][k]) for k, t in arm['model'].state_dict().items())
        assert not arm['optimizer'].state


def test_alias_value_error_uses_current_policy_not_optimal_return():
    # Uniform two-truck policy: two jobs expected15/optimal10; four expected50/optimal40.
    parent = original()
    with torch.no_grad():
        for p in (*parent.actor.parameters(), *parent.critic.parameters()):
            p.zero_()
    result = probe().alias_evaluation(parent, fleet(), schema())
    assert [x['exact_total_tardiness'] for x in result['traces']] == [10., 40.]
    assert [x['exact_policy_expected_tardiness'] for x in result['traces']] == pytest.approx([15., 50.])
    assert result['root_value_mse_min2'] == pytest.approx(1362.5)


def test_comparison_gate_needs_complete_safe_pairs_and_both_schedule_checks():
    control = {'final': {'total_tardiness': 700.}, 'best_training': {'total_tardiness': 600.},
               'alias_final': {'root_value_mse_min2': 100.}}
    count = {'final': {'total_tardiness': 680.}, 'best_training': {'total_tardiness': 590.},
             'alias_final': {'root_value_mse_min2': 80.}}
    gate = probe().comparison_gate
    assert gate(control, count, paired_updates=300, safety=True) == 'single_seed_candidate'
    assert gate(control, count, paired_updates=299, safety=True) == 'partial'
    assert gate(control, count, paired_updates=300, safety=False) == 'safety_failed'
    for key, cost in (('final', 701.), ('best_training', 601.)):
        worse = copy.deepcopy(count)
        worse[key]['total_tardiness'] = cost
        assert gate(control, worse, paired_updates=300, safety=True) == 'not_supported'
    count['alias_final']['root_value_mse_min2'] = 100.
    assert gate(control, count, paired_updates=300, safety=True) == 'not_supported'


def test_freshness_race_does_not_reset_finished_budget(tmp_path, monkeypatch):
    module = probe()
    from experiments.critic_probe.runner import atomic_json
    monkeypatch.setattr(module, '__file__', str(tmp_path / 'experiments/probe.py'))
    original_check = module.check_fresh
    old = {'limit_seconds': 3600., 'elapsed_seconds': 25., 'sessions': 1, 'session_start_utc': None}
    inserted = False
    def competing_finish(results, checkpoints, **kwargs):
        nonlocal inserted
        original_check(results, checkpoints, **kwargs)
        if not inserted:
            inserted = True
            atomic_json(results / 'budget.json', old)
    monkeypatch.setattr(module, 'check_fresh', competing_finish)
    with pytest.raises(ValueError, match='Existing probe'):
        module.main(['--device', 'cpu'])
    import json
    results = tmp_path / 'results' / module.RUN
    assert json.loads((results / 'budget.json').read_text()) == old
    assert not (results / 'run.lock').exists()


def test_failure_retains_primary_error_and_checks_real_protected_mutation(tmp_path, monkeypatch):
    module = probe()
    import json
    from experiments.critic_probe.trajectory import sha
    source = tmp_path / 'experiments/probe.py'
    source.parent.mkdir()
    source.write_text('# source fixture', encoding='utf-8')
    tests = tmp_path / 'tests/day/test_count_aware_probe.py'
    tests.parent.mkdir(parents=True)
    tests.write_text('# tests fixture', encoding='utf-8')
    protected = tmp_path / 'protected.txt'
    protected.write_text('before', encoding='utf-8')
    monkeypatch.setattr(module, '__file__', str(source))
    monkeypatch.setattr(module, 'capture_identity', lambda cfg: {
        'protected': {'fixture': sha(protected)}, 'old_artifacts': {}, 'data_hash': 'fixed'})
    def fail_bank(*args):
        protected.write_text('changed', encoding='utf-8')
        raise RuntimeError('injected loading failure')
    monkeypatch.setattr(module, 'load_bank', fail_bank)
    with pytest.raises(RuntimeError, match='loading failure'):
        module.main(['--device', 'cpu'])
    results = tmp_path / 'results' / module.RUN
    summary = json.loads((results / 'summary.json').read_text(encoding='utf-8'))
    assert summary['complete'] is False and summary['safety_verified'] is False
    assert summary['formal_data_modified'] is None
    assert summary['error'] == 'RuntimeError: injected loading failure'
    assert 'changed' in summary['safety_error']
    assert json.loads((results / 'budget.json').read_text())['session_start_utc'] is None
    assert not (results / 'run.lock').exists()


@pytest.mark.parametrize('publication', ['summary', 'stdout'])
def test_closure_publication_error_keeps_primary_error_and_closes_budget(tmp_path, monkeypatch, publication):
    module = probe()
    import json
    source = tmp_path / 'experiments/probe.py'
    source.parent.mkdir()
    source.write_text('# fixture', encoding='utf-8')
    tests = tmp_path / 'tests/day/test_count_aware_probe.py'
    tests.parent.mkdir(parents=True)
    tests.write_text('# fixture tests', encoding='utf-8')
    monkeypatch.setattr(module, '__file__', str(source))
    monkeypatch.setattr(module, 'capture_identity', lambda cfg: {'old_artifacts': {}, 'data_hash': 'fixed'})
    def fail_load(*args):
        raise RuntimeError('original loading failure')
    monkeypatch.setattr(module, 'load_bank', fail_load)
    actual_json = module.atomic_json
    failed = False
    def fail_summary_once(path, obj):
        nonlocal failed
        if path.name == 'summary.json' and not failed and publication == 'summary':
            failed = True
            raise OSError('injected summary publication failure')
        return actual_json(path, obj)
    monkeypatch.setattr(module, 'atomic_json', fail_summary_once)
    import builtins
    actual_print = builtins.print
    def fail_closure_print(*args, **kwargs):
        if publication == 'stdout' and args and 'closure_checks' in str(args[0]):
            raise BrokenPipeError('injected stdout publication failure')
        return actual_print(*args, **kwargs)
    monkeypatch.setattr(module, 'print', fail_closure_print, raising=False)
    with pytest.raises(RuntimeError, match='original loading failure'):
        module.main(['--device', 'cpu'])
    results = tmp_path / 'results' / module.RUN
    summary = json.loads((results / 'summary.json').read_text(encoding='utf-8'))
    assert summary['error'] == 'RuntimeError: original loading failure'
    assert not summary['complete'] and summary['closure_errors']
    assert json.loads((results / 'budget.json').read_text())['session_start_utc'] is None
    assert not (results / 'run.lock').exists()


def test_startup_source_hash_failure_still_attempts_audit_and_closes_clock(tmp_path, monkeypatch):
    module = probe()
    import json
    monkeypatch.setattr(module, '__file__', str(tmp_path / 'experiments/probe.py'))
    audit_calls = []
    monkeypatch.setattr(module, 'capture_identity', lambda cfg: audit_calls.append(1) or {
        'old_artifacts': {}, 'data_hash': 'fixed'})
    def broken_hash(paths):
        raise OSError('injected startup source read failure')
    monkeypatch.setattr(module, 'file_hashes', broken_hash)
    with pytest.raises(OSError, match='startup source read failure'):
        module.main(['--device', 'cpu'])
    results = tmp_path / 'results' / module.RUN
    assert audit_calls
    summary = json.loads((results / 'summary.json').read_text(encoding='utf-8'))
    assert not summary['complete'] and not summary['safety_verified']
    assert summary['error'] == 'OSError: injected startup source read failure'
    assert json.loads((results / 'budget.json').read_text())['session_start_utc'] is None
    assert not (results / 'run.lock').exists()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_real_entrypoint_commits_two_pairs_and_reloads_both_architectures(tmp_path, monkeypatch, device):
    """Real entrypoint/Adam/checkpoints; small smoke budget is fixture-local only."""
    module = probe()
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA not available')
    import json
    from pathlib import Path
    import shutil
    from experiments.critic_probe.runner import load_probe_checkpoint
    root = Path(module.__file__).resolve().parents[1]
    cfg = module.ExperimentConfig.load(root / 'configs/train_day_v2.yaml')
    source = tmp_path / 'experiments/probe.py'
    source.parent.mkdir()
    shutil.copy2(module.__file__, source)
    tests = tmp_path / 'tests/day/test_count_aware_probe.py'
    tests.parent.mkdir(parents=True)
    shutil.copy2(__file__, tests)
    old_results = root / 'results/tiny_overfit_probe_20261006'
    fixture_results = tmp_path / 'results/tiny_overfit_probe_20261006'
    fixture_results.mkdir(parents=True)
    for name in ('tiny_days.json', 'references.json'):
        shutil.copy2(old_results / name, fixture_results / name)
    old_checkpoints = root / 'checkpoints/tiny_overfit_probe_20261006'
    fixture_checkpoints = tmp_path / 'checkpoints/tiny_overfit_probe_20261006'
    fixture_checkpoints.mkdir(parents=True)
    pointer = torch.load(old_checkpoints / 'initial.pt', map_location='cpu', weights_only=False)
    shutil.copy2(old_checkpoints / 'initial.pt', fixture_checkpoints / 'initial.pt')
    shutil.copy2(old_checkpoints / pointer['generation'], fixture_checkpoints / pointer['generation'])
    monkeypatch.setattr(module, '__file__', str(source))
    monkeypatch.setattr(module, 'MAX_PAIRS', 2)
    monkeypatch.setattr(module.ExperimentConfig, 'load', lambda path: cfg)
    monkeypatch.setattr(module, 'capture_identity', lambda cfg: {'old_artifacts': {}, 'data_hash': 'fixed'})
    actual_evaluate = module.evaluate
    monkeypatch.setattr(module, 'evaluate', lambda *args, **kw: actual_evaluate(
        *args, **{**kw, 'samples': min(kw.get('samples', 0), 2)}))
    assert module.main(['--device', device]) == 0
    results = tmp_path / 'results' / module.RUN
    summary = json.loads((results / 'summary.json').read_text(encoding='utf-8'))
    assert summary['complete'] and summary['safety_verified']
    assert summary['paired_updates_completed'] == 2
    metrics = [json.loads(line) for line in (results / 'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    first = next(r for r in metrics if r['event'] == 'paired_ppo_update')['arms']
    assert first['control']['action_hash'] == first['count']['action_hash']
    assert json.loads((results / 'budget.json').read_text())['session_start_utc'] is None
    assert not (results / 'run.lock').exists()
    for name, enabled in (('control', False), ('count', True)):
        state = load_probe_checkpoint(tmp_path / 'checkpoints' / module.RUN / name / 'latest.pt')
        assert state['update'] == 2 and state['enabled'] is enabled
        # Reload the real 128-hidden formal architecture without reusing a live arm.
        day = module.load_bank(fixture_results / 'tiny_days.json', module.BANK_HASH)[0]
        real_schema, _, _ = module.load_feature_schema(cfg.processed_dir / 'normalization.json')
        g = module.build_state_graph(day, module.new_env().reset(day), real_schema, 5, action_time_features=True)
        base = HeteroActorCritic(g.vehicle_x.shape[1], g.task_x.shape[1], 128, 2, 3).to(device)
        model = module.CountAwareActorCritic(base, enabled=enabled)
        model.load_state_dict(state['model_state'], strict=True)
        score = actual_evaluate(model, (day,), real_schema)
        assert score['total_tardiness'] == summary['arms'][name]['final']['days'][0]['total_tardiness']
        assert len(state['model_state']) == 67 and all(torch.isfinite(t).all() for t in state['model_state'].values())
