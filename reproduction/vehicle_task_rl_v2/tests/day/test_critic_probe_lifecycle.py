"""Training and lifecycle contracts for the independently budgeted probe."""
import copy
import numpy as np
import pytest
import torch
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from experiments.critic_probe.core import freeze_for_critic, assert_frozen


def records():
    return [{'instance_id': name, 'scale': scale, 'complete': True,
             'features': torch.ones(count, 16), 'returns': torch.full((count,), -1.),
             'old_values': torch.zeros(count)}
            for name, scale, count in [('a', 60, 2), ('b', 100, 4)]]


def model():
    torch.manual_seed(3)
    return HeteroActorCritic(3, 4, 8, 1)


def test_epoch_changes_only_critic():
    from experiments.critic_probe.runner import fit_critic_epoch
    m = model()
    baseline = freeze_for_critic(m)
    old = copy.deepcopy(m.critic.state_dict())
    opt = torch.optim.Adam(m.critic.parameters(), lr=3e-5)
    report = fit_critic_epoch(m, opt, records(), allowed_fit_ids=('a', 'b'), epoch=1,
                            seed=7, baseline=baseline, should_stop=lambda: False)
    assert report['complete'] and report['optimized_states'] == 6
    assert report['coverage'] == 1 and report['optimizer_steps'] == 1
    assert any(not torch.equal(t, old[n]) for n, t in m.critic.state_dict().items())
    assert_frozen(m, baseline)


def test_epoch_uses_global_not_batch_weights():
    from experiments.critic_probe.runner import fit_critic_epoch
    m = model()
    baseline = freeze_for_critic(m)
    rs = records()
    rs[0]['returns'] = torch.full((2,), -2.)
    rs[1]['returns'] = torch.full((4,), -4.)
    with torch.no_grad():
        prediction = m.critic(torch.ones(1, 16)).item()
    expected = ((prediction + 2) ** 2 + (prediction + 4) ** 2) / 2
    result = fit_critic_epoch(m, torch.optim.Adam(m.critic.parameters(), lr=3e-5), rs,
        allowed_fit_ids=('a', 'b'), epoch=1, seed=3, baseline=baseline, should_stop=lambda: False)
    assert result['loss'] == pytest.approx(expected, rel=1e-6)


def test_epoch_order_is_reproducible():
    from experiments.critic_probe.runner import fit_critic_epoch
    outputs = []
    for _ in range(2):
        m = model()
        b = freeze_for_critic(m)
        outputs.append(fit_critic_epoch(m, torch.optim.Adam(m.critic.parameters(), lr=3e-5), records(),
            allowed_fit_ids=('a', 'b'), epoch=2, seed=11, baseline=b, should_stop=lambda: False))
    assert outputs[0] == outputs[1]


def test_diagnostic_rows_are_rejected_by_fit():
    from experiments.critic_probe.runner import fit_critic_epoch
    m = model()
    with pytest.raises(ValueError, match='fit'):
        fit_critic_epoch(m, torch.optim.Adam(m.critic.parameters()), records(), allowed_fit_ids=('a',),
                         epoch=1, seed=1, baseline=freeze_for_critic(m), should_stop=lambda: False)


@pytest.mark.parametrize('case', ['nan', 'stop'])
def test_nonfinite_or_partial_epoch_is_rolled_back(case):
    from experiments.critic_probe.runner import fit_critic_epoch
    m = model()
    baseline = freeze_for_critic(m)
    old = copy.deepcopy(m.state_dict())
    opt = torch.optim.Adam(m.critic.parameters())
    rs = records()
    if case == 'nan':
        rs[1]['returns'][0] = float('nan')
    with pytest.raises((ValueError, TimeoutError)):
        fit_critic_epoch(m, opt, rs, allowed_fit_ids=('a', 'b'), epoch=1, seed=1,
                         baseline=baseline, should_stop=lambda: case == 'stop')
    assert all(torch.equal(t, old[n]) for n, t in m.state_dict().items())


def test_constant_is_fit_day_balanced():
    from experiments.critic_probe.runner import constant_baseline
    rs = records()
    rs[0]['returns'].fill_(2.)
    rs[1]['returns'].fill_(4.)
    assert constant_baseline(rs) == pytest.approx(3.)


def test_score_is_finite_and_day_balanced():
    from experiments.critic_probe.runner import score_records
    result = score_records(model(), records())
    assert result['days'] == 2 and result['states'] == 6
    assert np.isfinite(result['weighted_mse'])


def test_concurrent_run_is_rejected(tmp_path):
    from vehicle_task_rl.training.day_entrypoint import RunLock
    with RunLock(tmp_path):
        with pytest.raises(RuntimeError, match='active'):
            with RunLock(tmp_path, resume=True):
                pass


def test_resume_budget_never_decreases(tmp_path):
    from experiments.critic_probe.runner import prepare_budget
    from vehicle_task_rl.synthetic.budget import RunBudget
    path = tmp_path / 'budget.json'
    budget = RunBudget(path, 3600)
    budget.state['elapsed_seconds'] = 40
    budget._write()
    with pytest.raises(ValueError, match='rolled back'):
        prepare_budget(path, 3600, resume_elapsed=41)
    assert prepare_budget(path, 3600, resume_elapsed=39).elapsed_seconds() >= 40


@pytest.mark.parametrize('field', ['parent', 'source', 'data', 'split', 'cache'])
def test_resume_rejects_identity_change(field):
    from experiments.critic_probe.runner import require_identity
    identity = {k: 'approved' for k in ('parent', 'source', 'data', 'split', 'cache')}
    changed = {**identity, field: 'modified'}
    with pytest.raises(ValueError, match='identity'):
        require_identity(identity, changed)


def test_terminal_cannot_resume_training():
    from experiments.critic_probe.runner import validate_checkpoint
    with pytest.raises(ValueError, match='terminal'):
        validate_checkpoint({'phase': 'terminal'}, total_days=300, epochs=10)


def test_checkpoint_rejects_invalid_cursor():
    from experiments.critic_probe.runner import validate_checkpoint
    with pytest.raises(ValueError):
        validate_checkpoint({'phase': 'fit', 'collected': [], 'epoch': 11, 'history': []},
                            total_days=300, epochs=10)


def test_rng_roundtrip():
    import random
    from experiments.critic_probe.runner import capture_rng, restore_rng
    state = capture_rng()
    expected = (random.random(), np.random.random(), torch.rand(3))
    restore_rng(state)
    actual = (random.random(), np.random.random(), torch.rand(3))
    assert actual[:2] == expected[:2] and torch.equal(actual[2], expected[2])


def test_entry_rejects_foreign_paths(tmp_path):
    from experiments.critic_warmup_probe import validate_config, FORMAL_CONFIG
    with pytest.raises(ValueError, match='configuration'):
        validate_config({**FORMAL_CONFIG, 'results_dir': '../old_run'}, tmp_path)


def test_formal_config_is_exact():
    from experiments.critic_warmup_probe import FORMAL_CONFIG, validate_config
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    validate_config(FORMAL_CONFIG, root)
    assert FORMAL_CONFIG['limit_seconds'] == 3600 and FORMAL_CONFIG['epochs'] == 10


def test_entry_requires_explicit_resume(tmp_path):
    from experiments.critic_probe.runner import check_fresh
    (tmp_path / 'budget.json').write_text('{}')
    with pytest.raises(ValueError, match='resume'):
        check_fresh(tmp_path, tmp_path)


def test_entry_never_calls_ppo():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    source = (root / 'experiments/critic_warmup_probe.py').read_text(encoding='utf-8')
    assert 'PPOStageTrainer' not in source and '_ppo_update' not in source


def test_data_manifest_uses_original_powershell_order(tmp_path):
    from experiments.critic_probe.runner import data_tree_identity
    import hashlib
    import json
    for name in ('audit.json', '合成后数据审核.md', '合成前数据审核.md', '训练先导审核.md'):
        (tmp_path / name).write_text('fixture', encoding='utf-8')
    rows, digest = data_tree_identity(tmp_path)
    assert [r['path'] for r in rows] == ['合成后数据审核.md', '合成前数据审核.md', '训练先导审核.md', 'audit.json']
    assert digest == hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def _runner_fixture(monkeypatch, root, device='cpu'):
    from types import SimpleNamespace
    import experiments.critic_probe.runner as module
    from experiments.critic_warmup_probe import FORMAL_CONFIG
    config = {**FORMAL_CONFIG, 'project_root': str(root), 'limit_seconds': 1000,
              'results_dir': 'r', 'checkpoints_dir': 'c', 'cache_dir': 'd', 'snapshots_dir': 's'}
    days = [SimpleNamespace(instance_id=f'{n}-{j:03}', n_tasks=n,
                             split=SimpleNamespace(value='train'))
            for n in (60, 80, 100) for j in range(100)]
    parent = SimpleNamespace(normalized_hash=config['parent_config_hash'], checkpoints_dir=root / 'old',
                              processed_dir=root / 'data')
    monkeypatch.setattr(module.ExperimentConfig, 'load', lambda _: parent)
    monkeypatch.setattr(module, 'load_day_instances', lambda *a: days)
    monkeypatch.setattr(module, 'capture_identity', lambda c: {'config': c, 'new_source': {},
                       'old_artifacts': {}, 'data_hash': 'fixture'})
    def load(*args):
        m = model().to(device)
        freeze_for_critic(m)
        return m, None, {'fixture': True}
    monkeypatch.setattr(module, 'load_frozen_parent', load)
    def collect(instance, m, schema, *, seed, should_stop):
        x = torch.tensor([[seed % 5 / 5.] * 16, [.2] * 16])
        with torch.no_grad():
            old = m.critic(x.to(device)).flatten().cpu()
        return {'instance_id': instance.instance_id, 'scale': instance.n_tasks, 'seed': seed,
                'features': x, 'returns': torch.tensor([-1., -.2]), 'old_values': old,
                'complete': True, 'total_tardiness_min': 1791.9045708233343,
                'max_finish_min': 400., 'actor_equal': True}
    monkeypatch.setattr(module, 'collect_day', collect)
    return module, config


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_resume_matches_uninterrupted_fixture(monkeypatch, tmp_path, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    module, config = _runner_fixture(monkeypatch, tmp_path / 'straight', device)
    first = module.ProbeRunner(config, device).run()
    first_state = module.load_probe_checkpoint(tmp_path / 'straight' / config['checkpoints_dir'] / 'latest.pt')
    module, config2 = _runner_fixture(monkeypatch, tmp_path / 'resumed', device)
    real_fit = module.fit_critic_epoch
    def interrupt(*args, **kwargs):
        if kwargs['epoch'] == 6:
            raise RuntimeError('simulated interruption')
        return real_fit(*args, **kwargs)
    monkeypatch.setattr(module, 'fit_critic_epoch', interrupt)
    with pytest.raises(RuntimeError, match='simulated'):
        module.ProbeRunner(config2, device).run()
    path = tmp_path / 'resumed' / config2['checkpoints_dir'] / 'latest.pt'
    interrupted = module.load_probe_checkpoint(path)
    assert interrupted['epoch'] == 5
    budget = module.RunBudget(tmp_path / 'resumed' / config2['results_dir'] / 'budget.json', 1000)
    elapsed = budget.elapsed_seconds()
    monkeypatch.setattr(module, 'fit_critic_epoch', real_fit)
    second = module.ProbeRunner(config2, device, path).run()
    second_state = module.load_probe_checkpoint(path)
    assert first['epochs'] == second['epochs'] == 10
    assert first['history'] == second['history']
    assert second['elapsed_seconds'] >= elapsed
    assert all(torch.equal(t, second_state['model_state'][n]) for n, t in first_state['model_state'].items())
    assert torch.equal(first_state['rng']['torch'], second_state['rng']['torch'])
    assert not (tmp_path / 'resumed' / config2['results_dir'] / 'run.lock').exists()
    with pytest.raises(ValueError, match='terminal'):
        module.ProbeRunner(config2, device, path).run()
    # Explicit final-publication recovery is allowed, but cannot call fitting again.
    (tmp_path / 'resumed' / config2['results_dir'] / 'summary.json').unlink()
    def no_fit(*args, **kwargs):
        raise AssertionError('finish-only attempted fitting')
    monkeypatch.setattr(module, 'fit_critic_epoch', no_fit)
    repaired = module.ProbeRunner(config2, device, path, finish_only=True).run()
    assert repaired['epochs'] == 10 and repaired['budget_closed']
    assert (tmp_path / 'resumed' / config2['results_dir'] / 'summary.json').is_file()


def test_single_atomic_checkpoint_rejects_content_corruption(tmp_path):
    from experiments.critic_probe.runner import save_probe_checkpoint, load_probe_checkpoint
    path = tmp_path / 'latest.pt'
    save_probe_checkpoint(path, {'epoch': 3, 'tensor': torch.ones(3)})
    assert load_probe_checkpoint(path)['epoch'] == 3
    pointer = torch.load(path, map_location='cpu', weights_only=False)
    generation = path.parent / pointer['generation']
    raw = generation.read_bytes()
    generation.write_bytes(raw[:-1] + b'x')
    with pytest.raises(ValueError, match='hash'):
        load_probe_checkpoint(path)


def test_fresh_run_rejects_existing_cache_and_snapshot(tmp_path):
    from experiments.critic_probe.runner import check_fresh
    cache = tmp_path / 'cache'
    cache.mkdir()
    (cache / 'old.pt').write_bytes(b'old')
    with pytest.raises(ValueError, match='existing'):
        check_fresh(tmp_path / 'results', tmp_path / 'checkpoints', cache, tmp_path / 'snapshot')


def test_safety_failure_is_terminal_and_preserves_latest(monkeypatch, tmp_path):
    module, config = _runner_fixture(monkeypatch, tmp_path)
    real_fit = module.fit_critic_epoch
    def fail(*args, **kwargs):
        if kwargs['epoch'] == 2:
            raise ValueError('Frozen actor modified')
        return real_fit(*args, **kwargs)
    monkeypatch.setattr(module, 'fit_critic_epoch', fail)
    with pytest.raises(ValueError, match='Frozen'):
        module.ProbeRunner(config, 'cpu').run()
    path = tmp_path / config['checkpoints_dir'] / 'latest.pt'
    assert module.load_probe_checkpoint(path)['epoch'] == 1
    assert (tmp_path / config['results_dir'] / 'failure.json').is_file()
    with pytest.raises(ValueError, match='failed terminal'):
        module.ProbeRunner(config, 'cpu', path).run()


def test_cuda_real_collector_exact_actor(day_trap_instance):
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from dataclasses import replace
    from vehicle_task_rl.domain import Vehicle
    from vehicle_task_rl.env.scheduling import VehicleTaskEnv
    from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
    from experiments.critic_probe.trajectory import configure_determinism, collect_day
    configure_determinism()
    vehicles = tuple(Vehicle(f'v{i:02}', '叉车', 2, 'p') for i in range(16))
    tasks = tuple(replace(day_trap_instance.tasks[i % 2], task_id=str(i), loaded_travel_min=2.,
                          load_min=1., unload_min=1.) for i in range(100))
    instance = replace(day_trap_instance, vehicles=vehicles, tasks=tasks,
                        initial_empty_min=tuple((0.,) * 100 for _ in vehicles),
                        successor_empty_min=tuple((0.,) * 100 for _ in tasks))
    schema = FeatureSchema(('叉车',), ('transport',), {}, {})
    env = VehicleTaskEnv(0, day_horizon_min=720)
    graph = build_state_graph(instance, env.reset(instance), schema, 5, action_time_features=True)
    m = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], 128, 2,
                         candidate_feature_size=3).to('cuda')
    state = capture_rng_for_test()
    record = collect_day(instance, m, schema, seed=42, should_stop=lambda: False)
    assert record['actor_equal'] and len(record['returns']) == 100
    after = capture_rng_for_test()
    assert torch.equal(state['torch'], after['torch'])
    assert all(torch.equal(a, b) for a, b in zip(state['cuda'], after['cuda']))


def capture_rng_for_test():
    return {'torch': torch.get_rng_state().clone(), 'cuda': [x.clone() for x in torch.cuda.get_rng_state_all()]}


def test_checkpoint_pointer_interruption_preserves_committed_generation(monkeypatch, tmp_path):
    import experiments.critic_probe.runner as module
    path = tmp_path / 'latest.pt'
    module.save_probe_checkpoint(path, {'epoch': 1})
    committed = path.read_bytes()
    real_save = module.save_day_atomic
    def crash(p, record):
        if p.name == 'latest.pt':
            raise RuntimeError('before pointer replacement')
        return real_save(p, record)
    monkeypatch.setattr(module, 'save_day_atomic', crash)
    with pytest.raises(RuntimeError):
        module.save_probe_checkpoint(path, {'epoch': 2})
    assert path.read_bytes() == committed
    assert module.load_probe_checkpoint(path)['epoch'] == 1
    assert len(list(tmp_path.glob('generation-*.pt'))) == 2


def test_resume_rejects_device_change(monkeypatch, tmp_path):
    module, config = _runner_fixture(monkeypatch, tmp_path)
    real_fit = module.fit_critic_epoch
    def stop(*args, **kwargs):
        if kwargs['epoch'] == 2:
            raise RuntimeError('interrupted')
        return real_fit(*args, **kwargs)
    monkeypatch.setattr(module, 'fit_critic_epoch', stop)
    with pytest.raises(RuntimeError):
        module.ProbeRunner(config, 'cpu').run()
    path = tmp_path / config['checkpoints_dir'] / 'latest.pt'
    with pytest.raises(ValueError, match='device changed'):
        module.ProbeRunner(config, 'cuda', path).run()


def test_shutdown_overrun_cannot_pass_closed_budget(monkeypatch, tmp_path):
    module, config = _runner_fixture(monkeypatch, tmp_path)
    real_report = module.write_report
    runner = module.ProbeRunner(config, 'cpu')
    def report(root, summary):
        # Controlled ledger clock crossing during the first report publication.
        if runner.budget.state['session_start_utc'] is not None:
            runner.budget.state['elapsed_seconds'] += runner.budget.limit
        return real_report(root, summary)
    monkeypatch.setattr(module, 'write_report', report)
    result = runner.run()
    assert result['status'] == result['gate']['status'] == 'partial'
    assert result['budget_closed'] and result['elapsed_seconds'] >= config['limit_seconds']
    import json
    closed = json.loads((tmp_path / config['results_dir'] / 'budget.json').read_text())
    saved = json.loads((tmp_path / config['results_dir'] / 'summary.json').read_text())
    assert saved['elapsed_seconds'] == closed['elapsed_seconds']


def test_cpu_collection_preserves_all_cuda_rng(day_trap_instance):
    from vehicle_task_rl.env.scheduling import VehicleTaskEnv
    from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
    from experiments.critic_probe.trajectory import collect_day, configure_determinism
    configure_determinism()
    schema = FeatureSchema(('叉车',), ('transport',), {}, {})
    env = VehicleTaskEnv(0, day_horizon_min=720)
    graph = build_state_graph(day_trap_instance, env.reset(day_trap_instance), schema, 5, action_time_features=True)
    m = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], 8, 1, candidate_feature_size=3)
    state = capture_rng_for_test() if torch.cuda.is_available() else {'torch': torch.get_rng_state(), 'cuda': []}
    collect_day(day_trap_instance, m, schema, seed=55, should_stop=lambda: False)
    after = capture_rng_for_test() if torch.cuda.is_available() else {'torch': torch.get_rng_state(), 'cuda': []}
    assert torch.equal(state['torch'], after['torch'])
    assert all(torch.equal(a, b) for a, b in zip(state['cuda'], after['cuda']))
