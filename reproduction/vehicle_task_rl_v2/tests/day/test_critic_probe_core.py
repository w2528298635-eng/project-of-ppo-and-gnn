"""Hand-derived contracts for the separately authorized critic-only probe."""
from types import SimpleNamespace

import numpy as np
import pytest


def test_split_is_stratified_disjoint_and_stable():
    from experiments.critic_probe.core import split_training_days
    days = [SimpleNamespace(instance_id=f'train-{n}-{j:03}', n_tasks=n,
                            split=SimpleNamespace(value='train'))
            for n in (60, 80, 100) for j in range(100)]
    a = split_training_days(days)
    assert a == split_training_days(list(reversed(days)))
    assert len(a['fit']) == 240 and len(a['diagnostic']) == 60
    assert set(a['fit']).isdisjoint(a['diagnostic'])
    for n in (60, 80, 100):
        assert sum(x.startswith(f'train-{n}-') for x in a['fit']) == 80
        assert sum(x.startswith(f'train-{n}-') for x in a['diagnostic']) == 20
    assert set(a['fit'] + a['diagnostic']) == {x.instance_id for x in days}


@pytest.mark.parametrize('kind', ['foreign', 'duplicate', 'missing'])
def test_split_rejects_nonformal_training_pools(kind):
    from experiments.critic_probe.core import split_training_days
    days = [SimpleNamespace(instance_id=f'train-{n}-{j:03}', n_tasks=n,
                            split=SimpleNamespace(value='train'))
            for n in (60, 80, 100) for j in range(100)]
    if kind == 'foreign':
        days[0].split.value = 'test'
    elif kind == 'duplicate':
        days[0].instance_id = days[1].instance_id
    else:
        days.pop()
    with pytest.raises(ValueError):
        split_training_days(days)


def test_mc_returns_keep_day_boundaries():
    from experiments.critic_probe.core import monte_carlo_returns
    np.testing.assert_array_equal(
        monte_carlo_returns(np.array([-1., -2., -3.]), np.array([False, True, True])),
        np.array([-3., -2., -3.]))


@pytest.mark.parametrize('rewards,dones', [([np.nan], [True]), ([-1], [False]), ([], [])])
def test_mc_returns_rejects_invalid_or_incomplete_trajectory(rewards, dones):
    from experiments.critic_probe.core import monte_carlo_returns
    with pytest.raises(ValueError):
        monte_carlo_returns(np.array(rewards), np.array(dones))


def test_fixed_weights_equalize_unequal_days():
    from experiments.critic_probe.core import day_weights
    np.testing.assert_array_equal(day_weights(['a', 'a', 'b', 'b', 'b', 'b']),
                                  [1.5, 1.5, .75, .75, .75, .75])


def test_metrics_are_day_balanced_not_state_balanced():
    from experiments.critic_probe.core import evaluate_values
    m = evaluate_values([0., 2., 0., 2., 4., 6.], [1., 3., 2., 4., 6., 8.],
                        ['a', 'a', 'b', 'b', 'b', 'b'], [60, 60, 100, 100, 100, 100])
    assert m['weighted_mse'] == pytest.approx(2.5)
    assert m['bias'] == pytest.approx(1.5)
    assert m['per_scale']['60']['weighted_mse'] == pytest.approx(1.)
    assert m['per_scale']['100']['weighted_mse'] == pytest.approx(4.)
    assert m['days'] == 2 and m['states'] == 6


def test_metrics_rejects_nonfinite_values():
    from experiments.critic_probe.core import evaluate_values
    with pytest.raises(ValueError):
        evaluate_values([1.], [float('inf')], ['a'], [60])


def metric(mse, ev=.5, var=1.):
    return {'weighted_mse': mse, 'weighted_explained_variance': ev, 'target_variance': var,
            'per_scale': {str(n): {'weighted_mse': mse, 'target_variance': var}
                          for n in (60, 80, 100)}}


def test_gate_requires_both_baselines_and_all_scales():
    from experiments.critic_probe.core import evaluate_gate
    old, constant, after = metric(2.), metric(1.), metric(.9)
    assert evaluate_gate(old, after, constant, safety_ok=True, complete=True)['status'] == 'passed'
    after['per_scale']['60']['weighted_mse'] = 1.01
    assert evaluate_gate(old, after, constant, safety_ok=True, complete=True)['status'] == 'failed'


@pytest.mark.parametrize('case,expected', [('partial', 'partial'), ('unsafe', 'failed'),
                                         ('zero', 'inconclusive'), ('ev', 'failed')])
def test_gate_cannot_pass_incomplete_unsafe_or_degenerate_data(case, expected):
    from experiments.critic_probe.core import evaluate_gate
    a = metric(.8, ev=0. if case == 'ev' else .5, var=0. if case == 'zero' else 1.)
    assert evaluate_gate(metric(2.), a, metric(1.), safety_ok=case != 'unsafe',
                         complete=case != 'partial')['status'] == expected


def test_only_critic_requires_grad():
    import torch
    from vehicle_task_rl.models.actor_critic import HeteroActorCritic
    from experiments.critic_probe.core import freeze_for_critic, assert_frozen
    model = HeteroActorCritic(3, 4, 8, 1)
    baseline = freeze_for_critic(model)
    assert all(p.requires_grad == name.startswith('critic.') for name, p in model.named_parameters())
    model.critic(torch.ones(1, 16)).sum().backward()
    assert all(p.grad is None for name, p in model.named_parameters() if not name.startswith('critic.'))
    assert_frozen(model, baseline)
    with torch.no_grad():
        next(model.actor.parameters()).add_(1.)
    with pytest.raises(ValueError, match='Frozen'):
        assert_frozen(model, baseline)


def test_complete_day_return_reconciles(day_trap_instance):
    import torch
    from vehicle_task_rl.models.actor_critic import HeteroActorCritic
    from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
    from vehicle_task_rl.env.scheduling import VehicleTaskEnv
    from experiments.critic_probe.trajectory import collect_day, REWARD_SCALE
    schema = FeatureSchema(('叉车',), ('transport',), {}, {})
    env = VehicleTaskEnv(0, day_horizon_min=720)
    graph = build_state_graph(day_trap_instance, env.reset(day_trap_instance), schema, 5,
                              action_time_features=True)
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], 8, 1,
                             candidate_feature_size=3)
    before = torch.get_rng_state().clone()
    record = collect_day(day_trap_instance, model, schema, seed=42, should_stop=lambda: False)
    assert torch.equal(before, torch.get_rng_state())
    assert len(record['returns']) == 2 and record['max_finish_min'] <= 720
    assert record['returns'][0].item() == pytest.approx(-record['total_tardiness_min'] / REWARD_SCALE)
    assert torch.allclose(model.critic(record['features']).flatten(), record['old_values'], atol=1e-6, rtol=0)
    assert record['actor_equal']


def test_partial_day_is_not_committed(day_trap_instance, tmp_path):
    from experiments.critic_probe.trajectory import collect_day
    with pytest.raises(TimeoutError):
        collect_day(day_trap_instance, None, None, seed=42, should_stop=lambda: True)
    assert not list(tmp_path.iterdir())


def test_day_cache_rejects_tampering(tmp_path):
    import torch
    from experiments.critic_probe.trajectory import save_day_atomic, load_day_verified
    path = tmp_path / 'day.pt'
    digest = save_day_atomic(path, {'features': torch.ones(1, 3), 'instance_id': 'a'})
    assert load_day_verified(path, digest)['instance_id'] == 'a'
    path.write_bytes(b'broken')
    with pytest.raises(ValueError, match='hash'):
        load_day_verified(path, digest)


def test_parent_identity_rejects_tampering(tmp_path):
    from experiments.critic_probe.trajectory import load_frozen_parent
    path = tmp_path / 'parent.pt'
    path.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='hash'):
        load_frozen_parent(None, path, 'approved', 'cpu')
