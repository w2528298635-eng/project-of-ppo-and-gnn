"""Behavioral contracts for the bounded signal factorial kernel (CPU only)."""
import copy
import importlib
import importlib.util
import random
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from experiments.tiny_overfit_probe_20261006 import new_env
from vehicle_task_rl.algorithms.ppo import PPO, RolloutBuffer
from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic


def kernel():
    name = 'experiments.ppo_signal_kernel_20261009'
    assert importlib.util.find_spec(name) is not None, 'signal kernel API is missing'
    module = importlib.import_module(name)
    for symbol in ('finish_relative', 'install_critic_isolation', 'SignalPPO'):
        assert hasattr(module, symbol), f'signal kernel API {symbol} is missing'
    return module


def day(name='a', n=2):
    tasks = tuple(Task(str(i), str(i), 'transport', '货车', 8,
                       0, 0, 0, 0, 5, 0, 5, 10) for i in range(n))
    return DailyInstance(name, DatasetSplit.TRAIN,
                         (Vehicle('a', '货车', 8, 'a'), Vehicle('b', '货车', 8, 'b')),
                         tasks, ((0.,) * n,) * 2, ((0.,) * n,) * n, 540.)


def fixture(n=2):
    torch.set_num_threads(1)
    d = day(n=n)
    schema = FeatureSchema(('货车',), ('transport',), {}, {})
    graph = build_state_graph(d, new_env().reset(d), schema, 5, action_time_features=True)
    torch.manual_seed(714)
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], 8, 1, 3)
    return model, schema, graph


def collect(model, schema, groups=(('a', (-1., -2., -3., -4.)),), n=2):
    buffer = RolloutBuffer()
    for name, totals in groups:
        d = day(name, n)
        for total in totals:
            env = new_env()
            observation = env.reset(d)
            for step in range(n):
                graph = build_state_graph(d, observation, schema, 5, action_time_features=True)
                with torch.no_grad():
                    out = model.act(graph)
                next_obs, _, done, _ = env.step(out.action_index)
                # Reward is independently hand-set, with nonterminal rewards too.
                reward = total / n
                buffer.add(d, observation, out.action_pair, float(out.log_prob),
                           float(out.value), reward, done, graph=graph)
                observation = next_obs
    return buffer


def test_relative_one_step_literal_leave_one_out():
    # Wrong baseline divisor or advantage sign breaks these hand-derived values.
    model, schema, _ = fixture(n=1)
    buffer = collect(model, schema, n=1)
    kernel().finish_relative(buffer)
    np.testing.assert_allclose(buffer.advantages, [2., 2/3, -2/3, -2.], atol=1e-14)
    np.testing.assert_array_equal(buffer.returns, [-1., -2., -3., -4.])


def test_relative_multiday_is_grouped_by_day_and_keeps_reward_to_go():
    # Mixing distinct days or broadcasting total reward as critic target fails.
    model, schema, _ = fixture()
    buffer = collect(model, schema, (('a', (-1., -2., -3., -4.)),
                                    ('b', (-10., -20., -30., -40.))))
    kernel().finish_relative(buffer)
    np.testing.assert_allclose(buffer.advantages,
                               [2, 2, 2/3, 2/3, -2/3, -2/3, -2, -2,
                                20, 20, 20/3, 20/3, -20/3, -20/3, -20, -20])
    np.testing.assert_allclose(buffer.returns,
                               [-1, -.5, -2, -1, -3, -1.5, -4, -2,
                                -10, -5, -20, -10, -30, -15, -40, -20])
    # Relative advantages are intentionally not MC residuals.
    assert not np.allclose(buffer.advantages,
                           buffer.returns - [e.old_value for e in buffer.entries])


def test_relative_reports_zero_spread_without_changing_day_group_targets():
    # Ignoring constant-reward days would conceal a zero actor signal treatment.
    model, schema, _ = fixture(n=1)
    buffer = collect(model, schema, (('a', (-2., -2., -2., -2.)),
                                    ('b', (-1., -2., -3., -4.))), n=1)
    stats = kernel().finish_relative(buffer)
    assert isinstance(stats, dict), 'relative day spread diagnostics are missing'
    assert stats['relative_day_groups'] == 2
    assert stats['relative_zero_spread_groups'] == 1
    assert stats['relative_reward_std_mean'] == pytest.approx(np.sqrt(1.25) / 2)
    np.testing.assert_array_equal(buffer.advantages[:4], [0., 0., 0., 0.])
    assert all(np.isfinite(value) for value in stats.values())


@pytest.mark.parametrize('change', ['empty', 'partial', 'early_done', 'missing_group',
                                   'unequal_group', 'day_switch', 'wrong_state',
                                   'nonfinite_reward', 'nonfinite_value', 'nonfinite_logprob'])
def test_relative_rejects_invalid_trajectories_without_mutation(change):
    model, schema, _ = fixture()
    buffer = collect(model, schema)
    if change == 'empty': buffer.entries = []
    elif change == 'partial': buffer.entries = buffer.entries[:-1]
    elif change == 'early_done': buffer.entries[0] = replace(buffer.entries[0], done=True)
    elif change == 'missing_group': buffer.entries = buffer.entries[:-2]
    elif change == 'unequal_group': buffer.entries += collect(model, schema, (('b', (-1., -2., -3.)),)).entries
    elif change == 'day_switch': buffer.entries[1] = replace(buffer.entries[1], instance=day('b'))
    elif change == 'wrong_state': buffer.entries[1] = replace(buffer.entries[1], observation=buffer.entries[0].observation)
    else:
        field = {'nonfinite_reward': 'reward', 'nonfinite_value': 'old_value',
                 'nonfinite_logprob': 'old_log_prob'}[change]
        buffer.entries[0] = replace(buffer.entries[0], **{field: float('nan')})
    buffer.advantages = np.array([123.])
    buffer.returns = np.array([456.])
    with pytest.raises((ValueError, FloatingPointError)):
        kernel().finish_relative(buffer)
    np.testing.assert_array_equal(buffer.advantages, [123.])
    np.testing.assert_array_equal(buffer.returns, [456.])


def test_critic_isolation_preserves_forward_keys_and_actor_gradients():
    # Detaching the whole encoding would remove actor gradients; rebuilding changes keys.
    original, _, graph = fixture()
    isolated = copy.deepcopy(original)
    keys = list(isolated.state_dict())
    rng = torch.random.get_rng_state().clone()
    handle = kernel().install_critic_isolation(isolated)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert list(isolated.state_dict()) == keys
    a, v = original(graph)
    b, w = isolated(graph)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(v, w, atol=0, rtol=0)
    Categorical(logits=a).log_prob(torch.tensor(0)).backward()
    Categorical(logits=b).log_prob(torch.tensor(0)).backward()
    shared = lambda name: not name.startswith(('actor.', 'edge_encoder.', 'critic.'))
    for (name, p), (_, q) in zip(original.named_parameters(), isolated.named_parameters()):
        if shared(name):
            assert p.grad is not None and q.grad is not None
            torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
    original.zero_grad(set_to_none=True)
    isolated.zero_grad(set_to_none=True)
    original(graph)[1].square().backward()
    isolated(graph)[1].square().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for name, p in original.named_parameters() if shared(name))
    assert all(p.grad is None for name, p in isolated.named_parameters() if shared(name))
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in isolated.critic.parameters())
    handle.remove()


def assert_state_equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a: assert_state_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b): assert_state_equal(x, y)
    else: assert a == b


@pytest.mark.parametrize('mode', ['normal', 'kl_reject', 'kl_after_step', 'stopped', 'isolated'])
def test_signal_diagnostics_preserve_exact_original_ppo_update(mode):
    # Any extra RNG draw, gradient accumulation, loss/clip/KL alteration breaks parity.
    base, schema, _ = fixture()
    buffer = collect(base, schema)
    buffer.finish(1., 1.)
    if mode == 'kl_reject':
        buffer.entries = [replace(e, old_log_prob=e.old_log_prob + 2.) for e in buffer.entries]
    left, right = copy.deepcopy(base), copy.deepcopy(base)
    if mode == 'isolated':
        kernel().install_critic_isolation(left)
        kernel().install_critic_isolation(right)
    lr = .05 if mode == 'kl_after_step' else 3e-5
    opt_left, opt_right = torch.optim.Adam(left.parameters(), lr=lr), torch.optim.Adam(right.parameters(), lr=lr)
    for p in left.parameters(): p.grad = torch.full_like(p, .123)
    for p in right.parameters(): p.grad = torch.full_like(p, .123)
    config = dict(epochs=4, minibatch_size=3, target_kl=.02,
                  full_buffer_diagnostics=True, max_grad_norm=.5)
    if mode == 'stopped': config['should_stop'] = lambda: True
    before_entries = list(buffer.entries)
    before_adv, before_ret = buffer.advantages.copy(), buffer.returns.copy()
    torch.manual_seed(218)
    start = torch.random.get_rng_state().clone()
    py_rng, np_rng = random.getstate(), np.random.get_state()
    old_stats = PPO(left, opt_left, schema, **config).update(buffer)
    old_rng = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(start)
    stats = kernel().SignalPPO(right, opt_right, schema, **config).update(buffer)
    assert torch.equal(old_rng, torch.random.get_rng_state())
    assert random.getstate() == py_rng
    now_np = np.random.get_state()
    assert now_np[0] == np_rng[0] and now_np[2:] == np_rng[2:]
    np.testing.assert_array_equal(now_np[1], np_rng[1])
    assert_state_equal(left.state_dict(), right.state_dict())
    assert_state_equal(opt_left.state_dict(), opt_right.state_dict())
    for p, q in zip(left.parameters(), right.parameters()):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None: torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
    assert {key: stats[key] for key in old_stats} == old_stats
    assert buffer.entries == before_entries
    np.testing.assert_array_equal(buffer.advantages, before_adv)
    np.testing.assert_array_equal(buffer.returns, before_ret)
    expected_audits = float(mode not in ('kl_reject', 'stopped'))
    assert stats['signal_audit_minibatches'] == expected_audits
    assert all(np.isfinite(value) for value in stats.values())
    if expected_audits:
        assert stats['actor_shared_grad_norm'] > 0
        assert stats['critic_head_grad_norm'] > 0
        assert stats['combined_grad_norm'] > .5
        assert stats['global_clip_scale'] == min(1., .5 / (stats['combined_grad_norm'] + 1e-6))
        assert -1.000001 <= stats['shared_grad_cosine'] <= 1.000001
        if mode == 'isolated':
            assert stats['value_shared_grad_norm'] == stats['shared_grad_cosine'] == 0
        else: assert stats['value_shared_grad_norm'] > 0
    if mode == 'kl_after_step':
        assert stats['kl_early_stop'] == 1 and stats['optimization_coverage'] < 1


def test_audit_zero_value_coefficient_has_zero_value_norm_and_cosine():
    model, schema, _ = fixture()
    buffer = collect(model, schema)
    buffer.finish(1., 1.)
    stats = kernel().SignalPPO(model, torch.optim.Adam(model.parameters(), lr=3e-5),
                               schema, epochs=1, minibatch_size=8,
                               value_coefficient=0., full_buffer_diagnostics=True).update(buffer)
    assert stats['signal_audit_minibatches'] == 1
    assert stats['value_shared_grad_norm'] == stats['critic_head_grad_norm'] == stats['shared_grad_cosine'] == 0
    assert stats['actor_shared_grad_norm'] > 0
    assert stats['optimized_transitions'] == stats['unique_optimized_transitions'] == 8
    assert stats['optimization_coverage'] == 1


def test_gradient_audit_matches_independent_backwards_and_preserves_pending_gradients():
    # Wrong coefficient, missing entropy, wrong parameter set, or accumulating .grad fails.
    model, schema, graph = fixture()
    actor_model, value_model = copy.deepcopy(model), copy.deepcopy(model)
    logits, _ = actor_model(graph)
    dist = Categorical(logits=logits)
    (-.7 * dist.log_prob(torch.tensor(1)) - .13 * dist.entropy()).backward()
    _, value = value_model(graph)
    (.3 * (value - 2.).square()).backward()
    def shared_vector(m):
        return torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten()
                          for name, p in m.named_parameters()
                          if not name.startswith(('actor.', 'edge_encoder.', 'critic.'))])
    actor, critic_shared = shared_vector(actor_model), shared_vector(value_model)
    critic_head = torch.cat([p.grad.flatten() for p in value_model.critic.parameters()])
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    for p in model.parameters(): p.grad = torch.full_like(p, .123)
    before = [p.grad.clone() for p in model.parameters()]
    rng = torch.random.get_rng_state().clone()
    logits, value = model(graph)
    dist = Categorical(logits=logits)
    ppo = kernel().SignalPPO(model, optimizer, schema, entropy_coefficient=.13, value_coefficient=.3)
    stats = ppo._signal_gradients(-.7 * dist.log_prob(torch.tensor(1)),
                                 dist.entropy(), (value - 2.).square())
    assert stats['actor_shared_grad_norm'] == pytest.approx(float(actor.norm()), rel=1e-6)
    assert stats['value_shared_grad_norm'] == pytest.approx(float(critic_shared.norm()), rel=1e-6)
    assert stats['critic_head_grad_norm'] == pytest.approx(float(critic_head.norm()), rel=1e-6)
    expected_cosine = float(torch.dot(actor, critic_shared) / (actor.norm() * critic_shared.norm()))
    assert stats['shared_grad_cosine'] == pytest.approx(expected_cosine, abs=1e-6)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert optimizer.state == {}
    for pending, p in zip(before, model.parameters()):
        torch.testing.assert_close(pending, p.grad, atol=0, rtol=0)
