"""Behavioral contracts for readonly continuation/regret diagnostics."""
import importlib
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from vehicle_task_rl.domain import DailyInstance, DatasetSplit, Task, Vehicle
from vehicle_task_rl.graph.state_graph import FeatureSchema, build_state_graph
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from experiments.tiny_overfit_probe_20261006 import new_env
from experiments.single_case_probe_20261006 import load_bank, BANK_HASH


def probe():
    return importlib.import_module('experiments.decision_probe_20261008')


def day():
    # Two ten-minute jobs due at minute ten: parallel is 0, serial is 10.
    tasks=tuple(Task(str(i), str(i), 'transport', '货车', 8,
                     0, 0, 0, 0, 5, 0, 5, 10) for i in range(2))
    return DailyInstance('two', DatasetSplit.TRAIN,
        (Vehicle('a','货车',8,'a'),Vehicle('b','货车',8,'b')),
        tasks, ((0.,0.),(0.,0.)), ((0.,0.),(0.,0.)), 540.)


def test_exact_continuation_distinguishes_serial_and_parallel_after_prefix():
    # Resetting clocks or forgetting route prefixes would report both as zero.
    oracle=probe().ContinuationOracle(day())
    row=oracle.solve(((0,0),))
    assert row['minimum_total_tardiness']==0
    assert row['action_costs']=={(0,1):10.,(1,1):0.}
    terminal=oracle.solve(((0,0),(0,1)))
    assert terminal['minimum_total_tardiness']==10 and terminal['action_costs']=={}


def test_interleaving_routes_does_not_change_oracle_and_invalid_prefix_rejected():
    oracle=probe().ContinuationOracle(day())
    assert oracle.solve(((0,0),(1,1)))==oracle.solve(((1,1),(0,0)))
    for prefix in (((0,0),(1,0)),((2,0),),((0,2),)):
        with pytest.raises(ValueError): oracle.solve(prefix)


def test_deadline_and_unproved_horizon_cannot_return_exact_answers():
    with pytest.raises(TimeoutError):
        probe().ContinuationOracle(day(),should_stop=lambda:True).solve(())
    large=replace(day(),tasks=tuple(replace(t,load_min=400,unload_min=400) for t in day().tasks))
    with pytest.raises(ValueError): probe().ContinuationOracle(large)


def test_greedy_trace_regrets_telescope_and_weights_stay_unchanged():
    # Zero policy logits choose vehicle0 twice, costing ten rather than zero.
    d=day(); schema=FeatureSchema(('货车',),('transport',),{}, {})
    g=build_state_graph(d,new_env().reset(d),schema,5,action_time_features=True)
    model=HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],8,1,3)
    for parameter in model.parameters(): parameter.data.zero_()
    before={k:v.clone() for k,v in model.state_dict().items()}
    row=probe().trace_greedy(model,d,schema)
    assert row['greedy_total_tardiness']==10 and row['exact_total_tardiness']==0
    assert row['regret_sum']==10 and row['first_positive_regret_step']==2
    assert [s['regret_min'] for s in row['steps']]==[0.,10.]
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_policy_value_samples_target_current_policy_not_optimal_value():
    d=day(); schema=FeatureSchema(('货车',),('transport',),{}, {})
    g=build_state_graph(d,new_env().reset(d),schema,5,action_time_features=True)
    model=HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],8,1,3)
    for parameter in model.parameters(): parameter.data.zero_()
    torch.manual_seed(717); random_before=torch.random.get_rng_state().clone()
    row=probe().sample_policy_remaining(model,d,schema,(),samples=256,seed=711)
    # Uniform policy serializes with probability .5, expectation is 5, not 0.
    assert row['sample_count']==256 and 3<row['mean_min']<7
    assert row['standard_error_min']>0 and row['exact'] is False
    assert torch.equal(random_before,torch.random.get_rng_state())
    for samples in (0,1):
        with pytest.raises(ValueError):
            probe().sample_policy_remaining(model,d,schema,(),samples=samples,seed=711)


def test_all_frozen_root_oracles_match_independent_reference_costs():
    # Wrong original truck indices or remapped travel matrices break these values.
    root=Path(__file__).resolve().parents[2]
    bank=load_bank(root/'results/tiny_overfit_probe_20261006/tiny_days.json',BANK_HASH)
    assert [probe().ContinuationOracle(d).solve(())['minimum_total_tardiness']
            for d in bank]==[31.,34.,72.,79.,167.,159.]


def test_forced_action_samples_measure_policy_cost_and_real_gae_not_oracle_cost():
    d=day(); schema=FeatureSchema(('货车',),('transport',),{}, {})
    g=build_state_graph(d,new_env().reset(d),schema,5,action_time_features=True)
    model=HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],8,1,3)
    for parameter in model.parameters(): parameter.data.zero_()
    serial=probe().sample_policy_remaining(model,d,schema,((0,0),),
        samples=8,seed=711,first_action=(0,1))
    parallel=probe().sample_policy_remaining(model,d,schema,((0,0),),
        samples=8,seed=711,first_action=(1,1))
    assert serial['mean_min']==serial['gae_cost_to_go_mean_min']==10
    assert parallel['mean_min']==parallel['gae_cost_to_go_mean_min']==0
    assert serial['standard_error_min']==parallel['standard_error_min']==0
    with pytest.raises(ValueError):
        probe().sample_policy_remaining(model,d,schema,((0,0),),
            samples=8,seed=711,first_action=(0,0))


def test_sampling_deadline_cannot_return_partial_estimate_or_change_mode():
    d=day(); schema=FeatureSchema(('货车',),('transport',),{}, {})
    g=build_state_graph(d,new_env().reset(d),schema,5,action_time_features=True)
    model=HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],8,1,3)
    model.train(); before=torch.random.get_rng_state().clone()
    with pytest.raises(TimeoutError):
        probe().sample_policy_remaining(model,d,schema,(),samples=8,seed=717,
                                        should_stop=lambda:True)
    assert model.training and torch.equal(before,torch.random.get_rng_state())


def test_gae_target_exposes_next_state_value_bias_instead_of_copying_mc():
    # With lambda=.95, a biased next-state cost of 100 contributes five minutes.
    # The true first-step tardiness is zero and the random last step costs 0/10.
    from experiments.critic_probe.trajectory import REWARD_SCALE
    d=day(); schema=FeatureSchema(('货车',),('transport',),{}, {})
    g=build_state_graph(d,new_env().reset(d),schema,5,action_time_features=True)
    model=HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],8,1,3)
    for parameter in model.parameters(): parameter.data.zero_()
    model.critic[-1].bias.data.fill_(-100/REWARD_SCALE)
    row=probe().sample_policy_remaining(model,d,schema,(),samples=64,seed=711,
                                        first_action=(0,0))
    assert row['gae_cost_to_go_mean_min']==pytest.approx(.95*row['mean_min']+5,abs=1e-5)
    assert row['gae_cost_to_go_mean_min']>row['mean_min']


def test_case_diagnosis_attaches_policy_estimates_and_conditional_error_signals():
    # The wrong final greedy action must retain both its true cost and the
    # alternative's cost; attaching just an optimal-value critic target fails.
    d=day(); schema=FeatureSchema(('货车',),('transport',),{}, {})
    g=build_state_graph(d,new_env().reset(d),schema,5,action_time_features=True)
    model=HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],8,1,3)
    for parameter in model.parameters(): parameter.data.zero_()
    before={k:v.clone() for k,v in model.state_dict().items()}
    row=probe().diagnose_case(model,d,schema,samples=16,seed=711)
    assert row['regret_sum']==10
    assert all(s['policy_remaining']['sample_count']==16 for s in row['steps'])
    assert 'conditional_policy' not in row['steps'][0]['actions'][0]
    actions={tuple(a['action']):a for a in row['steps'][1]['actions']}
    assert actions[(0,1)]['conditional_policy']['mean_min']==10
    assert actions[(1,1)]['conditional_policy']['mean_min']==0
    assert actions[(0,1)]['conditional_policy']['gae_cost_to_go_mean_min']==10
    assert row['policy_expectation_exact'] is False
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA RNG preservation requires CUDA')
def test_cpu_sampling_does_not_reseed_an_unrelated_cuda_generator():
    d=day(); schema=FeatureSchema(('货车',),('transport',),{}, {})
    g=build_state_graph(d,new_env().reset(d),schema,5,action_time_features=True)
    model=HeteroActorCritic(g.vehicle_x.shape[1],g.task_x.shape[1],8,1,3)
    before=torch.cuda.get_rng_state(0).clone()
    probe().sample_policy_remaining(model,d,schema,(),samples=2,seed=711)
    assert torch.equal(before,torch.cuda.get_rng_state(0))
