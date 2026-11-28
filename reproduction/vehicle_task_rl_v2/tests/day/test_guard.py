from dataclasses import replace

import numpy as np
import pytest

from vehicle_task_rl.env.day_guard import DayCertificate, guard_candidate, make_ect_certificate, replay_remaining
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.baselines import ect_reference


def test_locally_safe_action_cannot_break_remaining_day(day_trap_instance):
    env = VehicleTaskEnv(0, day_horizon_min=720)
    env.reset(day_trap_instance)
    pairs = {tuple(pair) for pair in env.feasible_actions()}
    assert (1, 0) not in pairs
    assert {(0, 0), (1, 1)} <= pairs
    assert make_ect_certificate(day_trap_instance) == DayCertificate(((0,), (1,)))
    assert replay_remaining(day_trap_instance, np.zeros(2), np.full(2, -1), env.day_certificate) == (250., 500.)


@pytest.mark.parametrize('duration, allowed', [(720., True), (720.00000001, False)])
def test_exact_horizon_boundary(day_trap_instance, duration, allowed):
    one = replace(day_trap_instance, tasks=(replace(day_trap_instance.tasks[0], load_min=duration, unload_min=0),),
                  initial_empty_min=((0.,), (0.,)), successor_empty_min=((0.,),))
    cert = DayCertificate(((0,), ()))
    actual = guard_candidate(one, np.zeros(2), np.full(2, -1), cert, (0, 0), horizon_min=720)
    assert (actual is not None) == allowed


def test_original_ect_and_arbitrary_safe_trajectory_keep_witness_head(day_trap_instance):
    env = VehicleTaskEnv(0, day_horizon_min=720)
    env.reset(day_trap_instance)
    for pair in ect_reference(day_trap_instance).assignments:
        assert any(tuple(action) == pair for action in env.feasible_actions())
        env.step(next(i for i, action in enumerate(env.feasible_actions()) if tuple(action) == pair))
    assert not env.remaining_mask.any()
    assert env.completion_min.max() <= 720
    env.reset(day_trap_instance)
    while env.remaining_mask.any():
        heads = [(v, q[0]) for v, q in enumerate(env.day_certificate.vehicle_orders) if q]
        allowed = {tuple(x) for x in env.feasible_actions()}
        assert heads and set(heads) <= allowed
        env.step(len(env.feasible_actions()) - 1)
    assert env.day_certificate == DayCertificate(((), ()))


def test_cross_vehicle_and_middle_removal_are_pure(day_trap_instance):
    tasks = tuple(replace(day_trap_instance.tasks[0], task_id=str(i), load_min=10, unload_min=10) for i in range(3))
    day = replace(day_trap_instance, tasks=tasks, initial_empty_min=((0.,) * 3,) * 2,
                  successor_empty_min=((0.,) * 3,) * 3)
    cert = DayCertificate(((0, 1, 2), ()))
    available = np.zeros(2)
    last = np.full(2, -1)
    for index, expected in [(0, (1, 2)), (1, (0, 2)), (2, (0, 1))]:
        changed = guard_candidate(day, available, last, cert, (1, index), horizon_min=720)
        assert changed == DayCertificate((expected, ()))
        assert cert == DayCertificate(((0, 1, 2), ()))
        assert available.tolist() == [0., 0.] and last.tolist() == [-1, -1]


def test_duplicate_certificate_and_nonfinite_state_rejected(day_trap_instance):
    with pytest.raises(ValueError, match='certificate'):
        replay_remaining(day_trap_instance, np.zeros(2), np.full(2, -1), DayCertificate(((0,), (0, 1))))
    with pytest.raises(ValueError, match='finite'):
        guard_candidate(day_trap_instance, np.array([np.nan, 0]), np.full(2, -1),
                        DayCertificate(((0,), (1,))), (0, 0), horizon_min=720)


def test_action_cache_is_readonly_and_invalidated(day_trap_instance):
    env = VehicleTaskEnv(0, day_horizon_min=720)
    old = env.reset(day_trap_instance)
    assert not old.allowed_action_pairs.flags.writeable
    old_pairs = old.allowed_action_pairs.copy()
    env.step(0)
    np.testing.assert_array_equal(old.allowed_action_pairs, old_pairs)
    assert len(env.feasible_actions()) < len(old_pairs)
    env.reset(day_trap_instance)
    np.testing.assert_array_equal(env.feasible_actions(), old_pairs)
