"""Exact tiny-day continuation values, strictly for representation labels.

No heuristic certificate, policy, or model enters this exhaustive recursion.
The size cap deliberately prevents it being used as a production solver.
"""

from functools import lru_cache
import math

import numpy as np

from vehicle_task_rl.domain import DailyInstance
from vehicle_task_rl.env.scheduling import SchedulingObservation


class TinyExactOracle:
    def __init__(self, day: DailyInstance):
        if not 1 <= day.n_tasks <= 8:
            raise ValueError("exact oracle is restricted to tiny 1–8 task days")
        self.day = day
        self.vehicles = tuple(index for index, vehicle in enumerate(day.vehicles)
                              if any(vehicle.category == task.required_category and
                                     vehicle.tonnage >= task.minimum_tonnage
                                     for task in day.tasks))
        if not self.vehicles or len(self.vehicles) > 4:
            raise ValueError("tiny oracle supports at most four relevant vehicles")
        for task in day.tasks:
            if not any(day.vehicles[v].category == task.required_category and
                       day.vehicles[v].tonnage >= task.minimum_tonnage
                       for v in self.vehicles):
                raise ValueError("tiny task has no compatible vehicle")
        max_empty = max(max(max(row) for row in day.initial_empty_min),
                        max(max(row) for row in day.successor_empty_min))
        bound = day.n_tasks * (max(task.processing_min for task in day.tasks) + max_empty)
        if not math.isfinite(bound) or bound > 720:
            raise ValueError("tiny day has no conservative 720 bound")
        self.visited_states = 0

    def _state(self, observation: SchedulingObservation):
        if observation.allowed_action_pairs is not None:
            raise ValueError("tiny exact oracle forbids a heuristic certificate mask")
        if (len(observation.remaining_mask) != self.day.n_tasks or
                len(observation.vehicle_available) != len(self.day.vehicles) or
                len(observation.vehicle_last_task) != len(self.day.vehicles)):
            raise ValueError("observation dimensions differ from tiny day")
        remaining = sum(1 << task for task, keep in enumerate(observation.remaining_mask)
                        if keep)
        available = tuple(float(observation.vehicle_available[v]) for v in self.vehicles)
        last = tuple(int(observation.vehicle_last_task[v]) for v in self.vehicles)
        if (not np.isfinite(available).all() or
                any(value < 0 or value > 720 for value in available) or
                any(value < -1 or value >= self.day.n_tasks for value in last)):
            raise ValueError("invalid tiny observation")
        return remaining, available, last

    def _transitions(self, remaining, available, last):
        for local_vehicle, vehicle_index in enumerate(self.vehicles):
            vehicle = self.day.vehicles[vehicle_index]
            for task_index, task in enumerate(self.day.tasks):
                if not remaining & (1 << task_index):
                    continue
                if (vehicle.category != task.required_category or
                        vehicle.tonnage < task.minimum_tonnage):
                    continue
                previous = last[local_vehicle]
                deadhead = (self.day.initial_empty_min[vehicle_index][task_index]
                            if previous < 0 else
                            self.day.successor_empty_min[previous][task_index])
                finish = available[local_vehicle] + deadhead + task.processing_min
                next_available = list(available)
                next_last = list(last)
                next_available[local_vehicle] = finish
                next_last[local_vehicle] = task_index
                yield ((vehicle_index, task_index), max(0.0, finish - task.due_min),
                       (remaining ^ (1 << task_index), tuple(next_available),
                        tuple(next_last)))

    @lru_cache(maxsize=None)
    def _value(self, remaining, available, last):
        self.visited_states += 1
        if remaining == 0:
            return 0.0
        values = [cost + self._value(*next_state)
                  for _, cost, next_state in self._transitions(remaining, available, last)]
        if not values:
            raise ValueError("tiny continuation has no physical action")
        return min(values)

    def optimal_actions(self, observation: SchedulingObservation):
        """Return exact remaining tardiness and every tied optimal first action."""
        state = self._state(observation)
        if state[0] == 0:
            return 0.0, ()
        best = self._value(*state)
        actions = tuple(action for action, cost, next_state in self._transitions(*state)
                        if math.isclose(cost + self._value(*next_state), best,
                                        rel_tol=0.0, abs_tol=1e-7))
        if not actions:
            raise RuntimeError("exact tiny label lost all optimal actions")
        return best, actions
