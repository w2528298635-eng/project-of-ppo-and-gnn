"""Round-robin scales; shuffled complete traversals within each scale."""
from copy import deepcopy
import random


class ScaleDaySampler:
    def __init__(self, instances, seed, state=None):
        if not instances or len({i.instance_id for i in instances}) != len(instances):
            raise ValueError('sampler requires distinct instances')
        self.identity = [(i.instance_id, i.n_tasks) for i in instances]
        self.pools = {n: [k for k, i in enumerate(instances) if i.n_tasks == n]
                      for n in sorted({i.n_tasks for i in instances})}
        self.scales = sorted(self.pools)
        self.rng = random.Random(seed)
        self.scale_cursor = 0
        self.orders = {n: [] for n in self.scales}
        self.cursors = {n: 0 for n in self.scales}
        if state is not None:
            if state.get('identity') != self.identity or set(state['orders']) != set(self.scales):
                raise ValueError('sampler pool changed')
            self.orders = deepcopy(state['orders'])
            self.cursors = dict(state['cursors'])
            self.scale_cursor = state['scale_cursor']
            if not 0 <= self.scale_cursor < len(self.scales):
                raise ValueError('invalid scale cursor')
            for n in self.scales:
                order = self.orders[n]
                if (order and sorted(order) != self.pools[n]) or not 0 <= self.cursors[n] <= len(order):
                    raise ValueError('invalid scale permutation/cursor')
            self.rng.setstate(state['rng_state'])

    def next_index(self):
        n = self.scales[self.scale_cursor]
        if self.cursors[n] == len(self.orders[n]):
            self.orders[n] = list(self.pools[n])
            self.rng.shuffle(self.orders[n])
            self.cursors[n] = 0
        result = self.orders[n][self.cursors[n]]
        self.cursors[n] += 1
        self.scale_cursor = (self.scale_cursor + 1) % len(self.scales)
        return result

    def state_dict(self):
        return {'identity': list(self.identity), 'orders': deepcopy(self.orders),
                'cursors': dict(self.cursors), 'scale_cursor': self.scale_cursor,
                'rng_state': self.rng.getstate()}
