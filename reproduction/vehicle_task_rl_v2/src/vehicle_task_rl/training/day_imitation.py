"""Bounded graph streaming; cursor commits only after a successful batch."""
from dataclasses import dataclass, replace
import random
import torch

from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import batch_state_graphs, build_state_graph, build_state_graph_template
from vehicle_task_rl.training.imitation import ImitationExample
from vehicle_task_rl.training.teachers import pair_action_index


@dataclass(frozen=True, slots=True)
class BCCursor:
    epoch: int
    day_order: tuple[int, ...]
    day_cursor: int
    step_cursor: int
    rng_state: object

    @classmethod
    def initial(cls, count, seed):
        rng = random.Random(seed)
        order = list(range(count))
        rng.shuffle(order)
        return cls(0, tuple(order), 0, 0, rng.getstate())


class ImitationBudgetExpired(RuntimeError):
    pass


def iter_teacher_batches(instances, teachers, schema, cursor, *, minibatch_size, top_k, should_stop=None):
    if not 1 <= minibatch_size <= 32 or not instances:
        raise ValueError('BC graph batch must be between1 and32')
    if (cursor.epoch < 0 or sorted(cursor.day_order) != list(range(len(instances))) or
            not 0 <= cursor.day_cursor < len(instances) or cursor.step_cursor < 0):
        raise ValueError('invalid BC cursor')
    start_epoch, batch = cursor.epoch, []
    def check_budget():
        if should_stop is not None and should_stop():
            raise ImitationBudgetExpired('BC budget expired; uncommitted graphs discarded')
    while cursor.epoch == start_epoch:
        check_budget()
        instance = instances[cursor.day_order[cursor.day_cursor]]
        teacher = teachers[instance.instance_id]
        if len(teacher.action_pairs) != instance.n_tasks or cursor.step_cursor >= instance.n_tasks:
            raise ValueError('invalid teacher/cursor length')
        env = VehicleTaskEnv(0, day_horizon_min=720)
        observation = env.reset(instance)
        template = build_state_graph_template(instance, schema)
        for pair in teacher.action_pairs[:cursor.step_cursor]:
            check_budget()
            observation, _, _, _ = env.step(pair_action_index(env, pair))
        for step in range(cursor.step_cursor, instance.n_tasks):
            check_budget()
            pair = teacher.action_pairs[step]
            graph = build_state_graph(instance, observation, schema, top_k, template=template,
                                      action_time_features=True)
            batch.append(ImitationExample(graph, pair_action_index(env, pair)))
            observation, _, _, _ = env.step(pair_action_index(env, pair))
            if step + 1 < instance.n_tasks:
                cursor = replace(cursor, step_cursor=step + 1)
            elif cursor.day_cursor + 1 < len(instances):
                cursor = replace(cursor, day_cursor=cursor.day_cursor + 1, step_cursor=0)
            else:
                rng = random.Random()
                rng.setstate(cursor.rng_state)
                order = list(range(len(instances)))
                rng.shuffle(order)
                cursor = BCCursor(cursor.epoch + 1, tuple(order), 0, 0, rng.getstate())
            if len(batch) == minibatch_size:
                yield batch, cursor
                batch = []
    if batch:
        yield batch, cursor


def train_day_imitation_batch(model, optimizer, examples, *, max_grad_norm, should_stop):
    if not examples or len(examples) > 32:
        raise ValueError('day BC requires1–32 examples')
    def check_budget():
        if should_stop():
            optimizer.zero_grad(set_to_none=True)
            raise ImitationBudgetExpired('BC optimizer budget expired before step')
    check_budget()
    model.train()
    device = next(model.parameters()).device
    logits, _ = model(batch_state_graphs([ex.graph for ex in examples]).to(device))
    losses, correct, offset = [], 0, 0
    for example in examples:
        count = len(example.graph.action_pairs)
        local = logits[offset:offset + count]
        losses.append(torch.logsumexp(local, dim=0) - local[example.action_index])
        correct += int(local.argmax().item() == example.action_index)
        offset += count
    loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('non-finite day imitation loss')
    check_budget()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    if not torch.isfinite(norm):
        raise FloatingPointError('non-finite day imitation gradient')
    check_budget()
    optimizer.step()
    return {'imitation_loss': float(loss.detach()), 'imitation_examples': len(examples),
            'teacher_action_accuracy': correct / len(examples), 'grad_norm': float(norm)}
