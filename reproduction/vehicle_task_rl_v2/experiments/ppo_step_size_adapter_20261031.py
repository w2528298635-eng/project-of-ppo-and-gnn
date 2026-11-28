"""Frozen K=5 PPO adapter whose only intervention is fresh Adam learning rate."""

from experiments import ppo_successor_breadth_adapter_20261030 as breadth


ALLOWED_LR = (3e-5, 1e-5)


def make_arm(parent, schema, lr: float, should_stop=lambda: False) -> dict:
    if type(lr) is not float or lr not in ALLOWED_LR:
        raise ValueError("Only the two frozen learning rates are allowed")
    state = breadth.make_arm(parent, schema, 5, should_stop)
    if state["optimizer"].state or len(state["optimizer"].param_groups) != 1:
        raise ValueError("Fresh single-group Adam optimizer required")
    state["optimizer"].param_groups[0]["lr"] = lr
    state["learning_rate"] = lr
    return state


def run_update(arm_state, training, schema, indices, *, update: int,
               seed: int, should_stop) -> dict:
    lr = arm_state.get("learning_rate")
    if (type(lr) is not float or lr not in ALLOWED_LR
            or len(arm_state["optimizer"].param_groups) != 1
            or arm_state["optimizer"].param_groups[0]["lr"] != lr):
        raise ValueError("Frozen Adam learning rate differs before PPO update")
    return breadth.run_update(
        arm_state, training, schema, indices, top_k=5,
        seed=seed, update=update, should_stop=should_stop)


def evaluate(model, days, schema, should_stop=lambda: False) -> dict:
    return breadth.evaluate(model, days, schema, top_k=5,
                            should_stop=should_stop)

