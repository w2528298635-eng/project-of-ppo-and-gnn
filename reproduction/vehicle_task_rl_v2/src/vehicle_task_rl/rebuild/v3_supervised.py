"""Finite, matched-budget actor fit to exact tiny optimal-action sets."""

import math

import torch

from vehicle_task_rl.graph.state_graph import batch_state_graphs
from vehicle_task_rl.models.actor_critic import HeteroActorCritic
from vehicle_task_rl.rebuild.v3_graph import batch_v3_state_graphs
from vehicle_task_rl.rebuild.v3_model import V3ActorCritic


def optimal_set_loss(logits: torch.Tensor, lengths: tuple[int, ...],
                     optimal_indices: tuple[tuple[int, ...], ...]) -> torch.Tensor:
    if (logits.ndim != 1 or len(lengths) != len(optimal_indices) or
            not lengths or sum(lengths) != logits.numel()):
        raise ValueError("optimal-set segment dimensions mismatch")
    losses = []
    offset = 0
    for count, optimal in zip(lengths, optimal_indices):
        if count <= 0 or not optimal or len(set(optimal)) != len(optimal) or any(
                index < 0 or index >= count for index in optimal):
            raise ValueError("invalid optimal action set")
        log_probs = torch.log_softmax(logits[offset:offset + count], dim=0)
        losses.append(-torch.logsumexp(log_probs[list(optimal)], dim=0))
        offset += count
    return torch.stack(losses).mean()


def _make_batch(labels, architecture, device):
    if architecture == "v3":
        graphs = [label.v3 for label in labels]
        batch = batch_v3_state_graphs(graphs)
        lengths = tuple(len(graph.base.action_pairs) for graph in graphs)
    else:
        graphs = [label.old for label in labels]
        batch = batch_state_graphs(graphs)
        lengths = tuple(len(graph.action_pairs) for graph in graphs)
    return batch.to(device), lengths, tuple(label.optimal_indices for label in labels)


def _measure(model, labels, architecture, device, batch_size):
    total_loss, hits, count = 0.0, 0, 0
    initial_hits = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            selected = labels[start:start + batch_size]
            batch, lengths, optimal = _make_batch(selected, architecture, device)
            logits, _ = model(batch)
            loss = optimal_set_loss(logits, lengths, optimal)
            total_loss += float(loss) * len(selected)
            offset = 0
            for label, length, choices in zip(selected, lengths, optimal):
                hit = int(torch.argmax(logits[offset:offset + length]).item()) in choices
                hits += int(hit)
                if label.is_initial and label.is_counterexample:
                    initial_hits[label.instance_id] = bool(hit)
                offset += length
            count += len(selected)
    return {"loss": total_loss / count, "hit_rate": hits / count,
            "counterexample_initial_hits": initial_hits}


def fit_supervised(labels, *, architecture: str, seed: int, steps: int,
                   batch_size: int = 16, hidden_size: int = 128,
                   device: str = "cpu", should_stop=lambda: False):
    """Use the final, not best, endpoint for the frozen representation gate."""
    if (not labels or architecture not in {"old", "v3"} or steps < 1 or
            batch_size < 1 or hidden_size < 1):
        raise ValueError("invalid supervised fit configuration")
    if should_stop():
        raise TimeoutError("Stage C supervised budget safety tail reached")
    device = torch.device(device)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            if architecture == "v3":
                graph = labels[0].v3
                model = V3ActorCritic(graph.base.vehicle_x.shape[1],
                                      graph.base.task_x.shape[1],
                                      graph.context.shape[1],
                                      hidden_size=hidden_size, layers=2).to(device)
            else:
                graph = labels[0].old
                model = HeteroActorCritic(graph.vehicle_x.shape[1],
                                          graph.task_x.shape[1], hidden_size, 2,
                                          graph.candidate_attr.shape[1]).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
            initial = _measure(model, labels, architecture, device, batch_size)
            generator = torch.Generator(device="cpu").manual_seed(seed + 1)
            last_loss = None
            for _ in range(steps):
                if should_stop():
                    raise TimeoutError("Stage C supervised budget safety tail reached")
                choice = torch.randperm(len(labels), generator=generator)[:batch_size].tolist()
                selected = [labels[i] for i in choice]
                batch, lengths, optimal = _make_batch(selected, architecture, device)
                model.train()
                logits, _ = model(batch)
                loss = optimal_set_loss(logits, lengths, optimal)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite supervised actor loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                last_loss = float(loss.detach())
            if should_stop():
                raise TimeoutError("Stage C supervised budget safety tail reached")
            final = _measure(model, labels, architecture, device, batch_size)
            if not (math.isfinite(final["loss"]) and math.isfinite(last_loss) and
                    all(torch.isfinite(value).all() for value in model.state_dict().values())):
                raise FloatingPointError("nonfinite supervised endpoint")
            report = {"architecture": architecture, "seed": seed, "steps": steps,
                      "batch_size": batch_size, "hidden_size": hidden_size,
                      "label_count": len(labels), "initial_loss": initial["loss"],
                      "initial_hit_rate": initial["hit_rate"],
                      "final_loss": final["loss"],
                      "final_hit_rate": final["hit_rate"],
                      "counterexample_initial_hits": final["counterexample_initial_hits"],
                      "last_training_loss": last_loss,
                      "model_used_for_ppo_initialization": False}
            return model, report
    finally:
        torch.set_num_threads(old_threads)
