"""Finite bounded memory/numerical probe on isolated model copies, never tuning scores."""
from copy import deepcopy
import time

import numpy as np
import torch
from torch.distributions import Categorical

from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import batch_state_graphs, build_state_graph, build_state_graph_template
from vehicle_task_rl.training.teachers import dispatch_schedule, pair_action_index


def select_safe_batch(records):
    def safe(row):
        return row.get('finite') is True and np.isfinite(row.get('max_logprob_difference', np.inf)) and row['max_logprob_difference'] <= 1e-5
    if safe(records['32']):
        return 32
    if records['32'].get('error_type') == 'out_of_memory' and safe(records['16']):
        return 16
    raise ValueError('batch probe unsafe: no numerical bypass or fallback below16')


def probe_model_batches(model, instances, schema, *, top_k):
    selected = [next(i for i in instances if i.n_tasks == n) for n in sorted({i.n_tasks for i in instances})]
    graphs, labels, guard_seconds = [], [], 0.
    start = time.perf_counter()
    for instance in selected:
        teacher = dispatch_schedule(instance, 'ect', env_factory=lambda: VehicleTaskEnv(0, day_horizon_min=720))
        env = VehicleTaskEnv(0, day_horizon_min=720)
        observation = env.reset(instance)
        template = build_state_graph_template(instance, schema)
        steps = {0, instance.n_tasks // 2, instance.n_tasks - 1}
        for step, pair in enumerate(teacher.action_pairs):
            index = pair_action_index(env, pair)
            if step in steps:
                graphs.append(build_state_graph(instance, observation, schema, top_k, template=template, action_time_features=True))
                labels.append(index)
            observation, _, _, _ = env.step(index)
        guard_seconds += env.guard_seconds
    if not graphs:
        raise ValueError('probe requires complete training days')
    device = next(model.parameters()).device
    devices = [device.index or 0] if device.type == 'cuda' else []
    records = {}
    with torch.random.fork_rng(devices=devices):
        for size in (16, 32):
            clone = None
            try:
                clone = deepcopy(model)
                clone.eval()
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                batch_graphs = [graphs[k % len(graphs)] for k in range(size)]
                batch_labels = [labels[k % len(labels)] for k in range(size)]
                with torch.no_grad():
                    single = [float(Categorical(logits=clone(g.to(device))[0]).log_prob(
                        torch.tensor(label, device=device))) for g, label in zip(batch_graphs, batch_labels)]
                batch = batch_state_graphs(batch_graphs).to(device)
                logits, values = clone(batch)
                probs, offset = [], 0
                for graph, label in zip(batch_graphs, batch_labels):
                    count = len(graph.action_pairs)
                    probs.append(Categorical(logits=logits[offset:offset + count]).log_prob(torch.tensor(label, device=device)))
                    offset += count
                probs = torch.stack(probs)
                difference = float((probs.detach() - torch.tensor(single, device=device)).abs().max())
                loss = -probs.mean() + .5 * values.square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('probe loss not finite')
                old = probs.detach().clone()
                optimizer = torch.optim.Adam(clone.parameters(), lr=3e-5)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(clone.parameters(), .5)
                if not torch.isfinite(norm):
                    raise FloatingPointError('probe gradient not finite')
                optimizer.step()
                with torch.no_grad():
                    new_logits, _ = clone(batch)
                    new, offset = [], 0
                    for graph, label in zip(batch_graphs, batch_labels):
                        count = len(graph.action_pairs)
                        new.append(Categorical(logits=new_logits[offset:offset + count]).log_prob(torch.tensor(label, device=device)))
                        offset += count
                    log_ratio = torch.stack(new) - old
                    kl = float((log_ratio.exp() - 1 - log_ratio).mean())
                finite = bool(np.isfinite([float(loss.detach()), float(norm), kl, difference]).all())
                records[str(size)] = {'finite': finite, 'error_type': None if finite else 'numerical',
                    'max_logprob_difference': difference, 'loss': float(loss.detach()), 'grad_norm': float(norm), 'approx_kl': kl,
                    'peak_cuda_memory_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0}
            except (RuntimeError, FloatingPointError) as exc:
                oom = isinstance(exc, torch.cuda.OutOfMemoryError) or ('out of memory' in str(exc).lower())
                records[str(size)] = {'finite': False, 'error_type': 'out_of_memory' if oom else 'numerical', 'error': str(exc)}
            finally:
                del clone
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
    return {'selected_minibatch_size': select_safe_batch(records), 'batches': records,
            'state_graphs': len(graphs), 'instance_ids': [i.instance_id for i in selected],
            'graph_build_guard_seconds': guard_seconds, 'elapsed_seconds': time.perf_counter() - start,
            'interpretation': '16/32有限数值内存探测，不比较模型得分或改变正式模型、预算与数据。'}


def probe_day_training(cfg, device):
    from pathlib import Path
    from vehicle_task_rl.synthetic.day_settings import DayDataSettings
    from vehicle_task_rl.synthetic.day_audit import require_day_data_approval, load_day_instances as load_instances
    from vehicle_task_rl.training.trainer import load_feature_schema
    from vehicle_task_rl.models.actor_critic import HeteroActorCritic
    from vehicle_task_rl.training.day_trainer import train_reward_scale
    settings = DayDataSettings.load(Path(cfg.improvement['day_data_config']))
    approval = require_day_data_approval(cfg.processed_dir, settings)
    instances = load_instances(cfg.processed_dir, 'train')
    schema, _, _ = load_feature_schema(cfg.processed_dir / 'normalization.json')
    env = VehicleTaskEnv(0, day_horizon_min=720)
    first = instances[0]
    graph = build_state_graph(first, env.reset(first), schema, cfg.top_k, action_time_features=True)
    device = torch.device(device)
    devices = [device.index or 0] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(cfg.seed)
        model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1], cfg.ppo.hidden_size,
                                 cfg.ppo.message_passing_layers, candidate_feature_size=3).to(device)
        result = probe_model_batches(model, instances, schema, top_k=cfg.top_k)
    return {**result, 'dataset_approval': approval, 'reward_scale_min': train_reward_scale(instances),
            'input_config_hash': cfg.normalized_hash}
