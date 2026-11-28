"""Hash-verified parent loading and atomic, frozen-policy day trajectories."""
import copy
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.models.actor_critic import HeteroActorCritic, _mean_by_batch
from vehicle_task_rl.synthetic.day_audit import load_day_instances, require_day_data_approval
from vehicle_task_rl.synthetic.day_settings import DayDataSettings
from vehicle_task_rl.training.trainer import load_feature_schema, _tree_hashes
from .core import freeze_for_critic, assert_frozen, monte_carlo_returns

REWARD_SCALE = 1791.9045708233343


def configure_determinism():
    configured = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    if configured not in (None, ':4096:8'):
        raise ValueError('Unapproved deterministic CUBLAS setting')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_day_atomic(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(record, temporary)
    temporary.replace(path)
    return sha(path)


def load_day_verified(path, expected_hash):
    if sha(path) != expected_hash:
        raise ValueError('Trajectory hash mismatch')
    record = torch.load(path, map_location='cpu', weights_only=False)
    if sha(path) != expected_hash:
        raise ValueError('Trajectory hash changed during read')
    return record


def load_frozen_parent(parent_cfg, parent_path, expected_hash, device):
    if sha(parent_path) != expected_hash:
        raise ValueError('Parent hash mismatch')
    if Path(parent_path).resolve() != (parent_cfg.checkpoints_dir / 'best_validation.pt').resolve():
        raise ValueError('Parent path mismatch')
    payload = torch.load(parent_path, map_location='cpu', weights_only=False)
    metadata = payload['metadata']
    approval = require_day_data_approval(parent_cfg.processed_dir,
        DayDataSettings.load(Path(parent_cfg.improvement['day_data_config'])))
    schema, normalization, normalization_hash = load_feature_schema(parent_cfg.processed_dir / 'normalization.json')
    expected = {'config_hash': parent_cfg.normalized_hash, 'dataset_approval': approval,
                'normalization_stats': normalization, 'normalization_hash': normalization_hash,
                'code_hashes': _tree_hashes(parent_cfg.project_root / 'src'),
                'update': 0, 'phase': 'imitation', 'teacher_cursor': 300, 'day_version': 2,
                'day_smoke': False, 'day_horizon_min': 720}
    if any(metadata.get(k) != v for k, v in expected.items()) or metadata['bc_cursor']['epoch'] != 4:
        raise ValueError('Parent code/data/config/BC identity mismatch')
    if any(not torch.isfinite(t).all() for t in payload['model_state'].values()):
        raise ValueError('Parent nonfinite weights')
    instance = load_day_instances(parent_cfg.processed_dir, 'train')[0]
    env = VehicleTaskEnv(0, reward_scale_min=REWARD_SCALE, day_horizon_min=720)
    graph = build_state_graph(instance, env.reset(instance), schema, parent_cfg.top_k,
                              action_time_features=parent_cfg.action_time_features)
    model = HeteroActorCritic(graph.vehicle_x.shape[1], graph.task_x.shape[1],
        parent_cfg.ppo.hidden_size, parent_cfg.ppo.message_passing_layers,
        candidate_feature_size=graph.candidate_attr.shape[1]).to(device)
    model.load_state_dict(payload['model_state'], strict=True)
    model.eval()
    freeze_for_critic(model)
    if sha(parent_path) != expected_hash:
        raise ValueError('Parent hash changed during load')
    return model, schema, approval


def collect_day(instance, model, schema, *, seed, should_stop):
    if should_stop():
        raise TimeoutError('Day collection budget exhausted')
    device = next(model.parameters()).device
    reference = copy.deepcopy(model).eval()
    baseline = freeze_for_critic(model)
    env = VehicleTaskEnv(0, reward_scale_min=REWARD_SCALE, day_horizon_min=720)
    template = build_state_graph_template(instance, schema)
    features, values, rewards, dones, actions, allowed = [], [], [], [], [], []
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(seed)
        observation = env.reset(instance)
        for _ in range(instance.n_tasks):
            if should_stop():
                raise TimeoutError('Partial day discarded')
            graph = build_state_graph(instance, observation, schema, 5, template=template,
                                      action_time_features=True).to(device)
            logits, value = model(graph)
            reference_logits, _ = reference(graph)
            if not torch.equal(logits, reference_logits) or not torch.isfinite(logits).all():
                raise ValueError('Actor equality/finite check failed')
            vehicle_h, task_h = model.encode(graph)
            cached = torch.cat((_mean_by_batch(vehicle_h, graph.vehicle_batch, 1),
                                _mean_by_batch(task_h, graph.task_batch, 1)), dim=-1)
            if not torch.allclose(model.critic(cached).reshape(()), value, atol=1e-6, rtol=0):
                raise ValueError('Cached critic feature differs from direct value')
            index = int(Categorical(logits=logits).sample().item())
            pair = tuple(int(x) for x in graph.action_pairs[index])
            env_pairs = env.feasible_actions()
            if not np.array_equal(env_pairs, graph.action_pairs):
                raise ValueError('Graph action ordering differs from environment')
            allowed.append(env_pairs.tolist())
            actions.append(pair)
            features.append(cached.cpu().clone())
            values.append(value.cpu().reshape(1).clone())
            observation, reward, done, _ = env.step(index)
            rewards.append(reward)
            dones.append(done)
        metrics = compute_metrics(env)
        returns = monte_carlo_returns(rewards, dones)
        if metrics.makespan > 720 or not np.isclose(returns[0] * REWARD_SCALE,
                                                   -metrics.total_tardiness, atol=1e-6):
            raise ValueError('Day completion/reward reconciliation failed')
    assert_frozen(model, baseline)
    record = {'instance_id': instance.instance_id, 'scale': instance.n_tasks, 'seed': seed,
              'features': torch.cat(features), 'old_values': torch.cat(values),
              'returns': torch.tensor(returns, dtype=torch.float32), 'rewards': rewards,
              'dones': dones, 'actions': actions, 'allowed_actions': allowed,
              'total_tardiness_min': metrics.total_tardiness, 'max_finish_min': metrics.makespan,
              'guard_seconds': env.guard_seconds, 'actor_equal': True, 'complete': True}
    if any(not torch.isfinite(record[k]).all() for k in ('features', 'old_values', 'returns')):
        raise ValueError('Nonfinite trajectory')
    return record
