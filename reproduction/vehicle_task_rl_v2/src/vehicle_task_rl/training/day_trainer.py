"""Day-v2: complete train-only BC, protected PPO, validation-only selection."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import torch

from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.env.day_guard import GUARD_VERSION
from vehicle_task_rl.env.metrics import compute_metrics
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.synthetic.day_audit import require_day_data_approval, load_day_instances as load_instances
from vehicle_task_rl.synthetic.day_settings import DayDataSettings
from vehicle_task_rl.training.checkpoint import load_checkpoint, save_checkpoint
from vehicle_task_rl.training.day_imitation import BCCursor, ImitationBudgetExpired, iter_teacher_batches, train_day_imitation_batch
from vehicle_task_rl.training.day_sampler import ScaleDaySampler
from vehicle_task_rl.training.teachers import TeacherSchedule, schedule_from_env, replay_schedule
from vehicle_task_rl.training.trainer import Trainer


class TrainingBudgetExpired(ImitationBudgetExpired):
    pass


def _fingerprint(instances):
    return hashlib.sha256(b''.join(pickle.dumps(i, protocol=5) for i in instances)).hexdigest()


def train_reward_scale(instances):
    if not instances or any(i.split.value != 'train' for i in instances):
        raise ValueError('reward scale requires only complete training instances')
    totals = [float(np.maximum(0, np.asarray(ect_reference(i).completion_min) -
                              np.asarray([t.due_min for t in i.tasks])).sum()) for i in instances]
    return max(1., float(np.median(totals)))


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


class DayTrainer(Trainer):
    def __init__(self, cfg, device, resume=None, *, smoke=False):
        self.smoke = smoke
        self.day_settings = DayDataSettings.load(Path(cfg.improvement['day_data_config']))
        if cfg.processed_dir != self.day_settings.output_root:
            raise ValueError('day data path differs from approved configuration')
        if not cfg.action_time_features or cfg.balance_lambda != 0 or cfg.evaluation.get('max_tasks_per_instance') is not None:
            raise ValueError('day training requires time features, complete days, pure tardiness objective')
        self.data_approval = require_day_data_approval(cfg.processed_dir, self.day_settings)
        if not 0 < cfg.runtime.max_stage_wall_hours <= (0.25 if smoke else 4):
            raise ValueError('day cumulative training limit exceeds approved budget')
        self.pretrain_epochs = int(cfg.improvement.get('pretrain_epochs', 8))
        self.total_updates = int(cfg.improvement.get('total_updates', 200))
        self.episodes_per_update = int(cfg.improvement.get('episodes_per_update', 4))
        if not 0 <= self.pretrain_epochs <= 8 or not 0 < self.total_updates <= 200 or self.episodes_per_update <= 0:
            raise ValueError('invalid bounded day training settings')
        if any('refresh' in key for key in cfg.improvement):
            raise ValueError('day PPO does not refresh BC teachers')
        torch.set_num_threads(int(cfg.improvement.get('cpu_threads', 2)))
        if str(device).startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        self.validation_instances = self._smoke_instances(cfg, 'validation') if smoke else load_instances(cfg.processed_dir, 'validation')
        if any(i.split.value != 'validation' for i in self.validation_instances):
            raise ValueError('validation split mismatch')
        self.validation_fingerprint = _fingerprint(self.validation_instances)
        # Base initialization supplies dimensions/model/optimizer/checkpoint primitives.
        # Its 10-order shape probe never produces training gradients or monitoring scores.
        super().__init__(cfg, device, resume=None)
        expected_scale = train_reward_scale(load_instances(cfg.processed_dir, 'train') if smoke else self.training_instances)
        self.reward_scale_min = cfg.improvement.get('reward_scale_min')
        if self.reward_scale_min is None or not np.isfinite(self.reward_scale_min) or not np.isclose(
                self.reward_scale_min, expected_scale, rtol=0, atol=1e-8):
            raise ValueError('reward scale must be frozen from train-only ECT median before startup')
        self.reward_scale_min = float(self.reward_scale_min)
        self.instance_fingerprint = _fingerprint(self.training_instances)
        self.budget = RunBudget(cfg.results_dir / 'training_budget.json', cfg.runtime.max_stage_wall_hours * 3600)
        self.phase = 'teacher_initialization'
        self.terminal_status = None
        self.teacher_cursor = 0
        self.teachers = {}
        self.bc_cursor = BCCursor.initial(len(self.training_instances), cfg.seed + 809)
        self.bc_epoch_examples = 0
        self.bc_epoch_loss = 0.
        self.day_sampler = ScaleDaySampler(self.training_instances, cfg.seed + 101)
        self._last_episode_diagnostics = {}
        self.ppo.full_buffer_diagnostics = True
        self.ppo.should_stop = self.budget.expired
        if resume is not None:
            self._restore(Path(resume))

    def _load_training_instances(self):
        instances = self._smoke_instances(self.cfg, 'train') if self.smoke else load_instances(self.cfg.processed_dir, 'train')
        if any(i.split.value != 'train' for i in instances):
            raise ValueError('training split mismatch')
        return instances

    def _smoke_instances(self, cfg, split):
        from vehicle_task_rl.training.day_smoke import build_smoke_instances
        return build_smoke_instances(cfg, self.day_settings, split)

    def _source_hashes(self):
        return self.data_approval

    def _make_env(self):
        return VehicleTaskEnv(0, reward_scale_min=self.reward_scale_min,
                              day_horizon_min=self.day_settings.day_horizon_min)

    def _check_budget(self):
        if getattr(self, '_operation_budget', self.budget).expired():
            raise TrainingBudgetExpired('cumulative training budget exhausted; partial operation discarded')

    def _log(self, event, **fields):
        record = {'event': event, 'stage': self.phase, 'update': self.global_update,
                  'bc_epochs_completed': self.bc_cursor.epoch,
                  'cumulative_seconds': self.budget.elapsed_seconds(), **fields}
        text = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with self.metrics_path.open('a', encoding='utf-8') as stream:
            stream.write(text + '\n')
        print(text, flush=True)

    def _checkpoint_metadata(self, *args, **kwargs):
        return {**super()._checkpoint_metadata(self.phase, 0, self.global_update),
                'day_version': 2, 'day_smoke': self.smoke, 'guard_version': GUARD_VERSION,
                'day_horizon_min': self.day_settings.day_horizon_min, 'phase': self.phase,
                'terminal_status': self.terminal_status,
                'teacher_cursor': self.teacher_cursor, 'teacher_pool': {k: v.to_dict() for k, v in self.teachers.items()},
                'bc_cursor': asdict(self.bc_cursor), 'bc_epoch_examples': self.bc_epoch_examples,
                'bc_epoch_loss': self.bc_epoch_loss, 'day_sampler': self.day_sampler.state_dict(),
                'dataset_approval': self.data_approval, 'validation_fingerprint': self.validation_fingerprint,
                'instance_fingerprint': self.instance_fingerprint,
                'budget_elapsed_seconds': self.budget.elapsed_seconds(), 'budget_limit_seconds': self.budget.limit}

    def _save(self, name='latest.pt'):
        save_checkpoint(self.cfg.checkpoints_dir / name, self.model, self.optimizer, self._checkpoint_metadata())

    def _restore(self, path):
        if path.resolve().parent != self.cfg.checkpoints_dir.resolve() or path.name != 'latest.pt':
            raise ValueError('resume must use this day run latest.pt')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        metadata = payload['metadata']
        expected = {**self.provenance, 'day_version': 2, 'day_smoke': self.smoke,
                    'guard_version': GUARD_VERSION, 'day_horizon_min': self.day_settings.day_horizon_min,
                    'dataset_approval': self.data_approval, 'validation_fingerprint': self.validation_fingerprint,
                    'instance_fingerprint': self.instance_fingerprint, 'budget_limit_seconds': self.budget.limit}
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(f'resume {key} differs; do not bypass provenance')
        if (not np.isfinite(metadata['budget_elapsed_seconds']) or metadata['budget_elapsed_seconds'] < 0 or
                not self.budget.path.is_file() or self.budget.elapsed_seconds() + 1e-6 < metadata['budget_elapsed_seconds']):
            raise ValueError('resume cumulative budget lost')
        phase = metadata['phase']
        if phase not in {'teacher_initialization', 'imitation', 'ppo', 'complete'}:
            raise ValueError('resume phase invalid')
        terminal_status = metadata.get('terminal_status')
        if phase == 'complete' and terminal_status not in {'complete', 'early_stopped'}:
            raise ValueError('resume terminal status missing or invalid')
        if (type(metadata['update']) is not int or not 0 <= metadata['update'] <= self.total_updates or
                not np.isfinite(metadata['bc_epoch_loss']) or metadata['bc_epoch_loss'] < 0 or
                type(metadata['bc_epoch_examples']) is not int or
                not 0 <= metadata['bc_epoch_examples'] < sum(i.n_tasks for i in self.training_instances)):
            raise ValueError('resume optimization counters invalid')
        cursor = int(metadata['teacher_cursor'])
        teachers = {k: TeacherSchedule.from_dict(v) for k, v in metadata['teacher_pool'].items()}
        if not 0 <= cursor <= len(self.training_instances) or set(teachers) != {
                i.instance_id for i in self.training_instances[:cursor]} or (phase != 'teacher_initialization' and cursor != len(self.training_instances)):
            raise ValueError('resume teacher pool not complete saved training prefix')
        for instance in self.training_instances[:cursor]:
            teacher = teachers[instance.instance_id]
            pairs = teacher.action_pairs
            if len(pairs) != instance.n_tasks or sorted(j for _, j in pairs) != list(range(instance.n_tasks)):
                raise ValueError('resume teacher schedule coverage invalid')
            try:
                replayed = replay_schedule(instance, pairs, teacher.rule, env_factory=self._make_env)
            except (ValueError, IndexError) as exc:
                raise ValueError('resume teacher protected replay invalid') from exc
            if (teacher.rule not in {'ect', 'edd', 'min_slack'} or
                    not np.allclose(teacher.rank, replayed.rank, rtol=0, atol=1e-8)):
                raise ValueError('resume teacher ranking differs from protected replay')
        bc_cursor = BCCursor(**metadata['bc_cursor'])
        if (sorted(bc_cursor.day_order) != list(range(len(self.training_instances))) or
                not 0 <= bc_cursor.epoch <= self.pretrain_epochs or
                not 0 <= bc_cursor.day_cursor < len(self.training_instances) or
                not 0 <= bc_cursor.step_cursor < self.training_instances[bc_cursor.day_order[bc_cursor.day_cursor]].n_tasks):
            raise ValueError('resume BC cursor invalid')
        sampler = ScaleDaySampler(self.training_instances, self.cfg.seed, metadata['day_sampler'])
        # Only after every compatibility/budget/cursor check may state be loaded.
        load_checkpoint(path, self.model, self.optimizer, device=self.device)
        self.phase, self.teacher_cursor, self.teachers = phase, cursor, teachers
        self.terminal_status = terminal_status
        self.bc_cursor, self.day_sampler = bc_cursor, sampler
        self.bc_epoch_examples = int(metadata['bc_epoch_examples'])
        self.bc_epoch_loss = float(metadata['bc_epoch_loss'])
        self.global_update = int(metadata['update'])
        self.best_score = float(metadata['best_training_score'])
        self.no_improvement = int(metadata['training_no_improvement'])
        self.random.setstate(metadata['trainer_rng_state'])
        self.resume_metadata = metadata

    def _finish_episode(self, env, pairs, rule):
        metrics = compute_metrics(env)
        if not np.isfinite(list(asdict(metrics).values())).all() or metrics.makespan > 720 or len(pairs) != env.instance.n_tasks:
            raise FloatingPointError('invalid incomplete/non-day-feasible episode')
        groups = {}
        for j, task in enumerate(env.instance.tasks):
            key = task.required_category, float(task.minimum_tonnage)
            row = groups.setdefault(key, {'category': key[0], 'minimum_tonnage': key[1], 'order_count': 0,
                'total_tardiness': 0., 'on_time_count': 0, 'total_empty_travel': 0., 'max_completion_min': 0.})
            delay = max(0., float(env.completion_min[j]) - task.due_min)
            row['order_count'] += 1
            row['total_tardiness'] += delay
            row['on_time_count'] += int(delay == 0)
            row['total_empty_travel'] += float(env.empty_travel_min[j])
            row['max_completion_min'] = max(row['max_completion_min'], float(env.completion_min[j]))
        profile = json.dumps([groups[k] for k in sorted(groups)], ensure_ascii=False, allow_nan=False)
        self._last_episode_diagnostics = {**asdict(metrics), 'all_tasks_completed': True, 'day_feasible': True,
            'category_specification_metrics': profile,
            'guard_mode': GUARD_VERSION, 'guard_seconds': env.guard_seconds,
            'blocked_candidate_count': env.blocked_candidate_count,
            'compatible_candidate_count': env.compatible_candidate_count,
            'blocked_action_fraction': env.blocked_candidate_count / max(1, env.compatible_candidate_count)}
        return schedule_from_env(env, pairs, rule)

    def _rule_episode(self, instance, rule):
        self._check_budget()
        env = self._make_env()
        env.reset(instance)
        pairs = []
        while env.remaining_mask.any():
            self._check_budget()
            actions = env.feasible_actions()
            best = {}
            for index, (v, j) in enumerate(actions):
                v, j = int(v), int(j)
                finish = float(env.vehicle_available[v] + env._deadhead(v, j) + instance.tasks[j].processing_min)
                key = (finish, instance.vehicles[v].vehicle_id)
                if j not in best or key < best[j][0]:
                    best[j] = key, index
            choices = []
            for j, ((finish, vid), index) in best.items():
                task = instance.tasks[j]
                primary = finish if rule == 'ect' else (task.due_min if rule == 'edd' else task.due_min - finish)
                key = (primary, vid, task.task_id) if rule == 'ect' else (primary, finish, task.task_id, vid)
                choices.append((key, index))
            index = min(choices)[1]
            pairs.append(tuple(map(int, actions[index])))
            env.step(index)
        return self._finish_episode(env, pairs, rule)

    def _policy_episode(self, instance, *, deterministic=False, buffer=None):
        self._check_budget()
        env = self._make_env()
        observation = env.reset(instance)
        template = build_state_graph_template(instance, self.schema)
        local = RolloutBuffer() if buffer is not None else None
        pairs, total_return = [], 0.
        while env.remaining_mask.any():
            self._check_budget()
            graph = build_state_graph(instance, observation, self.schema, self.cfg.top_k,
                                      template=template, action_time_features=True)
            with torch.no_grad():
                output = self.model.act(graph.to(self.device), deterministic=deterministic)
            if not torch.isfinite(output.log_prob) or not torch.isfinite(output.value):
                raise FloatingPointError('non-finite policy output')
            new, reward, done, _ = env.step(output.action_index)
            if local is not None:
                local.add(instance, observation, output.action_pair, float(output.log_prob),
                          float(output.value), reward, done, graph=graph)
            pairs.append(output.action_pair)
            total_return += reward
            observation = new
        schedule = self._finish_episode(env, pairs, 'model_greedy' if deterministic else 'model_sample')
        if local is not None:
            buffer.entries.extend(local.entries)
        return schedule, total_return

    def _monitor(self):
        self._check_budget()
        self.model.eval()
        start, rows = time.perf_counter(), []
        for instance in self.validation_instances:
            self._policy_episode(instance, deterministic=True)
            rows.append({'instance_id': instance.instance_id, **self._last_episode_diagnostics})
        frame = pd.DataFrame(rows)
        score = float(frame.total_tardiness.sum())
        improved = score < self.best_score
        if improved:
            self.best_score, self.no_improvement = score, 0
            self._save('best_validation.pt')
        else:
            self.no_improvement += 1
        frame.to_csv(self.cfg.results_dir / 'validation_monitor_metrics.csv', index=False)
        self._log('validation_monitor', validation_total_tardiness=score, best_validation_score=self.best_score,
                  validation_instances=len(rows), monitor_seconds=time.perf_counter() - start)
        return score

    def _final_instances(self):
        return self._smoke_instances(self.cfg, 'test') if self.smoke else load_instances(self.cfg.processed_dir, 'test')

    def _load_best_weights(self):
        path = self.cfg.checkpoints_dir / 'best_validation.pt'
        payload = torch.load(path, map_location=self.device, weights_only=False)
        metadata = payload['metadata']
        expected = {**self.provenance, 'day_version': 2, 'day_smoke': self.smoke,
                    'guard_version': GUARD_VERSION, 'dataset_approval': self.data_approval,
                    'validation_fingerprint': self.validation_fingerprint, 'instance_fingerprint': self.instance_fingerprint,
                    'day_horizon_min': self.day_settings.day_horizon_min}
        if any(metadata.get(key) != value for key, value in expected.items()) or not np.isfinite(metadata['best_training_score']):
            raise ValueError('best checkpoint not verified for this day model/data/config/validation')
        if any(not torch.isfinite(v).all() for v in payload['model_state'].values()):
            raise ValueError('best checkpoint model weights are not finite')
        self.model.load_state_dict(payload['model_state'])

    def _initialize_teachers(self):
        while self.teacher_cursor < len(self.training_instances):
            self._check_budget()
            instance = self.training_instances[self.teacher_cursor]
            start = time.perf_counter()
            teacher = min((self._rule_episode(instance, r) for r in ('ect', 'edd', 'min_slack')), key=lambda t: t.rank)
            self.teachers[instance.instance_id] = teacher
            self.teacher_cursor += 1
            self._log('teacher_ready', day=self.teacher_cursor, days=len(self.training_instances),
                      instance_id=instance.instance_id, tasks=instance.n_tasks, teacher_rule=teacher.rule,
                      teacher_tardiness=teacher.total_tardiness, teacher_seconds=time.perf_counter() - start)
            self._save()
        self.phase = 'imitation'
        self._save()

    def _imitation(self):
        for group in self.optimizer.param_groups:
            group['lr'] = float(self.cfg.improvement.get('pretrain_learning_rate', 1e-4))
        while self.bc_cursor.epoch < self.pretrain_epochs:
            self._check_budget()
            batches = iter_teacher_batches(self.training_instances, self.teachers, self.schema, self.bc_cursor,
                                           minibatch_size=self.cfg.ppo.minibatch_size, top_k=self.cfg.top_k,
                                           should_stop=self.budget.expired)
            while True:
                self._check_budget()
                try:
                    examples, next_cursor = next(batches)
                except StopIteration:
                    break
                self._check_budget()
                stats = train_day_imitation_batch(self.model, self.optimizer, examples,
                    max_grad_norm=self.cfg.ppo.max_grad_norm, should_stop=self.budget.expired)
                old_epoch = self.bc_cursor.epoch
                self.bc_cursor = next_cursor
                self.bc_epoch_examples += stats['imitation_examples']
                self.bc_epoch_loss += stats['imitation_loss'] * stats['imitation_examples']
                if next_cursor.epoch > old_epoch:
                    expected = sum(i.n_tasks for i in self.training_instances)
                    if self.bc_epoch_examples != expected:
                        raise RuntimeError('BC full epoch coverage mismatch')
                    complete_examples, complete_loss = self.bc_epoch_examples, self.bc_epoch_loss / self.bc_epoch_examples
                    self.bc_epoch_examples, self.bc_epoch_loss = 0, 0.
                    self._save()
                    self._log('imitation_epoch', epoch=next_cursor.epoch, imitation_examples=complete_examples,
                              imitation_loss=complete_loss)
                    self._monitor()
                self._save()
        best = self.cfg.checkpoints_dir / 'best_validation.pt'
        if not best.exists():
            self._monitor()
        self._check_budget()
        self._load_best_weights()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.ppo.learning_rate)
        self.ppo.optimizer = self.optimizer
        self.phase, self.no_improvement = 'ppo', 0
        self._save()
        self._log('ppo_start', warmstart_validation_score=self.best_score)

    def _ppo_update(self):
        self._check_budget()
        fraction = self.global_update / max(1, self.total_updates - 1)
        lr = self.cfg.ppo.learning_rate + fraction * (float(self.cfg.improvement.get('final_learning_rate', 1e-5)) - self.cfg.ppo.learning_rate)
        entropy = self.cfg.ppo.entropy_coefficient + fraction * (float(self.cfg.improvement.get('final_entropy_coefficient', .001)) - self.cfg.ppo.entropy_coefficient)
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        self.ppo.entropy_coefficient = entropy
        self.model.train()
        buffer, costs, ids = RolloutBuffer(), [], []
        start = time.perf_counter()
        for _ in range(self.episodes_per_update):
            instance = self.training_instances[self.day_sampler.next_index()]
            schedule, _ = self._policy_episode(instance, buffer=buffer)
            costs.append(schedule.total_tardiness)
            ids.append(instance.instance_id)
        self._check_budget()
        buffer.finish(self.cfg.ppo.gamma, self.cfg.ppo.gae_lambda)
        stats = self.ppo.update(buffer)
        if not np.isfinite(list(stats.values())).all():
            raise FloatingPointError('non-finite PPO diagnostics')
        # A budget-limited optimizer call still records only actual completed steps.
        self.global_update += 1
        self._log('ppo_update', sampled_days=ids, complete_rollout_days=len(ids), transitions=len(buffer),
                  rollout_tardiness_mean=float(np.mean(costs)), learning_rate=lr,
                  entropy_coefficient=entropy, update_seconds=time.perf_counter() - start, **stats)
        self._save()
        if self.global_update % int(self.cfg.evaluation.get('every_updates', 10)) == 0:
            self._monitor()
            self._save()

    def train(self):
        if self.phase == 'complete':
            path = self.cfg.results_dir / 'training_summary.json'
            if path.exists():
                result = json.loads(path.read_text(encoding='utf-8'))
                if (result.get('status') != self.terminal_status or result.get('updates') != self.global_update or
                        result.get('bc_epochs_completed') != self.bc_cursor.epoch or
                        result.get('dataset_approval') != self.data_approval):
                    raise ValueError('terminal summary differs from completed checkpoint')
                return result
            if self.budget.state['session_start_utc'] is not None:
                self.budget.close_session()
            result = self._training_summary(self.terminal_status)
            _write(path, result)
            return result
        self.budget.begin_session()
        status = 'complete'
        self._log('run_start', train_instances=len(self.training_instances), validation_instances=len(self.validation_instances),
                  device=str(self.device), dataset_approval=self.data_approval)
        try:
            if self.phase == 'teacher_initialization':
                self._initialize_teachers()
            if self.phase == 'imitation':
                self._imitation()
            while self.phase == 'ppo' and self.global_update < self.total_updates:
                self._ppo_update()
                if self.no_improvement >= self.cfg.runtime.early_stop_patience_evaluations:
                    status = 'early_stopped'
                    break
            self.phase, self.terminal_status = 'complete', status
            self._save()
        except ImitationBudgetExpired:
            status = 'time_limit'
            self._log('budget_stop', partial_operation_discarded=True)
            # Optimizer exceptions deliberately retain the previous atomic checkpoint;
            # clean budget boundaries can safely save their completed state/cursors.
            self._save()
        except Exception as exc:
            self._log('run_failure', error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            self.budget.close_session()
        result = self._training_summary(status)
        _write(self.cfg.results_dir / 'training_summary.json', result)
        self._log('run_end', **result)
        return result

    def _training_summary(self, status):
        return {'status': status, 'updates': self.global_update, 'bc_epochs_completed': self.bc_cursor.epoch,
                  'teacher_days_completed': self.teacher_cursor,
                  'best_validation_tardiness': self.best_score if np.isfinite(self.best_score) else None,
                  'cumulative_seconds': self.budget.elapsed_seconds(), 'budget_limit_seconds': self.budget.limit,
                  'budget_stop_delay_seconds': max(0., self.budget.elapsed_seconds() - self.budget.limit),
                  'convergence_claim': False, 'dataset_approval': self.data_approval}
