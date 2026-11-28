"""Critic-only optimization with fixed full-pool daily balancing."""
import copy
import io
import hashlib
import json
import random
import os
import shutil
import subprocess
from pathlib import Path
import time

import numpy as np
import torch

from .core import assert_frozen, freeze_for_critic, day_weights, evaluate_values, split_training_days, evaluate_gate
from .trajectory import sha, save_day_atomic, load_day_verified, load_frozen_parent, collect_day, REWARD_SCALE, configure_determinism
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.training.day_entrypoint import RunLock
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.synthetic.day_audit import load_day_instances


def _arrays(records):
    if not records or len({r['instance_id'] for r in records}) != len(records):
        raise ValueError('Empty or duplicate trajectory pool')
    for record in records:
        if (not record['complete'] or len(record['returns']) == 0 or
                len(record['features']) != len(record['returns']) or
                any(not torch.isfinite(record[k]).all() for k in ('features', 'returns'))):
            raise ValueError('Incomplete or nonfinite trajectory pool')
    return (torch.cat([r['features'] for r in records]), torch.cat([r['returns'] for r in records]),
            [r['instance_id'] for r in records for _ in r['returns']],
            [r['scale'] for r in records for _ in r['returns']])


def fit_critic_epoch(model, optimizer, records, *, allowed_fit_ids, epoch, seed, baseline, should_stop):
    if {r['instance_id'] for r in records} != set(allowed_fit_ids):
        raise ValueError('Only exactly the allowed fit pool may enter gradients')
    allowed = {id(p) for p in model.critic.parameters()}
    if any(id(p) not in allowed for g in optimizer.param_groups for p in g['params']):
        raise ValueError('Optimizer includes noncritic parameters')
    assert_frozen(model, baseline)
    features, targets, ids, _ = _arrays(records)
    device = next(model.critic.parameters()).device
    weights = torch.tensor(day_weights(ids), dtype=targets.dtype)
    order = np.random.default_rng(seed + epoch).permutation(len(targets))
    previous_model = copy.deepcopy(model.critic.state_dict())
    previous_optimizer = copy.deepcopy(optimizer.state_dict())
    loss_sum, steps, covered = 0., 0, 0
    try:
        for start in range(0, len(order), 32):
            if should_stop():
                raise TimeoutError('Incomplete epoch discarded')
            indices = torch.tensor(order[start:start + 32].copy())
            optimizer.zero_grad(set_to_none=True)
            predicted = model.critic(features[indices].to(device)).flatten()
            loss = (weights[indices].to(device) * (predicted - targets[indices].to(device)) ** 2).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite critic loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.critic.parameters()):
                raise ValueError('Nonfinite critic gradient')
            norm = torch.nn.utils.clip_grad_norm_(model.critic.parameters(), .5, error_if_nonfinite=True)
            if not torch.isfinite(norm):
                raise ValueError('Nonfinite critic gradient')
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.critic.parameters()):
                raise ValueError('Nonfinite updated critic')
            loss_sum += float(loss.detach().cpu()) * len(indices)
            steps += 1
            covered += len(indices)
        assert_frozen(model, baseline)
        if should_stop():
            raise TimeoutError('Epoch exceeded budget before commit')
    except BaseException:
        model.critic.load_state_dict(previous_model)
        optimizer.load_state_dict(previous_optimizer)
        optimizer.zero_grad(set_to_none=True)
        raise
    return {'epoch': epoch, 'complete': True, 'optimized_states': covered, 'coverage': covered / len(targets),
            'optimizer_steps': steps, 'loss': loss_sum / covered,
            'order_hash': hashlib.sha256(order.tobytes()).hexdigest()}


def constant_baseline(fit_records):
    _, targets, ids, _ = _arrays(fit_records)
    return float(np.mean(day_weights(ids) * targets.numpy().astype(np.float64)))


def score_records(model, records, *, constant=None, old=False):
    features, targets, ids, scales = _arrays(records)
    if constant is not None:
        predicted = np.full(len(targets), constant)
    elif old:
        predicted = torch.cat([r['old_values'] for r in records]).numpy()
    else:
        device = next(model.critic.parameters()).device
        with torch.no_grad():
            predicted = torch.cat([model.critic(batch.to(device)).flatten().cpu()
                                   for batch in features.split(32)]).numpy()
    return evaluate_values(targets.numpy(), predicted, ids, scales)


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def check_fresh(results, checkpoints, cache=None, snapshots=None):
    permitted = {'run.lock', 'stdout.log', 'stderr.log'}
    if Path(results).exists() and any(p.name not in permitted for p in Path(results).iterdir()):
        raise ValueError('Existing probe requires explicit resume; cannot reset')
    for folder in (checkpoints, cache, snapshots):
        if folder is not None and Path(folder).exists() and any(Path(folder).iterdir()):
            raise ValueError('Unknown existing probe output; cannot overwrite')


def save_probe_checkpoint(path, state):
    """Immutable generations, with latest.pt as the single atomic commit pointer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    generation = path.parent / f'generation-{digest[:16]}.pt'
    if generation.exists():
        if sha(generation) != digest:
            raise ValueError('Checkpoint generation checksum mismatch')
    else:
        temporary = path.parent / f'pending-{time.time_ns()}.tmp'
        with temporary.open('xb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(generation)
    save_day_atomic(path, {'format': 1, 'generation': generation.name, 'sha256': digest})
    return sha(path)


def load_probe_checkpoint(path):
    path = Path(path)
    pointer = torch.load(path, map_location='cpu', weights_only=False)
    if (set(pointer) != {'format', 'generation', 'sha256'} or pointer['format'] != 1 or
            pointer['generation'] != f"generation-{pointer['sha256'][:16]}.pt" or
            len(pointer['sha256']) != 64 or any(c not in '0123456789abcdef' for c in pointer['sha256'])):
        raise ValueError('Invalid checkpoint commit pointer checksum')
    generation = path.parent / pointer['generation']
    return load_day_verified(generation, pointer['sha256'])


def prepare_budget(path, limit, *, resume_elapsed=None):
    if resume_elapsed is not None and not Path(path).is_file():
        raise ValueError('Missing cumulative budget on resume')
    budget = RunBudget(path, limit)
    if resume_elapsed is not None and (not np.isfinite(resume_elapsed) or resume_elapsed < 0 or
                                      budget.elapsed_seconds() + 1e-6 < resume_elapsed):
        raise ValueError('Cumulative budget rolled back')
    return budget


def require_identity(expected, actual):
    if expected != actual:
        raise ValueError('Probe identity changed; do not bypass verification')


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    if set(state) != {'python', 'numpy', 'torch', 'cuda'}:
        raise ValueError('Invalid RNG state keys')
    if (not isinstance(state['torch'], torch.Tensor) or state['torch'].dtype != torch.uint8 or
            state['torch'].shape != torch.get_rng_state().shape):
        raise ValueError('Invalid CPU RNG state')
    if len(state['cuda']) != (torch.cuda.device_count() if torch.cuda.is_available() else 0):
        raise ValueError('RNG CUDA device count changed')
    for saved, current in zip(state['cuda'], torch.cuda.get_rng_state_all() if state['cuda'] else []):
        if saved.dtype != torch.uint8 or saved.shape != current.shape:
            raise ValueError('Invalid CUDA RNG state')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def validate_checkpoint(state, *, total_days, epochs):
    if state['phase'] == 'terminal':
        raise ValueError('Probe is terminal; no resume training')
    if state['phase'] not in {'collect', 'baseline', 'fit', 'final_score', 'safety'}:
        raise ValueError('Invalid phase')
    if (type(state['epoch']) is not int or not 0 <= state['epoch'] <= epochs or
            len(state['history']) != state['epoch'] or len(state['collected']) > total_days or
            len({r['instance_id'] for r in state['collected']}) != len(state['collected'])):
        raise ValueError('Invalid committed cursor')
    if state['phase'] != 'collect' and len(state['collected']) != total_days:
        raise ValueError('Incomplete day coverage outside collection')
    if state['phase'] in {'final_score', 'safety'} and state['epoch'] != epochs:
        raise ValueError('Incomplete epoch coverage before final score')


def _file_hashes(root, paths):
    return {str(Path(p).resolve()): sha(p) for p in paths}


def data_tree_identity(data):
    # The approved seal used PowerShell zh-CN collation, not Python ordinal sorting.
    # Preserve that algorithm exactly; never substitute a newly convenient seal.
    executable = shutil.which('pwsh') or shutil.which('powershell')
    if executable is None:
        raise RuntimeError('Original PowerShell hash ordering is unavailable')
    script = """[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[System.Threading.Thread]::CurrentThread.CurrentCulture = [System.Globalization.CultureInfo]::GetCultureInfo('zh-CN')
$root = $env:CRITIC_PROBE_DATA_ROOT
$paths = @(Get-ChildItem -LiteralPath $root -Recurse -File | Sort-Object FullName | ForEach-Object { $_.FullName })
ConvertTo-Json -InputObject $paths -Compress
"""
    output = subprocess.run([executable, '-NoProfile', '-NonInteractive', '-Command', script],
        env={**os.environ, 'CRITIC_PROBE_DATA_ROOT': str(Path(data).resolve())},
        capture_output=True, text=True, encoding='utf-8', check=True, timeout=60)
    paths = [Path(p) for p in json.loads(output.stdout)]
    root = Path(data).resolve()
    if any(not p.resolve().is_relative_to(root) for p in paths):
        raise ValueError('Data identity path escape')
    rows = [{'path': p.relative_to(root).as_posix(), 'sha256': sha(p).upper()} for p in paths]
    aggregate = hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    return rows, aggregate


def capture_identity(config):
    root = Path(config['project_root'])
    base = root / 'snapshots/ppo_stage_20261006'
    verified = {}
    for name, count in [('source_after_hashes.json', 154), ('protected_inputs_hashes.json', 1321),
                        ('parent_artifact_hashes.json', 21)]:
        rows = json.loads((base / name).read_text(encoding='utf-8'))
        if len(rows) != count:
            raise ValueError('Protected manifest count changed')
        for row in rows:
            path = Path(row['path'])
            if not path.is_absolute():
                path = root / path
            actual = sha(path)
            if actual.upper() != row['sha256'].upper():
                raise ValueError(f'Protected file changed: {path}')
            verified[str(path.resolve())] = actual
        verified[str(base / name)] = sha(base / name)
    data = root / 'data/synthetic/real_templates_day_v2'
    rows, aggregate = data_tree_identity(data)
    if len(rows) != 2223 or aggregate != config['data_hash']:
        raise ValueError(f'Frozen data tree differs: {len(rows)} files, {aggregate}')
    files = [root / 'experiments/critic_warmup_probe.py', root / config['config_path'],
             *sorted((root / 'experiments/critic_probe').glob('*.py')),
             root / 'tests/day/test_critic_probe_core.py', root / 'tests/day/test_critic_probe_lifecycle.py']
    old_runs = [root / folder / run for folder in ('results', 'checkpoints')
                for run in ('real_template_day_v2_20261005', 'real_template_day_v2_ppo_20261006')]
    old_artifacts = _file_hashes(root, [p for directory in old_runs for p in directory.rglob('*') if p.is_file()])
    parent = root / 'checkpoints/real_template_day_v2_20261005/best_validation.pt'
    if sha(parent) != config['parent_hash']:
        raise ValueError('Approved parent hash changed')
    return {'config': config, 'new_source': _file_hashes(root, files), 'protected': verified,
            'old_artifacts': old_artifacts, 'data_hash': aggregate, 'data_files': rows,
            'parent': sha(parent)}


class ProbeRunner:
    def __init__(self, config, device, resume=None, *, finish_only=False):
        self.config, self.device = config, device
        self.root = Path(config['project_root'])
        self.results = self.root / config['results_dir']
        self.checkpoints = self.root / config['checkpoints_dir']
        self.cache = self.root / config['cache_dir']
        self.snapshots = self.root / config['snapshots_dir']
        for folder in (self.results, self.checkpoints, self.cache, self.snapshots):
            if folder.resolve() != folder.absolute() or not folder.resolve().is_relative_to(self.root.resolve()):
                raise ValueError('Probe output alias or path escape')
        self.resume = None if resume is None else Path(resume).resolve()
        self.finish_only = finish_only
        if finish_only and self.resume is None:
            raise ValueError('finish-only requires the committed checkpoint')
        if self.resume is not None and self.resume != (self.checkpoints / 'latest.pt').resolve():
            raise ValueError('Only this probe latest.pt may resume')

    def _log(self, event, **fields):
        row = {'time_utc': time.time(), 'event': event, 'elapsed_seconds': self.budget.elapsed_seconds(), **fields}
        with (self.results / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)

    def _save(self):
        assert_frozen(self.model, self.frozen)
        self.state.update(model_state={n: t.detach().cpu().clone() for n, t in self.model.state_dict().items()},
            optimizer_state=self.optimizer.state_dict(), rng=capture_rng(),
            identity=self.identity, split=self.split, budget_elapsed=self.budget.elapsed_seconds(),
            budget_limit=self.budget.limit)
        save_probe_checkpoint(self.checkpoints / 'latest.pt', self.state)

    def _records(self):
        return [load_day_verified(self.cache / row['file'], row['sha256']) for row in self.state['collected']]

    def run(self):
        with RunLock(self.results, resume=self.resume is not None):
            if (self.results / 'failure.json').exists():
                raise ValueError('Probe is failed terminal; training resume refused')
            state = None
            if self.resume is None:
                check_fresh(self.results, self.checkpoints, self.cache, self.snapshots)
            else:
                state = load_probe_checkpoint(self.resume)
                if self.finish_only:
                    if (state['phase'] not in {'terminal', 'safety'} or state['epoch'] != self.config['epochs'] or
                            len(state['collected']) != 300 or state['after'] is None):
                        raise ValueError('finish-only may only repair final publication; no training')
                else:
                    validate_checkpoint(state, total_days=300, epochs=self.config['epochs'])
                if state['identity']['execution']['device'] != str(torch.device(self.device)):
                    raise ValueError('Resume execution device changed')
            self.budget = prepare_budget(self.results / 'budget.json', self.config['limit_seconds'],
                resume_elapsed=None if state is None else state['budget_elapsed'])
            self.budget.begin_session()
            summary = None
            try:
                summary = self._run(state)
                self.state['phase'] = 'terminal'
                self.state['summary'] = summary
                self._save()  # all heavy checkpoint publication is inside the cumulative clock
            except BaseException as exc:
                atomic_json(self.results / 'error.json', {'type': type(exc).__name__, 'error': str(exc),
                                                         'elapsed_seconds': self.budget.elapsed_seconds()})
                if isinstance(exc, (ValueError, AssertionError)):
                    atomic_json(self.results / 'failure.json', {'status': 'failed', 'gate': 'failed',
                        'reason': str(exc), 'last_safe_checkpoint_preserved': True, 'automatic_ppo': False})
                    (self.results / '失败说明.md').write_text(
                        '# 诊断安全失败\n\n安全校验未通过：' + str(exc) +
                        '\n最后安全检查点和原始日志保留；禁止恢复训练，不自动PPO。\n', encoding='utf-8')
                raise
            finally:
                self.budget.close_session()
            # Reports precede the terminal commit: interruption can only repeat publishing,
            # never fitting. Reconcile against the closed authoritative budget.
            summary['elapsed_seconds'] = self.budget.elapsed_seconds()
            summary['budget_closed'] = True
            if self.budget.expired():
                summary['status'] = 'partial'
                summary['gate'] = {'status': 'partial', 'reason': 'Closed budget exhausted'}
            write_report(self.results, summary)
            atomic_json(self.results / 'final_gate.json', {'gate': summary['gate'], 'status': summary['status'],
                'closed_elapsed_seconds': summary['elapsed_seconds'], 'checkpoint_hash': sha(self.checkpoints / 'latest.pt')})
            return summary

    def work_expired(self):
        return self.budget.elapsed_seconds() >= self.budget.limit - self.shutdown_reserve

    def _capture_identity(self):
        identity = capture_identity(self.config)
        identity['execution'] = {'device': str(torch.device(self.device)),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
            'cuda_device_index': torch.cuda.current_device() if str(self.device).startswith('cuda') else None,
            'gpu_names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
        return identity

    def _ownership(self, resume):
        owner = {'run': self.config['run'], 'config': self.config, 'execution': self.identity['execution']}
        for folder in (self.results, self.checkpoints, self.cache, self.snapshots):
            folder.mkdir(parents=True, exist_ok=True)
            marker = folder / 'owner.json'
            if resume:
                require_identity(json.loads(marker.read_text(encoding='utf-8')), owner)
            elif marker.exists():
                raise ValueError('Existing output ownership marker')
            else:
                atomic_json(marker, owner)

    def _run(self, state):
        startup_start = time.monotonic()
        configure_determinism()
        torch.set_num_threads(2)
        self.identity = self._capture_identity()
        parent_cfg = ExperimentConfig.load(self.root / 'configs/train_day_v2.yaml')
        if parent_cfg.normalized_hash != self.config['parent_config_hash']:
            raise ValueError('Parent configuration identity changed')
        self.model, self.schema, approval = load_frozen_parent(parent_cfg,
            parent_cfg.checkpoints_dir / 'best_validation.pt', self.config['parent_hash'], self.device)
        self.frozen = freeze_for_critic(self.model)
        days = load_day_instances(parent_cfg.processed_dir, 'train')
        self.split = split_training_days(days, self.config['seed'])
        self.identity['split'] = self.split
        self.identity['approval'] = approval
        self.shutdown_reserve = min(self.budget.limit / 2, max(180., 2 * (time.monotonic() - startup_start) + 30.))
        self._ownership(state is not None)
        self.optimizer = torch.optim.Adam(self.model.critic.parameters(), lr=self.config['learning_rate'])
        if state is not None:
            require_identity(state['identity'], self.identity)
            require_identity(state['split'], self.split)
            if state['budget_limit'] != self.budget.limit:
                raise ValueError('Checkpoint budget limit differs')
            if any(not torch.isfinite(t).all() for t in state['model_state'].values()):
                raise ValueError('Nonfinite checkpoint')
            self.model.load_state_dict(state['model_state'], strict=True)
            assert_frozen(self.model, self.frozen)
            self.optimizer.load_state_dict(state['optimizer_state'])
            restore_rng(state['rng'])
            self.state = state
            self._records()  # every committed cache hash verified before continuing
        else:
            self.state = {'phase': 'collect', 'collected': [], 'epoch': 0, 'history': [], 'before': None,
                          'constant': None, 'after': None}
            atomic_json(self.results / 'identity.json', self.identity)
            atomic_json(self.snapshots / 'source_before.json', self.identity['new_source'])
            for source in self.identity['new_source']:
                relative = Path(source).relative_to(self.root)
                destination = self.snapshots / 'source_before' / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
            self._save()
        by_id = {d.instance_id: d for d in days}
        day_order = sorted(by_id)
        if [r['instance_id'] for r in self.state['collected']] != day_order[:len(self.state['collected'])]:
            raise ValueError('Committed day cursor is not the fixed day order')
        partial = False
        try:
            if self.state['phase'] == 'collect':
                for index in range(len(self.state['collected']), len(day_order)):
                    record = collect_day(by_id[day_order[index]], self.model, self.schema,
                        seed=self.config['seed'] + index, should_stop=self.work_expired)
                    if self.work_expired():
                        raise TimeoutError('Day exceeded budget before commit')
                    filename = f'day-{index:03}.pt'
                    existing = self.cache / filename
                    if existing.exists():
                        # Only a prior interrupted attempt in this owned run may leave this orphan.
                        if state is None:
                            raise ValueError('Unknown existing trajectory file')
                        archive = self.cache / 'orphans'
                        archive.mkdir(exist_ok=True)
                        existing.replace(archive / f'{time.time_ns()}-{filename}')
                    digest = save_day_atomic(self.cache / filename, record)
                    self.state['collected'].append({'instance_id': record['instance_id'], 'file': filename, 'sha256': digest})
                    self._save()
                    self._log('day_complete', days=index + 1, total_tardiness_min=record['total_tardiness_min'])
                self.state['phase'] = 'baseline'
                self._save()
            records = self._records()
            fit = [r for r in records if r['instance_id'] in self.split['fit']]
            diagnostic = [r for r in records if r['instance_id'] in self.split['diagnostic']]
            if self.state['phase'] == 'baseline':
                if self.work_expired():
                    raise TimeoutError('Budget exhausted before baseline')
                constant = constant_baseline(fit)
                self.state['constant_value'] = constant
                self.state['before'] = score_records(self.model, diagnostic, old=True)
                self.state['constant'] = score_records(self.model, diagnostic, constant=constant)
                self.state['phase'] = 'fit'
                self._save()
                self._log('baseline', before=self.state['before'], constant=self.state['constant'])
            if self.state['phase'] == 'fit':
                for epoch in range(self.state['epoch'] + 1, self.config['epochs'] + 1):
                    report = fit_critic_epoch(self.model, self.optimizer, fit,
                        allowed_fit_ids=tuple(self.split['fit']), epoch=epoch, seed=self.config['seed'],
                        baseline=self.frozen, should_stop=self.work_expired)
                    self.state['epoch'] = epoch
                    self.state['history'].append(report)
                    self._save()
                    self._log('epoch_complete', **report)
                self.state['phase'] = 'final_score'
                self._save()
            if self.state['phase'] == 'final_score':
                if self.work_expired():
                    raise TimeoutError('Budget exhausted before final score')
                self.state['after'] = score_records(self.model, diagnostic)
                self.state['phase'] = 'safety'
                self._save()
        except TimeoutError:
            partial = True
        assert_frozen(self.model, self.frozen)
        final_identity = self._capture_identity()
        final_identity['split'], final_identity['approval'] = self.split, approval
        require_identity(self.identity, final_identity)
        records = self._records()
        complete = (not partial and not self.budget.expired() and len(records) == 300 and
                    self.state['epoch'] == 10 and self.state['after'] is not None)
        gate = evaluate_gate(self.state['before'], self.state['after'], self.state['constant'],
                             safety_ok=True, complete=complete)
        summary = {'status': 'complete' if complete else 'partial', 'gate': gate,
            'collected_days': len(records), 'fit_days': len(self.split['fit']), 'diagnostic_days': len(self.split['diagnostic']),
            'fit_states': sum(len(r['returns']) for r in records if r['instance_id'] in self.split['fit']),
            'diagnostic_states': sum(len(r['returns']) for r in records if r['instance_id'] in self.split['diagnostic']),
            'epochs': self.state['epoch'], 'history': self.state['history'],
            'before': self.state['before'], 'after': self.state['after'], 'constant': self.state['constant'],
            'reward_scale_min': REWARD_SCALE, 'frozen_actor_encoder_equal': True,
            'old_source_protected_parent_data_unchanged': True, 'elapsed_seconds': self.budget.elapsed_seconds(),
            'limit_seconds': self.budget.limit, 'automatic_ppo': False, 'convergence_claim': False}
        atomic_json(self.snapshots / 'source_after.json', final_identity['new_source'])
        for source in final_identity['new_source']:
            destination = self.snapshots / 'source_after' / Path(source).relative_to(self.root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        atomic_json(self.results / 'safety_audit.json', {'unchanged': True,
            'protected_count': 1321, 'source_count': 154, 'data_count': 2223,
            'old_artifact_count': len(final_identity['old_artifacts']), 'data_hash': final_identity['data_hash']})
        write_report(self.results, summary)
        self._log('terminal', status=summary['status'], gate=gate)
        return summary


def write_report(root, summary):
    root = Path(root)
    atomic_json(root / 'summary.json', summary)
    lines = ['# 价值头预热诊断报告', '', f"流程状态：{summary['status']}；诊断门槛：{summary['gate']['status']}。",
        f"完整轨迹日：{summary['collected_days']}/300；完整拟合轮：{summary['epochs']}/10。",
        f"累计用时：{summary['elapsed_seconds']:.3f}/{summary['limit_seconds']:.0f}秒。", '',
        '父BC4动作策略和共享图编码器被冻结；仅优化critic头。正式验证/测试不参与本诊断拟合或选择。', '',
        '|预测器|日均衡MSE（归一化回报）|RMSE折算分钟|加权解释方差|', '|---|---:|---:|---:|']
    for label, key in [('父critic', 'before'), ('拟合常数', 'constant'), ('预热critic', 'after')]:
        metric = summary[key]
        if metric is not None:
            lines.append(f"|{label}|{metric['weighted_mse']:.8f}|{metric['weighted_mse'] ** .5 * REWARD_SCALE:.3f}|{metric['weighted_explained_variance']}|")
    lines += ['', '完整指标、每规模误差、真实优化步数和冻结证据见summary.json及safety_audit.json。',
              '通过只说明固定BC策略下的价值预测改善，不代表PPO或调度拖期提升；不自动继续PPO。',
              '未通过或部分完成均不能当成成功。合成留出不是部署证明。']
    path = root / '中文诊断报告.md'
    temporary = path.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    temporary.replace(path)
