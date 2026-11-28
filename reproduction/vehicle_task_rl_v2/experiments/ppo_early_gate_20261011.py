"""One frozen TRAIN early-action gate; never launches PPO training."""
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments.critic_probe.runner import atomic_json
from experiments.critic_probe.trajectory import (
    configure_determinism, load_day_verified, load_frozen_parent, sha,
)
from experiments.ppo_action_branch_audit_20261010 import branch_pair
from experiments.ppo_early_signal_20261011 import HARD_DAYS, screen_pairs, selected_steps

RUN = 'ppo_early_feedback_20261011'
EPOCH = 1791660300
DEADLINE = 1791674700
RESERVE = 1200
PARENT_SHA = '4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3'


def validate_panel(inputs, initial_days):
    ids = [f'train-{n}-{i:03d}' for n in (60, 80, 100) for i in range(4)]
    entries = inputs.get('entries', [])
    if (inputs.get('training_ids') != ids or
            [x.get('instance_id') for x in entries] != ids or
            inputs.get('parent_hash') != PARENT_SHA or
            len(initial_days) != 12 or
            [x.get('instance_id') for x in initial_days] != ids):
        raise ValueError('Frozen TRAIN12/BC parent identity differs')
    hard = []
    for day in initial_days:
        cost = day.get('total_tardiness')
        if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
            raise ValueError('Finite BC TRAIN tardiness required')
        if cost > 0:
            hard.append(day['instance_id'])
    if tuple(hard) != HARD_DAYS:
        raise ValueError('Predeclared hard days differ from frozen BC TRAIN')
    return hard


def validate_bc_receipt(report, summary, report_sha256):
    # The finalized prior summary seals a report produced before its global exit.
    # Its inner `complete=False` is the old pending-publication state, not BC data failure.
    if (report.get('training_complete') is not True or
            any(summary.get(key) is not True for key in (
                'complete', 'training_complete', 'safety_verified',
                'owner_exit_verified', 'coordinator_exit_verified')) or
            summary.get('report_sha256') != report_sha256):
        raise ValueError('Frozen BC report lacks finalized sealed summary')
    return True


def screen_row(pair):
    if pair.get('complete') is not True or pair.get('instance_id') not in HARD_DAYS:
        raise ValueError('Complete frozen hard TRAIN pair required')
    row = dict(instance_id=pair['instance_id'], scale=pair.get('scale'),
               step=pair.get('step'), complete=True)
    if (type(row['scale']) is not int or type(row['step']) is not int or
            row['scale'] != int(row['instance_id'].split('-')[1]) or
            row['step'] not in selected_steps(row['scale'])):
        raise ValueError('Unexpected scale or early step')
    for side in ('original', 'alternative'):
        branch = pair.get(side)
        if type(branch) is not dict or branch.get('complete') is not True:
            raise ValueError('Both continuations must be complete')
        cost, finish = branch.get('total_tardiness'), branch.get('makespan')
        if (type(cost) not in (int, float) or type(finish) not in (int, float) or
                not math.isfinite(cost) or not math.isfinite(finish) or
                cost < 0 or not 0 <= finish <= 720):
            raise ValueError('Finite nonnegative cost and 720 certificate required')
        row[f'{side}_tardiness'] = float(cost)
    return row


def _frozen_hashes(paths):
    return {str(Path(path).resolve()): sha(path) for path in paths}


def run(root):
    from experiments import ppo_gradient_components_20261009 as cached
    from experiments.ppo_update_attribution import lifecycle as lifecycle
    from vehicle_task_rl.config import ExperimentConfig
    from vehicle_task_rl.synthetic.day_audit import load_day_instances

    root = Path(root).resolve()
    diag, out = root / 'diagnostics' / RUN, root / 'results' / RUN / 'gate_preflight_corrected'
    if time.time() >= DEADLINE - RESERVE:
        raise TimeoutError('No new gate computation inside final reserve')
    previous_path = root / 'results' / RUN / 'gate' / 'summary.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    if (previous.get('status') != 'failed' or previous.get('pair_count') != 0 or
            previous.get('training_started') is not False or
            previous.get('error') != 'ValueError: Frozen parent/BC report not complete'):
        raise ValueError('Only zero-pair preflight correction is permitted')
    out.mkdir(parents=True, exist_ok=False)  # Strictly one attempt.
    budget = dict(epoch=EPOCH, deadline=DEADLINE, limit_seconds=DEADLINE-EPOCH,
                  status='running', elapsed_seconds=time.time()-EPOCH,
                  gate_attempts=2, prior_preflight_summary_sha256=sha(previous_path),
                  prior_pair_count=0, training_started=False)
    budget_path = diag / 'gate_preflight_corrected_budget.json'
    atomic_json(budget_path, budget)
    status = dict(status='running', complete=False, pair_count=0, training_started=False)
    atomic_json(out / 'summary.json', status)
    stop = lambda: time.time() >= DEADLINE - RESERVE
    try:
        with lifecycle.RunLock(out):
            inputs_path = root / 'diagnostics' / 'ppo_action_branch_fixed_20261010' / 'input_gate.json'
            gain_path = root / 'results' / 'ppo_mean_center_gain_20261010' / 'gain_report.json'
            gain_summary_path = root / 'results' / 'ppo_mean_center_gain_20261010' / 'summary.json'
            sources = [root / 'experiments' / name for name in (
                'ppo_early_gate_20261011.py', 'ppo_early_signal_20261011.py',
                'ppo_action_branch_audit_20261010.py',
                'ppo_gradient_components_20261009.py')]
            snapshots = _frozen_hashes([inputs_path, gain_path, gain_summary_path, *sources])
            inputs = json.loads(inputs_path.read_text(encoding='utf-8'))
            gain = json.loads(gain_path.read_text(encoding='utf-8'))
            gain_summary = json.loads(gain_summary_path.read_text(encoding='utf-8'))
            hard = validate_panel(inputs, gain['initial']['train']['days'])
            validate_bc_receipt(gain, gain_summary, sha(gain_path))
            if inputs.get('parent_tensor_count') != 66:
                raise ValueError('Frozen parent/BC report not complete')
            for name, digest in inputs['input_hashes'].items():
                if sha(name) != digest:
                    raise ValueError(f'Frozen input changed: {name}')
            cfg = ExperimentConfig.load(root / 'configs' / 'train_day_v2.yaml')
            configure_determinism()
            torch.set_num_threads(2)
            if not torch.cuda.is_available():
                raise RuntimeError('Frozen CUDA branch audit required')
            model, schema, _ = load_frozen_parent(
                cfg, cfg.checkpoints_dir / 'best_validation.pt', PARENT_SHA, 'cuda')
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if len(weights) != 66 or any(not torch.isfinite(v).all() for v in weights.values()):
                raise ValueError('Finite 66-tensor BC parent required')
            rng = torch.get_rng_state().clone()
            cuda_rng = torch.cuda.get_rng_state_all()
            records = [load_day_verified(Path(e['path']), e['sha256']) for e in inputs['entries']]
            if [r['instance_id'] for r in records] != inputs['training_ids']:
                raise ValueError('Frozen cached TRAIN exposure differs')
            days = {d.instance_id: d for d in load_day_instances(cfg.processed_dir, 'train')}
            values, mc = [], []
            for record in records:
                returns = np.array(cached.validate_record(record), dtype=np.float64,
                                   order='C', copy=True)
                mc.extend(returns.tolist())
                values.extend(record['old_values'])
            mc = torch.tensor(mc, dtype=torch.float32)
            values = torch.tensor(values, dtype=torch.float32)
            oldv = cached.normalize_advantages(mc-values)
            zero = cached.normalize_advantages(mc)
            receipt, screen = {}, []
            cursor = 0
            for record in records:
                day_id, n = record['instance_id'], record['scale']
                if day_id in hard:
                    day = days[day_id]
                    cached.replay_selected(day, schema, record, oldv[cursor:cursor+n],
                                           should_stop=stop)
                    for step in selected_steps(n):
                        if stop():
                            raise TimeoutError('Before complete pair')
                        pair = branch_pair(
                            model, day, schema,
                            [tuple(p) for p in record['actions'][:step]],
                            tuple(record['actions'][step]), step=step,
                            cached_mc=float(mc[cursor+step]),
                            cached_value=float(values[cursor+step]),
                            adv_oldv=float(oldv[cursor+step]),
                            adv_zero=float(zero[cursor+step]), should_stop=stop)
                        item = screen_row(pair)
                        name = f'pair-{len(screen):02d}.json'
                        atomic_json(out / name, pair)
                        receipt[name] = sha(out / name)
                        screen.append(item)
                        status['pair_count'] = len(screen)
                        atomic_json(out / 'summary.json', status)
                        print(json.dumps({'event': 'pair_complete', 'count': len(screen),
                                          'elapsed': time.time()-EPOCH}), flush=True)
                cursor += n
            if cursor != 960:
                raise ValueError('Full frozen cached TRAIN panel required')
            gate = screen_pairs(screen)
            if any(not torch.equal(v, weights[k]) for k, v in model.state_dict().items()):
                raise ValueError('Frozen BC weights changed')
            if any(p.grad is not None for p in model.parameters()):
                raise ValueError('Frozen BC gradients changed')
            if (not torch.equal(rng, torch.get_rng_state()) or
                    any(not torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))):
                raise ValueError('Frozen RNG changed')
            if _frozen_hashes([inputs_path, gain_path, gain_summary_path, *sources]) != snapshots:
                raise ValueError('Used source/report identity changed')
            for name, digest in inputs['input_hashes'].items():
                if sha(name) != digest:
                    raise ValueError(f'Frozen input changed after gate: {name}')
            atomic_json(out / 'receipt.json', dict(
                files=receipt, frozen_sources_and_reports=snapshots,
                input_gate_sha256=sha(inputs_path), parent_sha256=PARENT_SHA,
                parent_finite_tensor_count=66, weights_unchanged=True,
                rng_unchanged=True, pair_count=len(screen),
                full_continuation_count=2*len(screen), safe_720=True))
            atomic_json(out / 'gate.json', gate)
            status.update(status='gate_complete', complete=True, passed=gate['passed'],
                          receipt_sha256=sha(out / 'receipt.json'),
                          gate_sha256=sha(out / 'gate.json'), pair_count=24,
                          weights_unchanged=True, safety_verified=True,
                          elapsed_seconds=time.time()-EPOCH)
            atomic_json(out / 'summary.json', status)
            budget.update(status='gate_complete', elapsed_seconds=time.time()-EPOCH)
            atomic_json(budget_path, budget)
            return 0
    except BaseException as exc:
        status.update(status='failed', complete=False,
                      error=f'{type(exc).__name__}: {exc}', passed=False)
        atomic_json(out / 'summary.json', status)
        budget.update(status='failed', elapsed_seconds=time.time()-EPOCH)
        atomic_json(budget_path, budget)
        raise


if __name__ == '__main__':
    raise SystemExit(run(Path(__file__).resolve().parents[1]))
