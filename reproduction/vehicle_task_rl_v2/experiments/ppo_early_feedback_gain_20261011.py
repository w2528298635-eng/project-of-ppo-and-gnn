"""Single gated six-update PPO A/B; no resume, best selection or TEST use."""
import argparse
import copy
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import torch

from experiments import ppo_progress_batch_probe_20261009 as p
from experiments import ppo_actor_baseline_gain_20261010 as old_gain
from experiments import ppo_campaign_20261010 as owned
from experiments import ppo_action_branch_audit_20261010 as branch
from experiments.critic_probe.runner import atomic_json, save_probe_checkpoint, load_probe_checkpoint
from experiments.critic_probe.trajectory import sha, configure_determinism, load_frozen_parent
from experiments.ppo_early_gate_20261011 import (
    DEADLINE, EPOCH, PARENT_SHA, RUN, screen_row,
)
from experiments.ppo_early_signal_20261011 import inject_advantages
from experiments.ppo_progress_kernel_20261009 import ProgressPPO
from experiments.ppo_update_attribution import lifecycle as l
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.graph.state_graph import build_state_graph, build_state_graph_template
from vehicle_task_rl.synthetic.day_audit import load_day_instances
from vehicle_task_rl.training.teachers import pair_action_index

SEED = 11101001
NAMES = ('control', 'early_feedback')
RESERVE = 1200
ORIGINAL_COLLECT = p.collect_days
_REFERENCE = None
_SIGNAL_OUT = None


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def hashes(paths):
    return {str(Path(path).resolve()): sha(path) for path in paths}


def source_paths(root):
    root = Path(root)
    return [root / 'experiments' / name for name in (
        'ppo_early_signal_20261011.py', 'ppo_early_gate_20261011.py',
        'ppo_early_feedback_gain_20261011.py',
        'ppo_action_branch_audit_20261010.py',
        'ppo_progress_batch_probe_20261009.py',
        'ppo_progress_kernel_20261009.py',
        'ppo_actor_baseline_gain_20261010.py',
    )] + [root / 'tests/day' / name for name in (
        'test_ppo_early_signal_20261011.py',
        'test_ppo_early_gate_20261011.py',
        'test_ppo_early_feedback_gain_20261011.py',
    )]


def validate_launch(summary, gate, receipt, *, now):
    if not math.isfinite(now) or now < EPOCH or now >= DEADLINE-RESERVE:
        raise TimeoutError('No formal computation inside closing reserve')
    if (summary.get('complete') is not True or summary.get('passed') is not True or
            summary.get('pair_count') != 24 or summary.get('safety_verified') is not True or
            summary.get('weights_unchanged') is not True or
            summary.get('training_started') is not False or
            gate.get('passed') is not True or gate.get('pairs_completed') != 24 or
            gate.get('non_tie_pairs', 0) < 6 or gate.get('informative_days', 0) < 4 or
            gate.get('informative_scales', 0) < 2 or
            receipt.get('pair_count') != 24 or
            receipt.get('full_continuation_count') != 48 or
            receipt.get('safe_720') is not True or
            receipt.get('weights_unchanged') is not True or
            receipt.get('rng_unchanged') is not True or
            receipt.get('parent_finite_tensor_count') != 66):
        raise ValueError('Complete safe predeclared action-feedback gate required')
    return True


def online_pair(reference, day, schema, prefix, original, step, stop):
    if (day.split != DatasetSplit.TRAIN or len(prefix) != step or
            step not in (0, day.n_tasks//20, day.n_tasks//10) or
            stop()):
        raise ValueError('Only complete early TRAIN prefix allowed')
    reference.eval()
    with torch.no_grad():
        env, obs, _ = branch.restore_prefix(day, prefix, stop)
        signature = branch.state_signature(env)
        template = build_state_graph_template(day, schema)
        graph = build_state_graph(day, obs, schema, 5, template=template,
                                  action_time_features=True)
        if not np.array_equal(graph.action_pairs, env.feasible_actions()):
            raise ValueError('Frozen candidate order changed')
        chosen = pair_action_index(env, original)
        logits, value = reference(graph.to(next(reference.parameters()).device))
        if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
            raise ValueError('Nonfinite frozen BC distribution')
        alt = branch.alternative_index(logits.detach().cpu().numpy().reshape(-1), chosen)
        alternative = tuple(map(int, graph.action_pairs[alt]))
        original_path = branch.continuation(reference, day, schema, prefix, original,
                                            template, signature, stop)
        alternative_path = branch.continuation(reference, day, schema, prefix, alternative,
                                               template, signature, stop)
        row = dict(instance_id=day.instance_id, scale=day.n_tasks, step=step,
                   complete=True, original=original_path,
                   alternative=alternative_path)
        costs = screen_row(row)
        return dict(**costs, original_action=list(original),
                    alternative_action=list(alternative),
                    original_probability=float(torch.softmax(logits.reshape(-1), 0)[chosen]),
                    alternative_probability=float(torch.softmax(logits.reshape(-1), 0)[alt]),
                    frozen_bc_continuation=True, not_exact_Q=True)


def collect_days(model, bank, schema, indices, *, seed, ordinal, arm,
                 should_stop=lambda: False):
    buffer, rows = ORIGINAL_COLLECT(model, bank, schema, indices, seed=seed,
                                    ordinal=ordinal, arm=arm, should_stop=should_stop)
    if arm == 'early_feedback':
        if _REFERENCE is None or _SIGNAL_OUT is None or len(indices) != 16:
            raise ValueError('Frozen reference and sixteen complete days required')
        days = [bank[i] for i in indices]
        def oracle(day, prefix, original, step):
            return online_pair(_REFERENCE, day, schema, prefix, original, step, should_stop)
        evidence = inject_advantages(buffer, days, rows, oracle,
                                     scale=p.REWARD_SCALE)
        atomic_json(_SIGNAL_OUT / f'signals-block-{ordinal//16+1:04d}.json',
                    dict(seed=seed, ordinal=ordinal, day_ids=[d.instance_id for d in days],
                         replacements=evidence, completed=True,
                         critic_returns_unchanged=True,
                         frozen_reference=True, not_exact_Q=True))
    return buffer, rows


def make_arms(parent, schema, should_stop=lambda: False):
    arms = {}
    for name in NAMES:
        model = copy.deepcopy(parent)
        for parameter in model.parameters():
            parameter.requires_grad_(True)
            parameter.grad = None
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
        policy = ProgressPPO(model, optimizer, schema, order_mode='random',
                             top_k=5, clip_ratio=.2, entropy_coefficient=.01,
                             value_coefficient=.5, max_grad_norm=.5, epochs=4,
                             minibatch_size=32, action_time_features=True,
                             target_kl=.02, full_buffer_diagnostics=True,
                             should_stop=should_stop)
        arms[name] = dict(model=model, optimizer=optimizer, ppo=policy,
                          counts=[0]*12)
    return arms


def publish_pair(results, checkpoints, arms, block, seed, identity):
    if seed != SEED or type(block) is not int or not 0 <= block <= 6 or set(arms) != set(NAMES):
        raise ValueError('Foreign paired checkpoint')
    expected = [identity['episode_plan'][:block*16].count(i) for i in range(12)]
    paths = {name: Path(checkpoints)/name/f'pair-{block:04d}.pt' for name in NAMES}
    for name in NAMES:
        if (paths[name].exists() or arms[name]['counts'] != expected or
                len(arms[name]['model'].state_dict()) != 66 or
                any(not torch.isfinite(v).all() for v in arms[name]['model'].state_dict().values())):
            raise ValueError('Complete finite immutable pair required')
    pointers = {}
    for name in NAMES:
        state = dict(run=RUN, seed=SEED, arm=name, feedback_mode=name,
                     order_mode='random', blocks_completed=block,
                     counts=expected, model_state=arms[name]['model'].state_dict(),
                     optimizer_state=arms[name]['optimizer'].state_dict(),
                     identity=identity, gamma=1., gae_lambda=1.,
                     resume_authorized=False)
        save_probe_checkpoint(paths[name], state)
        pointers[name] = dict(file=paths[name].name, sha256=sha(paths[name]))
    atomic_json(Path(results)/'pair_commit.json',
                dict(seed=SEED, blocks_completed=block, pointers=pointers))


def load_pair(results, checkpoints, seed, identity):
    cursor = read(Path(results)/'pair_commit.json')
    block = cursor.get('blocks_completed')
    if seed != SEED or cursor.get('seed') != SEED or type(block) is not int or not 0 <= block <= 6 or set(cursor.get('pointers', {})) != set(NAMES):
        raise ValueError('Foreign pair cursor')
    expected = [identity['episode_plan'][:block*16].count(i) for i in range(12)]
    states = {}
    for name in NAMES:
        row = cursor['pointers'][name]
        path = Path(checkpoints)/name/row['file']
        if row['file'] != f'pair-{block:04d}.pt' or sha(path) != row['sha256']:
            raise ValueError('Immutable checkpoint seal changed')
        state = load_probe_checkpoint(path)
        if (state.get('run') != RUN or state.get('seed') != SEED or
                state.get('arm') != name or state.get('feedback_mode') != name or
                state.get('blocks_completed') != block or
                state.get('counts') != expected or state.get('identity') != identity or
                state.get('resume_authorized') is not False or
                len(state['model_state']) != 66 or
                any(not torch.isfinite(v).all() for v in state['model_state'].values())):
            raise ValueError('Finite committed pair identity differs')
        states[name] = state
    return states


@contextmanager
def progress_runtime(reference, signal_out):
    global _REFERENCE, _SIGNAL_OUT
    values = dict(RUN=RUN, SEEDS=(SEED,), NAMES=NAMES,
                  BATCHES={name:16 for name in NAMES},
                  LAMBDAS={name:1. for name in NAMES},
                  collect_days=collect_days, make_arms=make_arms,
                  publish_pair=publish_pair, load_pair=load_pair)
    before = {key:getattr(p, key) for key in values}
    old_reference, old_out = _REFERENCE, _SIGNAL_OUT
    try:
        _REFERENCE, _SIGNAL_OUT = reference, Path(signal_out)
        for key, value in values.items():
            setattr(p, key, value)
        yield
    finally:
        for key, value in before.items():
            setattr(p, key, value)
        _REFERENCE, _SIGNAL_OUT = old_reference, old_out


def verify_worker(root, report, training, validation):
    root = Path(root)
    out, ck = root/'results'/RUN, root/'checkpoints'/RUN/str(SEED)
    if (report.get('training_complete') is not True or
            report.get('blocks_completed') != 6 or set(report.get('arms', {})) != set(NAMES)):
        raise ValueError('Six complete paired updates required')
    identity = report['identity']
    final = load_pair(out/str(SEED), ck, SEED, identity)
    parent = torch.load(root/'checkpoints/real_template_day_v2_20261005/best_validation.pt',
                        map_location='cpu', weights_only=False)['model_state']
    if len(parent) != 66 or any(not torch.isfinite(v).all() for v in parent.values()):
        raise ValueError('Finite 66 parent required')
    for name in NAMES:
        arm = report['arms'][name]
        if arm['counts'] != [8]*12 or arm['optimization']['updates'] != 6:
            raise ValueError('Matched 96-day exposure required')
        initial = load_probe_checkpoint(ck/name/'pair-0000.pt')
        if (initial['counts'] != [0]*12 or initial['optimizer_state']['state'] or
                set(initial['model_state']) != set(parent) or
                any(not torch.equal(initial['model_state'][k],v)
                    for k,v in parent.items())):
            raise ValueError('Same BC4/fresh Adam start required')
        old_gain.verify_evaluation(arm['train'], training)
        old_gain.verify_evaluation(arm['validation'], validation)
        if report['final_checkpoint_pointers'][name] != read(out/str(SEED)/'pair_commit.json')['pointers'][name]:
            raise ValueError('Final checkpoint pointer/report differs')
        if len(final[name]['model_state']) != 66:
            raise ValueError('Finite final weights required')
    signals = []
    for block in range(1,7):
        path = out/f'signals-block-{block:04d}.json'
        row = read(path)
        if row.get('completed') is not True or row.get('critic_returns_unchanged') is not True or row.get('seed') != SEED:
            raise ValueError('Full completed branch feedback required')
        signals.extend(row['replacements'])
    if len(signals) != 192 or any(x['instance_id'] not in (
            'train-60-001','train-80-001','train-80-002','train-80-003',
            'train-100-000','train-100-001','train-100-002','train-100-003') for x in signals):
        raise ValueError('Exactly 192 hard early actor signals required')
    metrics = [json.loads(line) for line in (out/'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    if [x['block'] for x in metrics if x['event']=='matched_block'] != list(range(1,7)):
        raise ValueError('Six atomic matched metrics required')
    return dict(signals=192, blocks=6, day_counts=[8]*12,
                checkpoint_final_sha256={name:sha(ck/name/'pair-0006.pt') for name in NAMES},
                final_model_tensor_count=66, schedule_replay_720=True)


def worker(root):
    root = Path(root)
    diag, out = root/'diagnostics'/RUN, root/'results'/RUN
    summary = dict(status='running', complete=False, training_complete=False,
                   blocks_completed=0, formal_data_modified=False)
    atomic_json(out/'summary.json', summary)
    stop = lambda: time.time() >= DEADLINE-RESERVE
    try:
        with l.RunLock(out):
            source = read(diag/'source_gate.json')
            inputs = read(diag/'input_gate.json')
            if hashes(map(Path, source)) != source or hashes(map(Path, inputs['input_hashes'])) != inputs['input_hashes']:
                raise ValueError('Frozen source/input changed before worker')
            configure_determinism()
            torch.set_num_threads(2)
            if not torch.cuda.is_available():
                raise RuntimeError('Frozen CUDA training required')
            cfg = ExperimentConfig.load(root/'configs/train_day_v2.yaml')
            parent, schema, approval = load_frozen_parent(
                cfg, cfg.checkpoints_dir/'best_validation.pt', PARENT_SHA, 'cuda')
            training, validation = p.select_pools(
                load_day_instances(cfg.processed_dir, 'train'),
                load_day_instances(cfg.processed_dir, 'validation'))
            if (inputs['training_ids'] != [d.instance_id for d in training] or
                    inputs['validation_ids'] != [d.instance_id for d in validation]):
                raise ValueError('Fixed TRAIN12/VAL6 differs')
            with progress_runtime(parent, out):
                if inputs['episode_plan'] != list(p.episode_plan(training, SEED)):
                    raise ValueError('New seeded 96-day plan differs')
                protocol = dict(run=RUN, seed=SEED, epoch=EPOCH, deadline=DEADLINE,
                                training_ids=inputs['training_ids'],
                                validation_ids=inputs['validation_ids'],
                                episode_plan=inputs['episode_plan'],
                                gate_sha256=inputs['gate_sha256'],
                                parent_sha256=PARENT_SHA,
                                reward_scale=p.REWARD_SCALE,
                                actor_signal='frozen BC paired tardiness difference at 3 early states on 8 hard TRAIN days only',
                                baseline='MC-oldV; shared critic MC target',
                                arms=list(NAMES), sample_paths_per_arm=96,
                                updates_per_arm=6, gamma=1., gae_lambda=1.,
                                learning_rate=3e-5, entropy=.01, clip=.2,
                                value_coefficient=.5, global_norm=.5,
                                epochs=4, minibatch=32, target_kl=.02,
                                only_final=True, test_evaluation=False,
                                single_seed_only=True, not_exact_Q=True)
                atomic_json(out/'protocol.json', protocol)
                identity = dict(parent_hash=PARENT_SHA,
                                protocol_hash=sha(out/'protocol.json'),
                                source_hashes=source, dataset_approval=approval,
                                normalization_hash=sha(cfg.processed_dir/'normalization.json'),
                                episode_plan=inputs['episode_plan'])
                report = dict(seed=SEED, blocks_completed=0)
                old_report = read(root/'results/ppo_mean_center_gain_20261010/gain_report.json')
                initial, ect = old_report['initial'], old_report['ect']
                def log(event, **fields):
                    row = dict(event=event, time_utc=time.time(),
                               elapsed_seconds=time.time()-EPOCH, **fields)
                    with (out/'metrics.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(l.json_native(row), ensure_ascii=False,
                                                allow_nan=False)+'\n')
                    print(json.dumps({'event': event,
                                      'block': fields.get('block'),
                                      'elapsed': time.time()-EPOCH}), flush=True)
                p.run_seed(parent, training, validation, schema, report,
                           out/str(SEED), root/'checkpoints'/RUN/str(SEED),
                           identity, log=log, should_stop=stop)
                report.update(initial=initial, ect=ect, identity=identity,
                              training_complete=True,
                              final_checkpoint_pointers=read(out/str(SEED)/'pair_commit.json')['pointers'],
                              endpoint_sha256=sha(out/str(SEED)/'endpoint.json'))
                atomic_json(out/'gain_report.json', report)
                verification = verify_worker(root, report, training, validation)
            if hashes(map(Path, source)) != source or hashes(map(Path, inputs['input_hashes'])) != inputs['input_hashes']:
                raise ValueError('Used source/input changed after worker')
            files = [out/'gain_report.json', out/'protocol.json',
                     out/'metrics.jsonl', out/str(SEED)/'endpoint.json',
                     out/str(SEED)/'pair_commit.json',
                     *(out/f'signals-block-{i:04d}.json' for i in range(1,7)),
                     *(root/'checkpoints'/RUN/str(SEED)/name/f'pair-{i:04d}.pt'
                       for name in NAMES for i in range(7))]
            receipt = dict(worker_pid=os.getpid(), source_hashes=source,
                           input_hashes=inputs['input_hashes'],
                           files=hashes(files), verification=verification,
                           report_sha256=sha(out/'gain_report.json'),
                           gate_sha256=inputs['gate_sha256'])
            atomic_json(out/'verification_receipt.json', receipt)
        summary.update(status='verified_pending_exit', training_complete=True,
                       safety_verified=True, blocks_completed=6,
                       receipt_sha256=sha(out/'verification_receipt.json'),
                       report_sha256=sha(out/'gain_report.json'))
        atomic_json(out/'summary.json', summary)
        return 0
    except BaseException as exc:
        summary.update(status='failed', complete=False,
                       error=f'{type(exc).__name__}: {exc}',
                       assessment='failed_no_comparison')
        summary.pop('aggregate', None)
        atomic_json(out/'summary.json', summary)
        raise


def coordinator(root):
    root = Path(root)
    diag, out = root/'diagnostics'/RUN, root/'results'/RUN
    gate_out = out/'gate_preflight_corrected'
    if ((out/'summary.json').exists() or (root/'checkpoints'/RUN).exists() or
            (diag/'coordinator.claim').exists()):
        raise ValueError('Fresh formal only; no retry/resume')
    gate_summary, gate, gate_receipt = (read(gate_out/name) for name in
                                        ('summary.json','gate.json','receipt.json'))
    validate_launch(gate_summary, gate, gate_receipt, now=time.time())
    if (sha(gate_out/'gate.json') != gate_summary['gate_sha256'] or
            sha(gate_out/'receipt.json') != gate_summary['receipt_sha256'] or
            len(gate_receipt['files']) != 24 or
            any(sha(gate_out/name) != digest for name,digest in gate_receipt['files'].items())):
        raise ValueError('Sealed 24-pair gate changed')
    old_inputs = read(root/'diagnostics/ppo_actor_baseline_gain_20261010/input_gate.json')
    if hashes(map(Path, old_inputs['input_hashes'])) != old_inputs['input_hashes']:
        raise ValueError('Prior frozen TRAIN/VAL inputs changed')
    used_inputs = dict(old_inputs['input_hashes'])
    used_inputs.update(hashes((
        root/'results/ppo_mean_center_gain_20261010/gain_report.json',
        root/'results/ppo_mean_center_gain_20261010/summary.json',
        gate_out/'gate.json', gate_out/'receipt.json',
    )))
    source = hashes(source_paths(root))
    atomic_json(diag/'source_gate.json', source)
    cfg = ExperimentConfig.load(root/'configs/train_day_v2.yaml')
    training, validation = p.select_pools(load_day_instances(cfg.processed_dir,'train'),
                                          load_day_instances(cfg.processed_dir,'validation'))
    with progress_runtime(None, out):
        plan = list(p.episode_plan(training, SEED))
    if (old_inputs['training_ids'] != [d.instance_id for d in training] or
            old_inputs['validation_ids'] != [d.instance_id for d in validation]):
        raise ValueError('Original TRAIN12/VAL6 changed')
    inputs = dict(input_hashes=used_inputs,
                  training_ids=old_inputs['training_ids'],
                  validation_ids=old_inputs['validation_ids'],
                  episode_plan=plan, gate_sha256=sha(gate_out/'gate.json'),
                  parent_sha256=PARENT_SHA)
    atomic_json(diag/'input_gate.json', inputs)
    token = uuid.uuid4().hex
    l.claim(diag/'coordinator.claim', pid=os.getpid(), token=token)
    budget = dict(epoch=EPOCH, deadline=DEADLINE, limit_seconds=DEADLINE-EPOCH,
                  elapsed_seconds=time.time()-EPOCH, session_start_utc=EPOCH,
                  sessions=1, owner_pid=os.getpid(), reserve_seconds=RESERVE,
                  status='running', complete=False)
    atomic_json(diag/'budget.json', budget)
    atomic_json(diag/'coordinator_identity.json', dict(pid=os.getpid(), token=token))
    cleanup, code = True, 1
    try:
        timeout = DEADLINE-RESERVE-time.time()
        if timeout <= 0:
            raise TimeoutError('No formal time before final reserve')
        out.mkdir(exist_ok=True)
        worker_token = uuid.uuid4().hex
        with (out/'worker_stdout.log').open('x', encoding='utf-8') as stdout,\
             (out/'worker_stderr.log').open('x', encoding='utf-8') as stderr:
            cleanup = False
            info = owned.execute_owned(root,
                [sys.executable, '-B','-u','-m',
                 'experiments.ppo_early_feedback_gain_20261011', '--mode','worker',
                 '--token',worker_token,'--supervisor',str(os.getpid())],
                out=stdout, err=stderr, identity=diag/'worker_identity.json',
                ack=diag/'worker_ack.json', token=worker_token, timeout=timeout,
                cleanup_path=diag/'worker_cleanup.json')
        cleanup = info['owner_exited'] and info['descendants_exited']
        atomic_json(diag/'owner_exit.json', info)
        l.require_clean_exit(info)
        summary = read(out/'summary.json')
        receipt = read(out/'verification_receipt.json')
        if (summary.get('status') != 'verified_pending_exit' or
                sha(out/'verification_receipt.json') != summary['receipt_sha256'] or
                receipt['worker_pid'] != info['owner_pid'] or
                receipt['source_hashes'] != source or
                receipt['input_hashes'] != inputs['input_hashes']):
            raise ValueError('Clean owned complete worker receipt required')
        code = 0
    except BaseException as exc:
        if not cleanup and (diag/'worker_cleanup.json').exists():
            proof = read(diag/'worker_cleanup.json')
            cleanup = proof.get('launcher_exited') is True and proof.get('descendants_exited') is True and proof.get('active_processes') == 0
        atomic_json(diag/'failure.json', dict(error=f'{type(exc).__name__}: {exc}',
                                              owned_exit_verified=cleanup))
        if (out/'summary.json').exists():
            row = read(out/'summary.json')
            row.pop('aggregate', None)
            row.update(status='failed', complete=False,
                       assessment='failed_no_comparison', error=str(exc))
            atomic_json(out/'summary.json', row)
        print(f'coordinator failed: {exc}', flush=True)
    finally:
        if cleanup:
            budget.update(session_start_utc=None,
                          elapsed_seconds=max(budget['elapsed_seconds'],time.time()-EPOCH)+5,
                          status='pending_coordinator_exit' if code == 0 else 'failed',
                          complete=False)
            atomic_json(diag/'budget.json', budget)
            atomic_json(diag/'coordinator_terminal.json',
                        dict(pid=os.getpid(), returncode=code))
            l.remove_own_claim(diag/'coordinator.claim', pid=os.getpid(), token=token)
    return code


def finalize(root, *, observed_session, observed_pid, observed_returncode,
             extra_reserve=600):
    root = Path(root)
    diag, out = root/'diagnostics'/RUN, root/'results'/RUN
    if (type(observed_session) is not int or observed_session <= 0 or
            type(observed_pid) is not int or observed_pid <= 0 or
            observed_returncode != 0 or extra_reserve < 300):
        raise ValueError('Actual coordinator exit0 and adequate tail required')
    if (read(diag/'coordinator_session.json') !=
            dict(session_id=observed_session, actual_pid=observed_pid) or
            read(diag/'coordinator_terminal.json') !=
            dict(pid=observed_pid, returncode=0)):
        raise ValueError('Observed persistent coordinator identity differs')
    info = read(diag/'owner_exit.json')
    l.require_clean_exit(info)
    ident, ack = read(diag/'worker_identity.json'), read(diag/'worker_ack.json')
    if (ident['pid'] != info['owner_pid'] or ident['supervisor_pid'] != observed_pid or
            ack != dict(pid=ident['pid'], token=ident['token']) or
            any(path.exists() for path in (diag/'coordinator.claim',
                out/'run.lock', out/'run.lock.claim'))):
        raise ValueError('Owned worker identity or lock closure differs')
    summary = read(out/'summary.json')
    budget = read(diag/'budget.json')
    if (summary.get('status') != 'verified_pending_exit' or
            summary.get('safety_verified') is not True or
            budget.get('session_start_utc') is not None or
            budget.get('status') != 'pending_coordinator_exit'):
        raise ValueError('Only safe closed pending report may publish')
    try:
        receipt = read(out/'verification_receipt.json')
        if (sha(out/'verification_receipt.json') != summary['receipt_sha256'] or
                receipt['worker_pid'] != info['owner_pid'] or
                receipt['report_sha256'] != sha(out/'gain_report.json') or
                any(sha(path) != digest for path,digest in receipt['files'].items()) or
                hashes(map(Path, receipt['source_hashes'])) != receipt['source_hashes'] or
                hashes(map(Path, receipt['input_hashes'])) != receipt['input_hashes']):
            raise ValueError('Final immutable worker report identity differs')
        gate_out = out/'gate_preflight_corrected'
        gate_summary = read(gate_out/'summary.json')
        gate = read(gate_out/'gate.json')
        gate_receipt = read(gate_out/'receipt.json')
        validate_launch(gate_summary, gate, gate_receipt, now=time.time())
        if receipt['gate_sha256'] != sha(gate_out/'gate.json'):
            raise ValueError('Gate seal changed')
        report = read(out/'gain_report.json')
        aggregate = dict(
            comparisons={split:{name:p.paired_comparison(report['arms'][name][split],
                                                            report['initial'][split])
                               for name in NAMES} for split in ('train','validation')},
            treatment_vs_control={split:p.paired_comparison(
                report['arms']['early_feedback'][split], report['arms']['control'][split])
                for split in ('train','validation')},
            screening={name:p.screening_gate(report['arms'][name],report['initial'])
                       for name in NAMES},
            single_seed_only=True, test_evaluation=False,
            stable_gain_claim=False, causal_main_cause_claim=False)
        spent = max(budget['elapsed_seconds'],time.time()-EPOCH)+extra_reserve
        if spent >= DEADLINE-EPOCH or time.time()+extra_reserve >= DEADLINE:
            raise TimeoutError('Actual closure exceeds original four-hour window')
        budget.update(elapsed_seconds=spent, status='complete', complete=True)
        atomic_json(diag/'budget.json', budget)
        summary.update(status='complete', complete=True, training_complete=True,
                       owner_exit_verified=True, coordinator_exit_verified=True,
                       aggregate=aggregate, elapsed_seconds=spent,
                       assessment='single_seed_short_gain_validation',
                       stable_gain_claim=False, generalization_claim=False)
        atomic_json(out/'summary.json', summary)
        if time.time() >= DEADLINE:
            raise TimeoutError('Actual publication tail exceeded deadline')
        return dict(complete=True, elapsed_seconds=spent,
                    screening=aggregate['screening'])
    except BaseException as exc:
        summary.pop('aggregate', None)
        summary.update(status='failed_closure', complete=False,
                       assessment='failed_no_comparison', error=str(exc))
        atomic_json(out/'summary.json', summary)
        budget.update(status='failed', complete=False,
                      elapsed_seconds=max(budget['elapsed_seconds'],time.time()-EPOCH)+5)
        atomic_json(diag/'budget.json', budget)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('coordinator','worker'), required=True)
    parser.add_argument('--token')
    parser.add_argument('--supervisor', type=int)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.mode == 'coordinator':
        return coordinator(root)
    l.handshake(root/'diagnostics'/RUN, 'worker', args.token, args.supervisor)
    return worker(root)


if __name__ == '__main__':
    raise SystemExit(main())
