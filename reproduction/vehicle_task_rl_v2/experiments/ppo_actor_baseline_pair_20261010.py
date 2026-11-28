"""One actor-baseline treatment on shared frozen complete rollout buffers."""
import argparse
import copy
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import random
import sys
import uuid

import numpy as np
import torch

from experiments import ppo_campaign_20261010 as owned
from experiments.ppo_update_attribution import lifecycle as l, runner as r, trace as t
from experiments.ppo_update_attribution.contract import EXPECTED_STATES, PARENT_SHA, SEED, panel_plan, summarize_advantages
from vehicle_task_rl.algorithms.ppo import RolloutBuffer

RUN = 'ppo_actor_baseline_pair_20261010'
EPOCH = 1791573600
LIMIT = 21600
DEADLINE = 1791595200
MODES = ('mc_oldv', 'mc_zero')
ORIGINAL_VERIFY = l.verify_panels
ORIGINAL_AGGREGATE = l.aggregate_reports


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def signal_buffer(buffer, mode):
    if mode not in MODES: raise ValueError('Unknown actor baseline')
    if not len(buffer) or buffer.advantages is None or buffer.returns is None:
        raise ValueError('Finished complete buffer required')
    mc = np.asarray(buffer.returns)
    values = np.asarray([e.old_value for e in buffer.entries])
    if (mc.shape != (len(buffer),) or values.shape != mc.shape or
        not np.isfinite(mc).all() or not np.isfinite(values).all() or not np.isfinite(buffer.advantages).all()):
        raise FloatingPointError('Invalid finite actor targets')
    if not np.allclose(buffer.advantages, mc-values, atol=1e-8, rtol=1e-7):
        raise ValueError('Original gamma1 lambda1 MC-oldV required')
    result = copy.copy(buffer)
    result.returns = mc.copy()
    result.advantages = np.asarray(buffer.advantages).copy() if mode == 'mc_oldv' else mc.copy()
    return result


def paired_updates(parent, schema, buffer, *, panel, stop):
    if stop(): raise TimeoutError('Pair update deadline')
    traces = {}; policies = {}
    for name in MODES:
        if stop(): raise TimeoutError('Pair update deadline')
        b = signal_buffer(buffer, name)
        p = r.fresh_policy(parent, schema, stop); p.model.train()
        seed_all(SEED+1000000+panel)
        traces[name] = t.trace_update(p, b, panel=panel, stop=stop)
        if stop(): raise TimeoutError('Incomplete pair update; no commit')
        policies[name] = p
    return traces, policies


def validate_pair(report):
    if report.get('baseline') != 'mc_oldv' or not isinstance(report.get('candidate'), dict):
        raise ValueError('Complete two-sided actor pair required')
    a, b = report, report['candidate']
    if b.get('baseline') != 'mc_zero' or b.get('panel') != a.get('panel'):
        raise ValueError('Pair treatment identity changed')
    r.validate_panel(a); r.validate_panel(b)
    if a.get('paths') != b.get('paths') or len(a.get('paths', [])) != 16:
        raise ValueError('Identical sixteen collected paths required')
    common = ('index','panel','day','trajectory','step','scale','progress_quartile',
              'reward','mc','old_value','old_log_prob','done','action','mask_sha256')
    for x, y in zip(a['rows'], b['rows']):
        if any(x.get(k) != y.get(k) for k in common): raise ValueError('Shared rollout identity changed')
        if not np.isclose(x['raw_advantage'], x['mc']-x['old_value'], atol=1e-8, rtol=1e-7):
            raise ValueError('MC-oldV actor reconciliation failed')
        if y['raw_advantage'] != y['mc']: raise ValueError('MC-zero actor reconciliation failed')
    for side in (a, b):
        raw = torch.tensor([x['raw_advantage'] for x in side['rows']],dtype=torch.float32)
        white = (raw-raw.mean())/raw.std(unbiased=False).clamp_min(1e-8)
        if not np.allclose([x['white_advantage'] for x in side['rows']],white.numpy(),atol=2e-6,rtol=1e-5):
            raise ValueError('Original float32 full-buffer whitening changed')


def write_pair(path, report):
    path = Path(path)
    if path.exists(): raise FileExistsError('No pair overwrite or resume')
    native = r.json_native(report); validate_pair(native)
    l.publish_json(path, native)
    validate_pair(l.read(path))


def checkpoint(report, policy, path):
    path = Path(path)
    if path.exists(): raise FileExistsError('No final checkpoint overwrite')
    state = {k:v.detach().cpu().clone() for k,v in policy.model.state_dict().items()}
    if len(state) != 66 or any(not torch.isfinite(x).all() for x in state.values()):
        raise FloatingPointError('Finite66 final required')
    pointer_sha = r.save_probe_checkpoint(path, dict(panel=report['panel'],baseline=report['baseline'],
        model_state=state,optimizer_state=policy.optimizer.state_dict(),resume_authorized=False,
        panel_payload_sha256=r.panel_payload_sha256(report)))
    saved = r.load_probe_checkpoint(path)
    if any(not torch.equal(v, saved['model_state'][k]) for k,v in state.items()):
        raise ValueError('Saved checkpoint differs from observed endpoint')
    pointer = torch.load(path,map_location='cpu',weights_only=False)
    report['final'] = dict(path=str(path),tensor_count=66,finite=True,
        pointer_sha256=pointer_sha,generation_sha256=pointer['sha256'])


def run_pair(parent, days, schema, *, panel, stop, checkpoint_dir):
    plan = panel_plan(days)[panel]; byid = {d.instance_id:d for d in days}
    collector = r.fresh_policy(parent, schema, stop); collector.model.eval()
    buffer = RolloutBuffer(); paths = []
    for i, day in enumerate(plan):
        if stop(): raise TimeoutError('Pair collection deadline')
        seed_all(SEED+100000+1000*panel+i)
        paths.append(r.rollout(collector.model,byid[day],schema,deterministic=False,buffer=buffer,should_stop=stop))
    buffer.finish(1.,1.)
    if len(buffer) != EXPECTED_STATES[panel] or sum(e.done for e in buffer.entries) != 16:
        raise ValueError('Complete original panel required')
    traces, policies = paired_updates(parent,schema,buffer,panel=panel,stop=stop)
    reports = {}
    for mode in MODES:
        b = signal_buffer(buffer, mode); trace = traces[mode]
        rows = r.buffer_rows(b,panel=panel,plan=plan,white=trace.pop('white_advantages'))
        for row, e in zip(rows, buffer.entries): row['old_log_prob'] = e.old_log_prob
        # The sealed summarizer reconciles against its provided baseline; retain real oldV in rows.
        descriptive = rows if mode == 'mc_oldv' else [dict(x,old_value=0.) for x in rows]
        reports[mode] = dict(panel=panel,baseline=mode,complete=True,paths_completed=16,
            states_completed=len(buffer),rows=rows,paths=paths,advantages=summarize_advantages(descriptive),
            trace=trace,initial_same_bc=True,fresh_adam=True)
    if stop(): raise TimeoutError('No pair commit after deadline')
    a, b = (reports[n] for n in MODES)
    checkpoint(b,policies['mc_zero'],Path(checkpoint_dir)/f'candidate-{panel}.pt')
    a['candidate'] = b
    checkpoint(a,policies['mc_oldv'],Path(checkpoint_dir)/f'panel-{panel}.pt')
    if stop(): raise TimeoutError('Incomplete pair publication deadline')
    validate_pair(a)
    return r.json_native(a)


def verify_panels(root):
    reports = ORIGINAL_VERIFY(root)
    for a in reports:
        validate_pair(a); b = a['candidate']; path = Path(b['final']['path'])
        expected = Path(root)/'checkpoints'/RUN/f"candidate-{a['panel']}.pt"
        if path.resolve() != expected.resolve() or l.sha(path) != b['final']['pointer_sha256']:
            raise ValueError('Candidate checkpoint path/SHA mismatch')
        pointer = torch.load(path,map_location='cpu',weights_only=False)
        saved = r.load_probe_checkpoint(path); weights = saved['model_state']
        if (pointer['sha256'] != b['final']['generation_sha256'] or saved['panel'] != a['panel'] or
            saved['baseline'] != 'mc_zero' or saved['resume_authorized'] is not False or
            len(weights) != 66 or any(not torch.isfinite(v).all() for v in weights.values()) or
            saved['panel_payload_sha256'] != r.panel_payload_sha256(b)):
            raise ValueError('Finite66 candidate/report seal mismatch')
    return reports


def aggregate_reports(reports):
    reference = ORIGINAL_AGGREGATE(reports)
    candidate = ORIGINAL_AGGREGATE([x['candidate'] for x in reports])
    pairs = []
    for a, b in zip(reports, (x['candidate'] for x in reports)):
        wa = np.asarray([x['white_advantage'] for x in a['rows']])
        wb = np.asarray([x['white_advantage'] for x in b['rows']])
        pairs.append(dict(panel=a['panel'],states=a['states_completed'],
            white_advantage_sign_change_fraction=float(np.mean(np.sign(wa)!=np.sign(wb))),
            reference_unique=a['trace']['stats']['unique_optimized_transitions'],
            candidate_unique=b['trace']['stats']['unique_optimized_transitions']))
    return dict(reference=reference,candidate=candidate,pairs=pairs,description_only=True,
        failure_cause_not_proven=True,no_validation_or_test_evaluation=True,ppo_gain_claim=False)


def worker(root):
    d = l.diagnostics(root); out = Path(root)/'results'/RUN; count = 0
    stop = lambda:l.elapsed(d) >= LIMIT-l.read(d/'budget.json')['reserve_seconds']
    try:
        with l.RunLock(out):
            l.configure_determinism(); torch.set_num_threads(2)
            cfg = l.ExperimentConfig.load(Path(root)/'configs/train_day_v2.yaml')
            parent,schema,_ = l.load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',PARENT_SHA,'cuda')
            inputs = l.read(d/'input_gate.json'); mapping = {x.instance_id:x for x in l.load_day_instances(cfg.processed_dir,'train')}
            days = [mapping[x] for x in inputs['training_ids']]
            if r.json_native(panel_plan(days)) != inputs['panels']: raise ValueError('Frozen TRAIN layout changed')
            l.publish_json(out/'protocol.json',dict(seed=SEED,parent_sha256=PARENT_SHA,training_ids=inputs['training_ids'],
                panels=inputs['panels'],states=EXPECTED_STATES,actor_baselines=MODES,
                shared_single_collection=True,critic_target='MC',gamma=1,lambda_=1,BC_loss=0,
                epochs=4,minibatch_size=32,target_kl=.02,KL_trigger=.03,no_holdout_evaluation=True))
            for panel in range(3):
                row = run_pair(parent,days,schema,panel=panel,stop=stop,checkpoint_dir=Path(root)/'checkpoints'/RUN)
                write_pair(out/f'panel-{panel}.json',row); count += 1
                print(f'pair_committed panel={panel} shared_states={row["states_completed"]}',flush=True)
        l.publish_json(out/'summary.json',dict(status='worker_complete',complete=False,training_complete=True,
            panels_completed=count,states_completed=3840,branch_state_observations=7680,
            safety_verified=False,formal_data_modified=False,resume_authorized=False,
            report_seals=[dict(panel=i,sha256=l.sha(out/f'panel-{i}.json')) for i in range(3)]))
        return 0
    except BaseException as exc:
        l.publish_json(out/'summary.json',l.failure_summary(f'{type(exc).__name__}: {exc}',panels=count))
        raise


def source_paths(root):
    root = Path(root)
    return sorted(set([*owned.source_paths(root),root/'experiments/ppo_actor_baseline_pair_20261010.py',
        root/'tests/day/test_ppo_actor_baseline_pair_20261010.py',root/'diagnostics'/RUN/'coordinator.py',
        root/'diagnostics'/RUN/'protocol_frozen.json']))


@contextmanager
def runtime():
    values = dict(RUN=RUN,EPOCH=EPOCH,LIMIT=LIMIT,DEADLINE=DEADLINE,source_paths=source_paths,
                  launch_owned=launch_owned,worker=worker,verify_panels=verify_panels,aggregate_reports=aggregate_reports)
    previous = {name:getattr(l,name) for name in values}
    try:
        for name,value in values.items(): setattr(l,name,value)
        yield
    finally:
        for name,value in previous.items(): setattr(l,name,value)


def requires_runtime(mode):
    return owned.requires_runtime(mode)


def launch_owned(root, *, prefix, args, timeout, logdir):
    if timeout <= 0: raise TimeoutError('Owned launch deadline')
    d = Path(root)/'diagnostics'/RUN; token = uuid.uuid4().hex
    with (logdir/f'{prefix}_stdout.log').open('x',encoding='utf-8') as out,(logdir/f'{prefix}_stderr.log').open('x',encoding='utf-8') as err:
        return owned.execute_owned(root,[sys.executable,'-B','-u','-m',__name__ if __name__!='__main__' else 'experiments.ppo_actor_baseline_pair_20261010',
            '--mode',prefix,'--token',token,'--supervisor',str(os.getpid()),*args],out=out,err=err,
            identity=d/f'{prefix}_identity.json',ack=d/f'{prefix}_ack.json',token=token,timeout=timeout,
            cleanup_path=d/f'{prefix}_cleanup.json')


def coordinator(entry):
    entry = Path(entry).resolve(); root = entry.parents[2]
    spec = importlib.util.spec_from_file_location('sealed_actor_pair_coordinator',root/'diagnostics/ppo_update_attribution_20261009/coordinator.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); module.__file__ = str(entry)
    with runtime(): return module.main()


def main(argv=None):
    parser = argparse.ArgumentParser(); parser.add_argument('--mode',choices=('targeted-launch','targeted_final','full','worker'),required=True)
    parser.add_argument('--token'); parser.add_argument('--supervisor',type=int); args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]; d = root/'diagnostics'/RUN
    if args.mode == 'targeted-launch':
        source = l.hashes(source_paths(root))
        info = launch_owned(root,prefix='targeted_final',args=[],timeout=min(3600,7200-l.elapsed(d)),logdir=d)
        after = l.hashes(source_paths(root)); l.publish_json(d/'targeted_gate.json',dict(**info,source_hashes=source,source_after=after))
        l.require_clean_exit(info)
        if source != after: raise ValueError('Source changed during targeted gate')
        return 0
    l.handshake(d,args.mode,args.token,args.supervisor)
    if requires_runtime(args.mode):
        with runtime(): return worker(root)
    import pytest
    files = [str(p.relative_to(root)) for p in source_paths(root) if p.parent==root/'tests/day'] if args.mode=='targeted_final' else ['tests']
    return pytest.main([*files,'-q','-ra','--basetemp='+str(d/(args.mode+'_tmp')),'-p','no:cacheprovider'])


if __name__ == '__main__': raise SystemExit(main())
