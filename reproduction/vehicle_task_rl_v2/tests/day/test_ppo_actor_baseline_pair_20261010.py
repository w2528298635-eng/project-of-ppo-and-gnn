import copy
import importlib
import importlib.util
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.ppo_update_attribution import lifecycle as l, trace as t
from vehicle_task_rl.algorithms.ppo import PPO, RolloutBuffer
from tests.day.test_ppo_signal_kernel import fixture, collect, assert_state_equal


def module():
    assert importlib.util.find_spec('experiments.ppo_actor_baseline_pair_20261010'), 'Actor baseline pair implementation absent'
    return importlib.import_module('experiments.ppo_actor_baseline_pair_20261010')


@pytest.mark.parametrize('mode,want', [('mc_oldv', [-1., -3., -2.]), ('mc_zero', [0., -1., -3.])])
def test_actor_baseline_changes_only_advantages(mode, want):
    b = RolloutBuffer()
    b.entries = [SimpleNamespace(old_value=x) for x in (1., 2., -1.)]
    b.returns = np.array([0., -1., -3.])
    b.advantages = np.array([-1., -3., -2.])
    z = module().signal_buffer(b, mode)
    np.testing.assert_array_equal(z.advantages, want)
    np.testing.assert_array_equal(z.returns, [0., -1., -3.])
    np.testing.assert_array_equal(b.advantages, [-1., -3., -2.])
    assert z.entries is b.entries
    assert not np.shares_memory(z.advantages, b.advantages)
    assert not np.shares_memory(z.returns, b.returns)


@pytest.mark.parametrize('bad', ['x', None])
def test_unknown_baseline_rejected(bad):
    with pytest.raises(ValueError): module().signal_buffer(RolloutBuffer(), bad)


def test_unfinished_or_nonfinite_signal_rejected():
    c = module()
    with pytest.raises(ValueError): c.signal_buffer(RolloutBuffer(), 'mc_zero')
    b = RolloutBuffer(); b.entries = [SimpleNamespace(old_value=0.)]
    b.returns = np.array([np.nan]); b.advantages = np.array([np.nan])
    with pytest.raises(FloatingPointError): c.signal_buffer(b, 'mc_zero')


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_both_branches_equal_original_ppo_for_their_signal_and_rng(device):
    assert device != 'cuda' or torch.cuda.is_available()
    c = module(); base, schema, _ = fixture(n=4)
    b = collect(base, schema, (('a', (-1., -2., -3., -4.)), ('b', (-2., -3., -4., -5.))), n=4); b.finish(1., 1.)
    base = base.to(device); old = copy.deepcopy(base.state_dict())
    original_adv = b.advantages.copy(); original_mc = b.returns.copy()
    traces, policies = c.paired_updates(base, schema, b, panel=0, stop=lambda: False)
    final_rng = t.rng_snapshot()
    for name in ('mc_oldv', 'mc_zero'):
        p = c.r.fresh_policy(base, schema, lambda: False); p.model.train()
        seed = 10091001 + 1000000
        c.seed_all(seed)
        z = c.signal_buffer(b, name)
        stats = p.update(z)
        if name == 'mc_zero': assert_state_equal(final_rng, t.rng_snapshot())
        assert_state_equal(p.model.state_dict(), policies[name].model.state_dict())
        assert_state_equal(p.optimizer.state_dict(), policies[name].optimizer.state_dict())
        assert stats == traces[name]['stats']
        for a, q in zip(p.model.parameters(), policies[name].model.parameters()): assert_state_equal(a.grad, q.grad)
    assert traces['mc_oldv']['minibatches'][0]['indices'] == traces['mc_zero']['minibatches'][0]['indices']
    np.testing.assert_array_equal(b.advantages, original_adv); np.testing.assert_array_equal(b.returns, original_mc)
    assert_state_equal(old, base.state_dict())


def test_pair_deadline_never_returns_partial():
    c = module(); m, s, _ = fixture(n=4); b = collect(m, s, n=4); b.finish(1, 1)
    with pytest.raises(TimeoutError): c.paired_updates(m, s, b, panel=0, stop=lambda: True)


def test_runtime_restores_old_state_and_full_is_not_formal():
    c = module(); names = ('RUN', 'EPOCH', 'LIMIT', 'DEADLINE', 'worker', 'verify_panels', 'aggregate_reports', 'source_paths', 'launch_owned')
    old = {n: getattr(l, n) for n in names}
    with pytest.raises(RuntimeError):
        with c.runtime():
            assert l.RUN == 'ppo_actor_baseline_pair_20261010'
            assert l.worker == c.worker and l.verify_panels == c.verify_panels
            raise RuntimeError('consumer failure')
    assert all(getattr(l, n) == v for n, v in old.items())
    assert c.requires_runtime('full') is False and c.requires_runtime('targeted_final') is False
    assert c.requires_runtime('worker') is True


def test_pair_reconciliation_rejects_candidate_changes():
    c = module()
    from tests.day.test_ppo_update_attribution_runner import report
    a = report(); a['baseline'] = 'mc_oldv'; a['paths'] = [dict(instance_id=f'd{i//4}',complete=True) for i in range(16)]
    b = copy.deepcopy(a); b['baseline'] = 'mc_zero'
    a['candidate'] = b
    c.validate_pair(a)
    b['rows'][0]['old_value'] = 1.
    with pytest.raises(ValueError): c.validate_pair(a)


def test_missing_candidate_never_atomic_commits(tmp_path):
    c = module()
    from tests.day.test_ppo_update_attribution_runner import report
    p = tmp_path/'pair.json'
    with pytest.raises(ValueError): c.write_pair(p, report())
    assert not p.exists()


def pair_fixture():
    from tests.day.test_ppo_update_attribution_runner import report
    a = report(); a['baseline'] = 'mc_oldv'
    a['paths'] = [dict(instance_id=f'd{i//4}',complete=True) for i in range(16)]
    a['candidate'] = copy.deepcopy(a); a['candidate']['baseline'] = 'mc_zero'
    return a


def test_tampered_white_advantage_is_rejected():
    c = module(); a = pair_fixture()
    a['candidate']['rows'][0]['white_advantage'] = 1.
    with pytest.raises(ValueError,match='whitening'): c.validate_pair(a)


def test_actual_full_and_targeted_entry_dont_install_formal_runtime(monkeypatch):
    import sys
    c = module(); before = (l.RUN,l.worker,l.verify_panels); seen=[]
    monkeypatch.setattr(l,'handshake',lambda *a:None)
    def run(args):
        seen.append((l.RUN,l.worker,l.verify_panels)); return 0
    monkeypatch.setitem(sys.modules,'pytest',SimpleNamespace(main=run))
    for mode in ('full','targeted_final'): assert c.main(['--mode',mode]) == 0
    assert seen == [before,before]


def test_actual_worker_entry_installs_pair_and_restores(monkeypatch):
    c = module(); before=(l.RUN,l.worker,l.verify_panels); seen=[]
    monkeypatch.setattr(l,'handshake',lambda *a:None)
    def run(root):
        seen.append((l.RUN,l.verify_panels)); return 0
    monkeypatch.setattr(c,'worker',run)
    assert c.main(['--mode','worker']) == 0
    assert seen == [('ppo_actor_baseline_pair_20261010',c.verify_panels)]
    assert (l.RUN,l.worker,l.verify_panels) == before


def test_finite_candidate_checkpoint_payload_binding_and_tamper(tmp_path,monkeypatch):
    c=module(); a=pair_fixture()
    m=torch.nn.ParameterDict({f'p{i}':torch.nn.Parameter(torch.tensor(float(i))) for i in range(66)})
    p=SimpleNamespace(model=m,optimizer=torch.optim.Adam(m.parameters(),lr=3e-5))
    directory=tmp_path/'checkpoints'/c.RUN
    c.checkpoint(a['candidate'],p,directory/'candidate-0.pt')
    c.checkpoint(a,p,directory/'panel-0.pt')
    c.write_pair(tmp_path/'pair.json',a)
    monkeypatch.setattr(c,'ORIGINAL_VERIFY',lambda root:[a])
    assert c.verify_panels(tmp_path)==[a]
    # Change a non-common candidate diagnostic: row identity alone would not catch it.
    a['candidate']['note']='unbound change'
    with pytest.raises(ValueError,match='seal'): c.verify_panels(tmp_path)


def test_actual_bc4_cuda_complete_paired_panel_and_atomic_report(tmp_path):
    c=module(); started=time.monotonic(); stop=lambda:time.monotonic()-started>=1800
    cfg=l.ExperimentConfig.load(Path(__file__).resolve().parents[2]/'configs/train_day_v2.yaml')
    l.configure_determinism(); torch.set_num_threads(2)
    parent,schema,_=l.load_frozen_parent(cfg,cfg.checkpoints_dir/'best_validation.pt',c.PARENT_SHA,'cuda')
    before=copy.deepcopy(parent.state_dict())
    train=l.load_day_instances(cfg.processed_dir,'train'); days=[]
    for n in (60,80,100): days.extend(sorted((x for x in train if x.n_tasks==n),key=lambda x:x.instance_id)[:4])
    a=c.run_pair(parent,days,schema,panel=0,stop=stop,checkpoint_dir=tmp_path/'checkpoints'/c.RUN)
    c.write_pair(tmp_path/'pair.json',a); z=l.read(tmp_path/'pair.json')
    assert z['states_completed']==z['candidate']['states_completed']==1200
    assert z['paths_completed']==z['candidate']['paths_completed']==16
    assert z['paths']==z['candidate']['paths']
    assert z['trace']['first_executed']['indices']==z['candidate']['trace']['first_executed']['indices']
    assert_state_equal(before,parent.state_dict())
    for name, report in (('mc_oldv',z),('mc_zero',z['candidate'])):
        payload=c.r.load_probe_checkpoint(report['final']['path'])
        assert payload['baseline']==name and len(payload['model_state'])==66
        assert payload['panel_payload_sha256']==c.r.panel_payload_sha256(report)
        assert all(torch.isfinite(x).all() for x in payload['model_state'].values())
