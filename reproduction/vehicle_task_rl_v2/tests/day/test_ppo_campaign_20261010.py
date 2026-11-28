"""The authorized campaign changes ownership boundaries, never the algorithm."""
import importlib
import importlib.util
import json
from pathlib import Path

import pytest
from experiments.ppo_update_attribution import lifecycle as old


def adapter():
    assert importlib.util.find_spec('experiments.ppo_campaign_20261010') is not None, 'Campaign boundary absent'
    return importlib.import_module('experiments.ppo_campaign_20261010')


def test_runtime_is_scoped_and_does_not_rewrite_old_ledger(tmp_path):
    a=adapter(); before=(old.RUN,old.EPOCH,old.LIMIT,old.DEADLINE,old.launch_owned,old.source_paths)
    d=tmp_path/'diagnostics'/'ppo_update_attribution_20261009';d.mkdir(parents=True)
    ledger=d/'budget.json';ledger.write_text('{"complete":false,"elapsed_seconds":5009.811394453049}')
    original=ledger.read_bytes()
    with a.runtime():
        assert (old.RUN,old.EPOCH,old.LIMIT,old.DEADLINE)==('ppo_campaign_20261010',1791568772,43200,1791611972)
        assert old.diagnostics(tmp_path)==tmp_path/'diagnostics'/'ppo_campaign_20261010'
    assert (old.RUN,old.EPOCH,old.LIMIT,old.DEADLINE,old.launch_owned,old.source_paths)==before
    assert ledger.read_bytes()==original


def test_runtime_restores_after_error():
    a=adapter();before=old.RUN
    with pytest.raises(RuntimeError):
        with a.runtime():raise RuntimeError('injected')
    assert old.RUN==before


def test_sources_bind_old_science_new_entry_and_current_test():
    a=adapter();root=Path(__file__).resolve().parents[2]
    paths=set(a.source_paths(root))
    for relative in ('experiments/ppo_update_attribution/trace.py','experiments/ppo_update_attribution/runner.py',
                     'experiments/ppo_campaign_20261010.py','tests/day/test_ppo_campaign_20261010.py',
                     'diagnostics/ppo_campaign_20261010/coordinator.py','diagnostics/ppo_update_attribution_20261009/coordinator.py',
                     'docs/superpowers/plans/2026-10-10-ppo-campaign.md'):
        assert root/relative in paths
    assert root/'diagnostics/ppo_campaign_20261010/budget.json' not in paths


@pytest.mark.parametrize('mode',['full','targeted_final'])
def test_test_modes_do_not_install_formal_runtime(mode):
    a=adapter()
    assert a.requires_runtime(mode) is False
    assert a.requires_runtime('worker') is True
    with pytest.raises(ValueError):a.requires_runtime('unknown')


def test_campaign_elapsed_keeps_original_epoch_wait_and_closed_ledger(tmp_path,monkeypatch):
    a=adapter();d=tmp_path/'diagnostics'/'ppo_campaign_20261010';d.mkdir(parents=True)
    (d/'budget.json').write_text(json.dumps(dict(epoch=1791568772,session_start_utc=None,elapsed_seconds=7)))
    monkeypatch.setattr(old.time,'time',lambda:1791568892)
    with a.runtime():assert old.elapsed(d)==120


def test_old_stage_expiration_is_not_disabled_by_campaign_import(tmp_path,monkeypatch):
    adapter();d=tmp_path/'old';d.mkdir()
    (d/'budget.json').write_text(json.dumps(dict(epoch=100,session_start_utc=None,elapsed_seconds=7)))
    monkeypatch.setattr(old.time,'time',lambda:200)
    assert old.elapsed(d)==100


@pytest.mark.parametrize('mode',['full','targeted_final'])
def test_actual_test_entry_runs_without_runtime_overrides(mode,monkeypatch):
    import sys,types
    a=adapter();before=(old.RUN,old.EPOCH,old.LIMIT,old.DEADLINE);seen=[]
    monkeypatch.setattr(old,'handshake',lambda *args:None)
    def pytest_main(args):
        seen.append((old.RUN,old.EPOCH,old.LIMIT,old.DEADLINE))
        assert ('tests' in args)==(mode=='full')
        return 0
    monkeypatch.setitem(sys.modules,'pytest',types.SimpleNamespace(main=pytest_main))
    assert a.main(['--mode',mode,'--token','test','--supervisor','123'])==0
    assert seen==[before]


def test_actual_worker_entry_installs_then_restores_campaign_runtime(monkeypatch):
    a=adapter();before=(old.RUN,old.EPOCH,old.LIMIT,old.DEADLINE);seen=[]
    monkeypatch.setattr(old,'handshake',lambda *args:None)
    def worker(root):
        seen.append((old.RUN,old.EPOCH,old.LIMIT,old.DEADLINE));return 0
    monkeypatch.setattr(old,'worker',worker)
    assert a.main(['--mode','worker','--token','test','--supervisor','123'])==0
    assert seen==[('ppo_campaign_20261010',1791568772,43200,1791611972)]
    assert (old.RUN,old.EPOCH,old.LIMIT,old.DEADLINE)==before


def test_contained_normal_handshake_is_clean_without_forced_cleanup(tmp_path):
    import os,sys
    a=adapter();identity=tmp_path/'identity.json';ack=tmp_path/'ack.json';token='clean-owned'
    body="""import json,os,sys,time
from pathlib import Path
identity,ack=map(Path,sys.argv[1:3])
identity.write_text(json.dumps(dict(pid=os.getpid(),launcher_pid=os.getppid(),supervisor_pid=int(sys.argv[3]),token=sys.argv[4])))
deadline=time.monotonic()+8
while not ack.exists() and time.monotonic()<deadline:time.sleep(.02)
if not ack.exists():sys.exit(2)
"""
    with (tmp_path/'out.log').open('w') as out,(tmp_path/'err.log').open('w') as err:
        result=a.execute_owned(tmp_path,[sys.executable,'-B','-c',body,str(identity),str(ack),str(os.getpid()),token],
            out=out,err=err,identity=identity,ack=ack,token=token,timeout=10)
    old.require_clean_exit(result)
    assert not (tmp_path/'owned_cleanup.json').exists()


@pytest.mark.parametrize('authenticated',[False,True])
def test_owned_startup_and_authenticated_exceptions_reap_entire_tree(tmp_path,monkeypatch,authenticated):
    import os,sys,time,_winapi
    a=adapter()
    assert hasattr(a,'execute_owned'), 'Startup containment absent'
    identity=tmp_path/'identity.json';ack=tmp_path/'ack.json';descendant=tmp_path/'descendant.json'
    token='test-owned-tree';held=[]
    body="""import json,os,sys,time,subprocess
from pathlib import Path
identity,descendant=map(Path,sys.argv[1:3])
subprocess.Popen([sys.executable,'-B','-c','import json,os,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps(dict(pid=os.getpid()))); time.sleep(30)',str(descendant)])
identity.write_text(json.dumps(dict(pid=os.getpid(),launcher_pid=os.getppid(),supervisor_pid=int(sys.argv[3]),token=sys.argv[4])))
time.sleep(30)
"""
    real_wait=old.wait_owned_worker
    if authenticated:
        from experiments import ppo_signal_factorial_20261009 as owner
        real_json=owner.atomic_json
        def fail_after_ack(path,row):
            real_json(path,row)
            raise RuntimeError('injected authenticated failure')
        monkeypatch.setattr(owner,'atomic_json',fail_after_ack)
    def injected(child,*args,**kwargs):
        deadline=time.monotonic()+10
        while (not identity.exists() or not descendant.exists()) and time.monotonic()<deadline:time.sleep(.02)
        assert identity.exists() and descendant.exists()
        for path in (identity,descendant):
            held.append(_winapi.OpenProcess(0x00100000,False,json.loads(path.read_text())['pid']))
        if authenticated:return real_wait(child,*args,**kwargs)
        raise RuntimeError('injected pre-authentication failure')
    monkeypatch.setattr(old,'wait_owned_worker',injected)
    try:
        with (tmp_path/'out.log').open('w') as out,(tmp_path/'err.log').open('w') as err:
            with pytest.raises(RuntimeError,match='injected'):
                a.execute_owned(tmp_path,[sys.executable,'-B','-c',body,str(identity),str(descendant),str(os.getpid()),token],
                    out=out,err=err,identity=identity,ack=ack,token=token,timeout=15)
        proof=json.loads((tmp_path/'owned_cleanup.json').read_text())
        assert proof['launcher_exited'] and proof['descendants_exited'] and proof['active_processes']==0
        assert proof['failed'] is True
        assert len(held)==2
        assert all(_winapi.WaitForSingleObject(h,0)==_winapi.WAIT_OBJECT_0 for h in held)
        assert ack.exists()==authenticated
    finally:
        for h in held:_winapi.CloseHandle(h)
