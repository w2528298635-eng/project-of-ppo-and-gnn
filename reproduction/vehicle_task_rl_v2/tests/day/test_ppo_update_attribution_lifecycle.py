import copy
import json
from pathlib import Path
import pytest
from experiments.ppo_update_attribution import lifecycle as l

def ledger(tmp_path):
    d=tmp_path/'diagnostics'/'ppo_update_attribution_20261009';d.mkdir(parents=True)
    b=dict(stage='ppo_update_attribution_20261009',epoch=100.,deadline=14500.,limit_seconds=14400,
           gate_cap_seconds=7200,reserve_seconds=1800,elapsed_seconds=500.,session_start_utc=100.,sessions=1)
    (d/'budget.json').write_text(json.dumps(b));return d,b

def test_budget_counts_preparation_wait_and_tail(tmp_path,monkeypatch):
    d,b=ledger(tmp_path);monkeypatch.setattr(l.time,'time',lambda:1000.)
    assert l.elapsed(d)==1400.
    b['session_start_utc']=None;b['elapsed_seconds']=1400.;(d/'budget.json').write_text(json.dumps(b))
    monkeypatch.setattr(l.time,'time',lambda:2100.)
    assert l.elapsed(d)==2000.

def test_no_launch_after_gate_cap(tmp_path):
    d,b=ledger(tmp_path)
    with pytest.raises(TimeoutError):l.stage_gate(tmp_path,{},elapsed=7200,reserve=1800)
    with pytest.raises(TimeoutError):l.stage_gate(tmp_path,{},elapsed=12600,reserve=1800)

def evidence():
    return dict(owner_pid=123,owner_exited=True,descendants_exited=True,timed_out=False,
        descendant_cleanup_required=False,actual_returncode=0,launcher_returncode=0,returncode=0)

@pytest.mark.parametrize('key',['owner_exited','descendants_exited','actual_returncode','launcher_returncode','timed_out','descendant_cleanup_required'])
def test_owner_launcher_descendants_all_required(key):
    a=evidence();a[key]=False if key in ('owner_exited','descendants_exited') else (1 if 'returncode' in key else True)
    with pytest.raises(ValueError):l.require_clean_exit(a)

def test_fake_terminal_json_not_exit_evidence(tmp_path):
    d,b=ledger(tmp_path);(d/'coordinator_terminal.json').write_text(json.dumps(dict(pid=123,returncode=0)))
    with pytest.raises(ValueError):l.finalize(tmp_path,observed_session=1,observed_pid=123,observed_returncode=None,extra_reserve=10)

def test_missing_or_foreign_claim_rejected(tmp_path):
    p=tmp_path/'coordinator.claim';p.write_text(json.dumps(dict(pid=12,token='a')))
    with pytest.raises(ValueError):l.remove_own_claim(p,pid=13,token='a')
    assert p.exists()
    with pytest.raises(FileExistsError):l.claim(p,pid=14,token='b')

def test_protected_prior_and_old_control_identity_unchanged():
    a=dict(source={'a':'x'},protected={'b':'y'},prior={'oldbudget':'z'})
    b=copy.deepcopy(a);b['prior']['oldbudget']='changed'
    with pytest.raises(ValueError):l.require_baseline(a,b)

def test_late_finalize_revokes_complete(tmp_path,monkeypatch):
    d,b=ledger(tmp_path);b['session_start_utc']=None;b['elapsed_seconds']=14400.;(d/'budget.json').write_text(json.dumps(b))
    monkeypatch.setattr(l.time,'time',lambda:14501.)
    with pytest.raises(TimeoutError):l.publication_budget(d,extra_reserve=10)
    assert json.loads((d/'budget.json').read_text())['complete'] is False

def test_complete_requires_3_panels_json_and_finite66(tmp_path):
    with pytest.raises((ValueError,FileNotFoundError)):l.verify_panels(tmp_path)

def test_partial_failure_no_aggregate_no_resume(tmp_path):
    d,b=ledger(tmp_path);r=tmp_path/'results'/l.RUN;r.mkdir(parents=True)
    (r/'summary.json').write_text(json.dumps(dict(status='failed',complete=False)))
    with pytest.raises(ValueError):l.stage_gate(tmp_path,{},elapsed=100,reserve=1800)
    row=l.failure_summary('partial',panels=1)
    assert row['complete'] is False and 'aggregate' not in row and row['resume_authorized'] is False

def test_root_finalization_atomic_no_big_candidate(tmp_path):
    p=tmp_path/'summary.json';l.publish_json(p,dict(complete=False,ratio=None))
    assert json.loads(p.read_text())==dict(complete=False,ratio=None)
    assert not p.with_suffix('.json.tmp').exists()
