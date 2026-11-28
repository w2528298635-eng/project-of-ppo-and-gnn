"""Independent contracts for the separately authorized preparation/sampling caps."""
import importlib
import json
import time
import pytest
from vehicle_task_rl.synthetic.budget import RunBudget


def staged():
    return importlib.import_module('experiments.formal_bc_signal_staged_20261008')


def test_sampling_uses_own_start_not_old_preparation_clock_and_closes_on_error(tmp_path):
    # Reusing the old preparation start would reject this fresh sampling window.
    p=tmp_path/'sampling.json'
    with pytest.raises(RuntimeError):
        with staged().SamplingLock(tmp_path/'out',p,time.time()-2) as lock:
            assert 2 <= lock.budget.elapsed_seconds() < 10
            assert lock.budget.limit==1800
            raise RuntimeError('publication failure')
    state=json.loads(p.read_text())
    assert state['session_start_utc'] is None and state['elapsed_seconds']>=2
    assert not (tmp_path/'out/run.lock').exists()


def test_sampling_refuses_used_or_foreign_budget_without_mutation(tmp_path):
    # Reopening a used ledger would silently turn this into an unauthorized retry.
    p=tmp_path/'sampling.json';b=RunBudget(p,1800);b.begin_session();b.close_session()
    before=p.read_bytes()
    with pytest.raises(ValueError):
        with staged().SamplingLock(tmp_path/'out',p,time.time()):pass
    assert p.read_bytes()==before and not (tmp_path/'out/run.lock').exists()
    b.begin_session();before=p.read_bytes()
    with pytest.raises(ValueError):
        with staged().SamplingLock(tmp_path/'other',p,time.time()):pass
    assert p.read_bytes()==before


def test_begin_write_failure_still_closes_this_owned_sampling_budget(tmp_path,monkeypatch):
    # Attaching the meter after begin would leak an active ledger on this real I/O failure.
    real=RunBudget._write;calls=[]
    def fail_once(b):
        real(b);calls.append(1)
        if len(calls)==1:raise OSError('persisted begin failure')
    monkeypatch.setattr(RunBudget,'_write',fail_once)
    p=tmp_path/'sampling.json'
    with pytest.raises(OSError):
        with staged().SamplingLock(tmp_path/'out',p,time.time()):pass
    assert json.loads(p.read_text())['session_start_utc'] is None
    assert not (tmp_path/'out/run.lock').exists()


def test_prepare_gate_requires_closed_budget_current_sources_and_full_review(tmp_path):
    # Passing old or unfinished preparation must never authorize fresh sampling.
    source={'base':'approved','new':'frozen'}
    p=tmp_path/'preparation_budget.json';b=RunBudget(p,1200);b.begin_session()
    for name,row in [('full_gate',{'exit_code':0,'source':source}),
                     ('review_gate',{'critical':0,'important':0,'source':source})]:
        (tmp_path/(name+'.json')).write_text(json.dumps(row))
    with pytest.raises(ValueError):staged().verify_preparation(tmp_path,source)
    b.close_session();staged().verify_preparation(tmp_path,source)
    with pytest.raises(ValueError):staged().verify_preparation(tmp_path,{'base':'changed'})
    b.state['elapsed_seconds']=1201;b._write()
    with pytest.raises(ValueError):staged().verify_preparation(tmp_path,source)


def test_complete_requires_thirty_minute_cap_all_states_and_actual_exit():
    # A inherited 3600-second threshold would incorrectly accept an over-cap endpoint.
    row={'states_completed':9,'target_states':9,'status':'pending_owner_exit',
         'safety_verified':True,'weights_unchanged':True}
    assert staged().reconcile(row,elapsed=1799,budget_closed=True,locks_clear=True,owner_exited=True)['complete']
    for elapsed in (1800,1801,float('nan')):
        assert not staged().reconcile(row,elapsed=elapsed,budget_closed=True,locks_clear=True,owner_exited=True)['complete']
    assert not staged().reconcile(row,elapsed=500,budget_closed=True,locks_clear=True,owner_exited=False)['complete']
    assert not staged().reconcile({**row,'states_completed':8},elapsed=500,budget_closed=True,locks_clear=True,owner_exited=True)['complete']


@pytest.mark.parametrize('unused',[False,True])
def test_missing_preparation_ledger_cannot_be_treated_as_unused_success(tmp_path,unused):
    # RunBudget's default for a missing file is not evidence of completed preparation.
    source={'base':'approved','new':'frozen'}
    if unused:RunBudget(tmp_path/'preparation_budget.json',1200)._write()
    for name,row in [('full_gate',{'exit_code':0,'source':source}),
                     ('review_gate',{'critical':0,'important':0,'source':source})]:
        (tmp_path/(name+'.json')).write_text(json.dumps(row))
    with pytest.raises(ValueError):staged().verify_preparation(tmp_path,source)
