import importlib
import importlib.util
import json
import hashlib
import pytest

NAME='experiments.formal_bc_signal_targeted_20261008'

def target():
    assert importlib.util.find_spec(NAME) is not None, 'New targeted-only preparation gate is missing'
    return importlib.import_module(NAME)

def gates(tmp_path):
    source={'core':'a','core_test':'b','wrapper':'c'}
    files={
        'preparation_budget.json':{'elapsed_seconds':50.,'limit_seconds':600.,'session_owner_pid':1,'session_start_utc':None,'sessions':1},
        'baseline_gate.json':{'exit_code':0,'passed':475,'source':{'core':'a','core_test':'b'},'full_current_run':False,'user_approved_targeted_only':True},
        'targeted_gate.json':{'exit_code':0,'source':source,'source_unchanged':True},
        'review_gate.json':{'critical':0,'important':0,'source':source}}
    historic=tmp_path/'historic.json'; historic.write_text(json.dumps({'exit_code':0,'source':files['baseline_gate.json']['source'],'source_unchanged':True}),encoding='utf-8')
    log=tmp_path/'historic.log';log.write_text('475 passed, 1 skipped, 14 warnings in 948.01s (0:15:48)\n',encoding='utf-8')
    files['baseline_gate.json']['evidence']=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in (historic,log)]
    for name,value in files.items():(tmp_path/name).write_text(json.dumps(value),encoding='utf-8')
    return source,files

def test_accepts_closed_600_preparation_with_explicit_baseline_not_current_full(tmp_path):
    source,_=gates(tmp_path)
    basis=target().verify_preparation(tmp_path,source)
    assert basis['full_current_run'] is False
    assert basis['baseline_passed']==475

@pytest.mark.parametrize('name,key,value',[
 ('preparation_budget.json','elapsed_seconds',600.),
 ('preparation_budget.json','session_start_utc',1.),
 ('preparation_budget.json','sessions',2),
 ('baseline_gate.json','user_approved_targeted_only',False),
 ('baseline_gate.json','full_current_run',True),
 ('baseline_gate.json','passed',474),
 ('baseline_gate.json','source',{'core':'changed'}),
 ('baseline_gate.json','evidence',[]),
 ('targeted_gate.json','exit_code',1),
 ('targeted_gate.json','source',{'core':'a'}),
 ('targeted_gate.json','source_unchanged',False),
 ('review_gate.json','important',1),
 ('review_gate.json','source',{'wrapper':'old'})])
def test_refuses_active_overbudget_stale_or_misrepresented_gate(tmp_path,name,key,value):
    source,files=gates(tmp_path);files[name][key]=value
    (tmp_path/name).write_text(json.dumps(files[name]),encoding='utf-8')
    with pytest.raises(ValueError):target().verify_preparation(tmp_path,source)

def test_missing_ledger_is_not_created(tmp_path):
    with pytest.raises(ValueError):target().verify_preparation(tmp_path,{})
    assert not (tmp_path/'preparation_budget.json').exists()

def test_supervisor_clock_counts_closed_ledger_exit_gap_and_cuts_off():
    module=target()
    assert hasattr(module,'supervisor_elapsed'), 'Closed ledger must not stop the supervisor clock'
    assert module.supervisor_elapsed(10.,100.,300.)==200.
    assert module.supervisor_elapsed(500.,100.,300.)==500.
    assert module.supervisor_elapsed(0.,100.,1870.)>=1770.
