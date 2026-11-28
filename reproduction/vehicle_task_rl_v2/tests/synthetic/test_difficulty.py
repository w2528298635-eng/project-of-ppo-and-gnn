import pandas as pd
from vehicle_task_rl.synthetic.audit import difficulty_gate

def frame(zero=0,late=0):
    return pd.DataFrame([dict(instance_id=f'i{i}',policy=p,task_count=100,total_tardiness=0 if i<zero else 100,on_time_rate=.05 if i<late else .6,final_imbalance=.1,total_empty_travel=20,inference_seconds=.01) for i in range(10) for p in ('ect','edd','min_slack')])

def test_ninety_percent_zero_tardiness_blocks_training():
    r=difficulty_gate(frame(zero=9));assert not r.passed and 'too_easy' in r.issues

def test_ninety_percent_extreme_lateness_blocks_training():
    r=difficulty_gate(frame(late=9));assert not r.passed and 'too_hard' in r.issues

def test_gate_counts_instances_not_rule_rows():
    f=frame();f.loc[f.policy=='ect','total_tardiness']=0
    assert 'too_easy' in difficulty_gate(f).issues

def test_nondegenerate_difficulty_is_approved():
    r=difficulty_gate(frame(zero=2,late=2));assert r.passed and r.summary['instances']==10

def test_missing_rule_rows_rejected():
    assert not difficulty_gate(frame().iloc[:-1]).passed
