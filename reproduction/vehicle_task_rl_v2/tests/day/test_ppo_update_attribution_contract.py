from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
import json
import numpy as np
import pytest
from vehicle_task_rl.domain import DatasetSplit
from experiments.ppo_update_attribution import contract as c

def days():
    return [SimpleNamespace(instance_id=f'{n}_{i}', n_tasks=n, split=DatasetSplit.TRAIN)
            for n in (60,80,100) for i in range(4)]

def test_panel_exact_12_days_48_trajectories_3840_states():
    plan=c.panel_plan(days()[::-1])
    assert len(plan)==3 and [len(p) for p in plan]==[16]*3
    assert set(Counter(x for p in plan for x in p).values())=={4}
    sizes={d.instance_id:d.n_tasks for d in days()}
    assert [sum(sizes[x] for x in p) for p in plan]==[1200,1280,1360]
    assert plan[0]==tuple(x for x in ('60_0','60_1','80_0','100_0') for _ in range(4))

@pytest.mark.parametrize('kind',['non_train','duplicate','scale','missing'])
def test_reject_non_train_duplicate_day_or_wrong_scale(kind):
    data=days()
    if kind=='non_train': data[0].split=DatasetSplit.VALIDATION
    if kind=='duplicate': data[1].instance_id=data[0].instance_id
    if kind=='scale': data[0].n_tasks=40
    if kind=='missing': data.pop()
    with pytest.raises(ValueError): c.panel_plan(data)

def rows(a=(1.,3.,5.,7.)):
    return [dict(day='a' if i<2 else 'b',raw_advantage=x,white_advantage=x/10,
                 mc=0.,old_value=-x) for i,x in enumerate(a)]

def test_weighted_between_within_variance():
    r=c.summarize_advantages(rows())
    assert r['total_variance']==5. and r['between_day_variance']==4.
    assert r['within_day_variance']==1. and r['between_day_fraction']==.8
    assert sum(x['abs_advantage_mass_share'] for x in r['days'].values())==pytest.approx(1)

def test_zero_variance_is_null_no_nan():
    r=c.summarize_advantages(rows((0.,0.,0.,0.)))
    assert r['between_day_fraction'] is None
    assert all(d['abs_advantage_mass_share'] is None for d in r['days'].values())
    json.dumps(r,allow_nan=False)

def test_raw_mc_and_white_advantage_not_conflated():
    r=c.summarize_advantages(rows())
    assert r['zero_mc_fraction']==1. and r['raw_advantage_mean']==4.
    assert r['white_advantage_mean']==pytest.approx(.4)

def test_nonfinite_and_inconsistent_mc_rejected():
    r=rows();r[0]['raw_advantage']=np.nan
    with pytest.raises((ValueError,FloatingPointError)): c.summarize_advantages(r)
    r=rows();r[0]['mc']=10.
    with pytest.raises(ValueError): c.summarize_advantages(r)
