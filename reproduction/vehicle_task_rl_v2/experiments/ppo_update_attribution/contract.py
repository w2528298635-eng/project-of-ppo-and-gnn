"""Frozen panel and descriptive statistics contract."""
import numpy as np
from vehicle_task_rl.domain import DatasetSplit

SEED = 10091001
PARENT_SHA = '4f97e83239c3b13a4075bfa3c6c9b6e92fff3e97029ada83d998ad27757efeb3'
EXPECTED_STATES = (1200, 1280, 1360)

def panel_plan(days):
    if len(days) != 12 or len({d.instance_id for d in days}) != 12:
        raise ValueError('Exactly twelve distinct original TRAIN days required')
    if any(d.split != DatasetSplit.TRAIN or d.n_tasks not in (60,80,100) for d in days):
        raise ValueError('Only TRAIN60/80/100 allowed')
    groups = {n: sorted((d.instance_id for d in days if d.n_tasks==n)) for n in (60,80,100)}
    if any(len(ids)!=4 for ids in groups.values()):
        raise ValueError('Four days per scale required')
    a,b,c = (groups[n] for n in (60,80,100))
    return tuple(tuple(x for x in ids for _ in range(4)) for ids in
                 ((a[0],a[1],b[0],c[0]), (a[2],b[1],b[2],c[1]), (a[3],b[3],c[2],c[3])))

def summarize_advantages(rows):
    if not rows:
        raise ValueError('Empty advantage panel')
    raw=np.asarray([r['raw_advantage'] for r in rows],dtype=np.float64)
    white=np.asarray([r['white_advantage'] for r in rows],dtype=np.float64)
    mc=np.asarray([r['mc'] for r in rows],dtype=np.float64)
    old=np.asarray([r['old_value'] for r in rows],dtype=np.float64)
    if not all(np.isfinite(x).all() for x in (raw,white,mc,old)):
        raise FloatingPointError('Nonfinite advantage observation')
    if not np.allclose(raw,mc-old,atol=1e-8,rtol=1e-7):
        raise ValueError('MC-oldV reconciliation failed')
    mean=float(raw.mean()); between=within=0.; daily={}; mass=float(np.abs(white).sum())
    for day in sorted({str(r['day']) for r in rows}):
        mask=np.asarray([str(r['day'])==day for r in rows])
        x,y=raw[mask],white[mask]; weight=len(x)/len(raw)
        between+=weight*(float(x.mean())-mean)**2
        within+=weight*float(x.var())
        daily[day]=dict(states=len(x),state_weight=weight,raw_mean=float(x.mean()),
                        white_mean=float(y.mean()),positive_fraction=float((y>0).mean()),
                        negative_fraction=float((y<0).mean()),zero_fraction=float((y==0).mean()),
                        abs_advantage_mass_share=float(np.abs(y).sum())/mass if mass else None)
    total=float(raw.var())
    return dict(total_variance=total,between_day_variance=float(between),within_day_variance=float(within),
                between_day_fraction=float(between)/total if total else None,
                raw_advantage_mean=mean,white_advantage_mean=float(white.mean()),
                zero_mc_fraction=float((mc==0).mean()),days=daily)
