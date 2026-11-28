"""Corrected cache-to-pair entry; sealed failed run stays untouched.

No coordinator, sampling, optimizer, or publication of formal comparisons.
"""
import numpy as np
import torch
from experiments.ppo_gradient_components_20261009 import validate_record,normalize_advantages
from experiments.ppo_action_branch_audit_20261010 import branch_pair


def prepare_signals(records):
    if not records:raise ValueError('Nonempty verified cache required')
    # validate_record returns a reversed NumPy view. Copy at this conversion
    # boundary only; keep the original MC calculation and float32 whitening.
    mc=torch.cat([torch.from_numpy(np.array(validate_record(r),dtype=np.float32,order='C',copy=True)) for r in records])
    values=torch.cat([torch.as_tensor(r['old_values'],dtype=torch.float32) for r in records])
    return dict(mc=mc,values=values,oldv=normalize_advantages(mc-values),zero=normalize_advantages(mc))


def pair_from_cache(model,day,schema,record,pool,*,offset,step,should_stop=lambda:False):
    n=record['scale']
    if (getattr(day,'instance_id',None)!=record['instance_id'] or getattr(day,'n_tasks',None)!=n
        or type(offset) is not int or offset<0 or type(step) is not int or not 0<=step<n):
        raise ValueError('Matching cached day, offset and step required')
    vectors=[pool[k] for k in ('mc','values','oldv','zero')]
    if any(not isinstance(x,torch.Tensor) or x.dtype!=torch.float32 or x.ndim!=1 or x.shape!=vectors[0].shape
           or offset+n>x.numel() or not torch.isfinite(x).all() for x in vectors):
        raise ValueError('Finite aligned float32 cache pool required')
    expected_mc=torch.from_numpy(np.array(validate_record(record),dtype=np.float32,order='C',copy=True))
    expected_values=torch.as_tensor(record['old_values'],dtype=torch.float32)
    if (not torch.equal(pool['mc'][offset:offset+n],expected_mc)
        or not torch.equal(pool['values'][offset:offset+n],expected_values)):
        raise ValueError('Cache pool offset identity differs')
    i=offset+step
    return branch_pair(model,day,schema,[tuple(a) for a in record['actions'][:step]],tuple(record['actions'][step]),
        step=step,cached_mc=float(pool['mc'][i]),cached_value=float(pool['values'][i]),
        adv_oldv=float(pool['oldv'][i]),adv_zero=float(pool['zero'][i]),should_stop=should_stop)
