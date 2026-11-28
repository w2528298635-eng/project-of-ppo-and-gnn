import json
import pickle
from dataclasses import replace
import pytest
import torch
from tests.training.test_improved import fixture_config
from tests.env.test_scheduling import make_instance
from vehicle_task_rl.domain import DatasetSplit
from vehicle_task_rl.training.synthetic import SyntheticTrainer

@pytest.fixture
def synthetic_cfg(tmp_path,monkeypatch):
    cfg=fixture_config(tmp_path)
    for split in ('validation','test'):
        p=cfg.processed_dir/'instances'/split;p.mkdir(parents=True)
        (p/'0.pkl').write_bytes(pickle.dumps(replace(make_instance(),instance_id=split+'-0',split=DatasetSplit(split))))
    # Isolate the quality-gate external dependency. The trainer still consumes actual fixture data.
    monkeypatch.setattr('vehicle_task_rl.training.synthetic.require_data_approval',lambda root:{'dataset_seal':'fixture-audited','manifest':'fixture-manifest'})
    return replace(cfg,balance_lambda=0,improvement={**cfg.improvement,'refresh_imitation_epochs':0,'final_samples':8})

def test_pools_and_checkpoints_are_separate(synthetic_cfg):
    t=SyntheticTrainer(synthetic_cfg,'cpu')
    assert {i.instance_id for i in t.training_instances}=={'day-0','day-1'}
    assert {i.instance_id for i in t._monitor_instances()}=={'validation-0'}
    assert {i.instance_id for i in t._final_instances()}=={'test-0'}
    assert t._best_checkpoint_name()=='best_validation.pt'

def test_reject_failed_data_gate(synthetic_cfg,monkeypatch):
    def fail(root):raise ValueError('quality failed')
    monkeypatch.setattr('vehicle_task_rl.training.synthetic.require_data_approval',fail)
    with pytest.raises(ValueError,match='quality'):SyntheticTrainer(synthetic_cfg,'cpu')

def test_train_resume_preserves_epochs_teachers_and_samplers(synthetic_cfg):
    t=SyntheticTrainer(synthetic_cfg,'cpu');r=t.train()
    assert r['updates']==2 and r['pretrain_epochs']==1 and set(t.teachers)=={'day-0','day-1'}
    checkpoint=synthetic_cfg.checkpoints_dir/'latest.pt'
    resumed=SyntheticTrainer(synthetic_cfg,'cpu',checkpoint)
    assert resumed.bc_sampler.state_dict()==t.bc_sampler.state_dict()
    assert resumed.day_sampler.state_dict()==t.day_sampler.state_dict()
    resumed.train()
    records=[json.loads(x) for x in t.metrics_path.read_text().splitlines()]
    assert sum(r['event']=='imitation_epoch' for r in records)==1
    assert sum(r['event']=='ppo_update' for r in records)==2
    assert all(x.startswith('day-') for r in records if r['event']=='ppo_update' for x in r['sampled_days'])
    assert any(r['event']=='validation_monitor' for r in records)

def test_changed_validation_data_rejected_on_resume(synthetic_cfg):
    t=SyntheticTrainer(synthetic_cfg,'cpu');t.train()
    p=synthetic_cfg.processed_dir/'instances/validation/0.pkl';i=pickle.loads(p.read_bytes())
    p.write_bytes(pickle.dumps(replace(i,tasks=(replace(i.tasks[0],due_min=999),*i.tasks[1:]))))
    with pytest.raises(ValueError,match='validation'):SyntheticTrainer(synthetic_cfg,'cpu',synthetic_cfg.checkpoints_dir/'latest.pt')

def test_expired_teacher_budget_saves_prefix_not_full_pool(synthetic_cfg,monkeypatch):
    t=SyntheticTrainer(synthetic_cfg,'cpu');calls=[0]
    def expired():calls[0]+=1;return calls[0]>1
    monkeypatch.setattr(t.budget,'expired',expired)
    r=t.train();assert r['status']=='time_limit' and r['updates']==0 and len(t.teachers)==1
    recovered=SyntheticTrainer(synthetic_cfg,'cpu',synthetic_cfg.checkpoints_dir/'latest.pt')
    assert recovered.teacher_cursor==1 and len(recovered.teachers)==1

def test_smoke_mode_uses_separate_small_instances(synthetic_cfg,monkeypatch):
    def small(self,cfg,split):
        return [replace(make_instance(),instance_id='smoke-'+split,split=DatasetSplit(split))]
    monkeypatch.setattr(SyntheticTrainer,'_make_smoke_instances',small,raising=False)
    t=SyntheticTrainer(synthetic_cfg,'cpu',smoke=True)
    assert [i.instance_id for i in t.training_instances]==['smoke-train']
    assert [i.instance_id for i in t._monitor_instances()]==['smoke-validation']
    assert [i.instance_id for i in t._final_instances()]==['smoke-test']
