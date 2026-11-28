"""Train-only gradients, validation model selection and cumulative stage budgets."""
from dataclasses import asdict
import json
from pathlib import Path
import random
import time
import numpy as np
import pandas as pd
import torch
from vehicle_task_rl.algorithms.ppo import RolloutBuffer
from vehicle_task_rl.evaluation import evaluate_policy
from vehicle_task_rl.synthetic.audit import require_data_approval
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.training.improved import ImprovedTrainer,BalancedDaySampler,instance_fingerprint,_write_json
from vehicle_task_rl.training.trainer import load_instances
from vehicle_task_rl.training.teachers import dispatch_schedule,replay_schedule
from vehicle_task_rl.training.imitation import teacher_examples,train_imitation_epoch

class SyntheticTrainer(ImprovedTrainer):
    def __init__(self,cfg,device,resume=None,*,smoke=False):
        self.smoke=smoke
        self.data_approval=require_data_approval(cfg.processed_dir)
        self.validation_instances=self._make_smoke_instances(cfg,'validation') if smoke else load_instances(cfg.processed_dir,'validation')
        self.validation_fingerprint=instance_fingerprint(self.validation_instances)
        super().__init__(cfg,device,resume,smoke=False)
        self.teacher_cursor=0;bc_state=None
        if self.resume_metadata is None:self.phase='teacher_initialization'
        else:
            m=self.resume_metadata
            for key,expected in {'synthetic_version':1,'synthetic_smoke':self.smoke,'validation_fingerprint':self.validation_fingerprint,'dataset_approval':self.data_approval}.items():
                if m.get(key)!=expected:raise ValueError(f'resume {key} differs')
            self.teacher_cursor=int(m['teacher_cursor']);bc_state=m['bc_sampler']
        self.bc_sampler=BalancedDaySampler(len(self.training_instances),random.Random(cfg.seed+809),bc_state)
        self.budget=RunBudget(cfg.results_dir/'training_budget.json',cfg.runtime.max_stage_wall_hours*3600)
        if self.resume_metadata is not None and self.budget.elapsed_seconds()+1e-6<self.resume_metadata.get('budget_elapsed_seconds',0):raise ValueError('resume cumulative budget lost')
        if cfg.balance_lambda!=0:raise ValueError('synthetic training objective requires balance_lambda=0')

    def _make_smoke_instances(self,cfg,split):
        from vehicle_task_rl.synthetic.settings import SyntheticSettings
        from vehicle_task_rl.synthetic.generation import load_approved_templates,split_templates,generate_instance
        from vehicle_task_rl.synthetic.templates import load_vehicles
        from vehicle_task_rl.routing.road_network import RoadNetwork
        s=SyntheticSettings.load(cfg.project_root/'configs/synthetic_data_v1.yaml')
        templates,_=load_approved_templates(cfg.processed_dir,s);pools=split_templates(templates,s.seed)
        vehicles=load_vehicles(s.vehicles_csv);road=RoadNetwork.from_legacy(s.node_json,s.paths_json)
        return [generate_instance(pools[split],vehicles,road,s,instance_id=f'smoke-{split}-{i:03d}',split=split,task_count=(8,12,16,20)[i%4] if split=='train' else 12,vehicle_count=24,due_pressure=1.) for i in range(8 if split=='train' else 2)]

    def _load_training_instances(self):
        return self._make_smoke_instances(self.cfg,'train') if self.smoke else load_instances(self.cfg.processed_dir,'train')
    def _source_hashes(self):return self.data_approval
    def _monitor_instances(self):return self.validation_instances
    def _final_instances(self):return self._make_smoke_instances(self.cfg,'test') if self.smoke else load_instances(self.cfg.processed_dir,'test')
    def _best_checkpoint_name(self):return 'best_validation.pt'

    def _validate_resume_teachers(self,metadata):
        if metadata.get('phase')!='teacher_initialization':return super()._validate_resume_teachers(metadata)
        cursor=int(metadata.get('teacher_cursor',-1))
        if not 0<=cursor<=len(self.training_instances):raise ValueError('invalid teacher cursor')
        expected={i.instance_id for i in self.training_instances[:cursor]}
        if set(self.teachers)!=expected or set(self.initial_teachers)!=expected:raise ValueError('partial teacher pool is not a saved training prefix')
        for i in self.training_instances[:cursor]:
            for pool in (self.teachers,self.initial_teachers):
                saved=pool[i.instance_id];replayed=replay_schedule(i,saved.action_pairs)
                if not np.allclose(saved.rank,replayed.rank,atol=1e-8,rtol=0):raise ValueError('resume teacher metrics do not match their action sequence')

    def _checkpoint_metadata(self,*args,**kwargs):
        return {**super()._checkpoint_metadata(*args,**kwargs),'synthetic_version':1,'synthetic_smoke':self.smoke,'validation_fingerprint':self.validation_fingerprint,'dataset_approval':self.data_approval,'teacher_cursor':self.teacher_cursor,'bc_sampler':self.bc_sampler.state_dict(),'budget_elapsed_seconds':self.budget.elapsed_seconds(),'budget_limit_seconds':self.budget.limit}

    def _monitor(self):
        start=time.perf_counter()
        frame=evaluate_policy(self.model,self._monitor_instances(),self.schema,top_k=self.cfg.top_k,device=self.device,deterministic=True,balance_lambda=0,reward_scale_min=self.settings.reward_scale_min)
        frame.to_csv(self.cfg.results_dir/'validation_monitor_metrics.csv',index=False)
        score=float(frame.total_tardiness.sum());balance=float(frame.final_imbalance.sum())
        if not np.isfinite([score,balance]).all():raise FloatingPointError('non-finite validation metrics')
        if (score,balance)<(self.best_score,self.best_balance):
            self.best_score,self.best_balance=score,balance;self.no_improvement=0;self._save(self._best_checkpoint_name())
        else:self.no_improvement+=1
        self._log('validation_monitor',validation_total_tardiness=score,validation_imbalance=balance,best_validation_score=self.best_score,validation_instances=len(frame),monitor_seconds=time.perf_counter()-start)
        return score

    def _examples(self,count_per_day):
        result=[]
        for _ in range(min(64,len(self.training_instances))):
            instance=self.training_instances[self.bc_sampler.next_index()]
            steps=set(self.random.sample(range(instance.n_tasks),min(count_per_day,instance.n_tasks)))
            result.extend(teacher_examples(instance,self.teachers[instance.instance_id],self.schema,top_k=self.cfg.top_k,action_time_features=True,selected_steps=steps))
        return result

    def _initialize_teachers_budgeted(self):
        while self.teacher_cursor<len(self.training_instances):
            if self.budget.expired():return False
            instance=self.training_instances[self.teacher_cursor];start=time.perf_counter()
            teacher=min((dispatch_schedule(instance,r) for r in ('ect','edd','min_slack')),key=lambda x:x.rank)
            self.teachers[instance.instance_id]=teacher;self.initial_teachers[instance.instance_id]=teacher;self.teacher_cursor+=1
            self._log('teacher_ready',day=self.teacher_cursor,days=len(self.training_instances),instance_id=instance.instance_id,tasks=instance.n_tasks,teacher_tardiness=teacher.total_tardiness,teacher_rule=teacher.rule,teacher_seconds=time.perf_counter()-start)
            self._save()
        return True

    def _ppo_update(self):
        start=time.perf_counter();fraction=self.global_update/max(self.settings.total_updates-1,1)
        lr=self.cfg.ppo.learning_rate+fraction*(self.settings.final_learning_rate-self.cfg.ppo.learning_rate)
        entropy=self.cfg.ppo.entropy_coefficient+fraction*(self.settings.final_entropy_coefficient-self.cfg.ppo.entropy_coefficient)
        for group in self.optimizer.param_groups:group['lr']=lr
        self.ppo.entropy_coefficient=entropy;self.model.train();buffer=RolloutBuffer();returns=[];costs=[];days=[]
        for _ in range(self.settings.episodes_per_update):
            i=self.training_instances[self.day_sampler.next_index()];s,r=self._policy_episode(i,buffer=buffer);returns.append(r);costs.append(s.total_tardiness);days.append(i.instance_id)
        buffer.finish(self.cfg.ppo.gamma,self.cfg.ppo.gae_lambda);stats=self.ppo.update(buffer);self.global_update+=1
        if not np.isfinite(list(stats.values())).all():raise FloatingPointError('non-finite PPO statistics')
        self._log('ppo_update',mean_return=float(np.mean(returns)),rollout_tardiness_mean=float(np.mean(costs)),sampled_days=days,transitions=len(buffer),learning_rate=lr,entropy_coefficient=entropy,update_seconds=time.perf_counter()-start,**stats)
        del buffer
        if self.global_update%self.settings.refresh_every_updates==0 and not self.budget.expired():self._refresh_teachers()
        if self.global_update%int(self.cfg.evaluation.get('every_updates',20))==0 and not self.budget.expired():self._monitor()
        # Atomic boundaries include refresh and any due validation before the saved update count.
        self._save()

    def train(self):
        if self.phase=='complete':return json.loads((self.cfg.results_dir/'training_summary.json').read_text(encoding='utf-8'))
        self.budget.begin_session();status='complete'
        self._log('run_start',train_instances=len(self.training_instances),validation_instances=len(self.validation_instances),device=str(self.device),cumulative_seconds=self.budget.elapsed_seconds(),settings=asdict(self.settings))
        try:
            if self.phase=='teacher_initialization':
                if self._initialize_teachers_budgeted():
                    self.phase='imitation'
                    if not self.budget.expired():self._monitor()
                    self._save()
                else:status='time_limit'
            if self.phase=='imitation':
                for group in self.optimizer.param_groups:group['lr']=self.settings.pretrain_learning_rate
                while self.pretrain_epoch<self.settings.pretrain_epochs and not self.budget.expired():
                    start=time.perf_counter();stats=train_imitation_epoch(self.model,self.optimizer,self._examples(self.settings.pretrain_examples_per_day),minibatch_size=self.cfg.ppo.minibatch_size,max_grad_norm=self.cfg.ppo.max_grad_norm)
                    self.pretrain_epoch+=1;self._log('imitation_epoch',epoch=self.pretrain_epoch,epoch_seconds=time.perf_counter()-start,**stats)
                    if (self.pretrain_epoch%self.settings.pretrain_evaluate_every==0 or self.pretrain_epoch==self.settings.pretrain_epochs) and not self.budget.expired():self._monitor()
                    self._save()
                if self.pretrain_epoch==self.settings.pretrain_epochs and not self.budget.expired():
                    best=torch.load(self.cfg.checkpoints_dir/self._best_checkpoint_name(),map_location=self.device,weights_only=False);self.model.load_state_dict(best['model_state'])
                    self.optimizer=torch.optim.Adam(self.model.parameters(),lr=self.cfg.ppo.learning_rate);self.ppo.optimizer=self.optimizer
                    self.phase='ppo';self.no_improvement=0;self._save();self._log('ppo_start',warmstart_validation_score=self.best_score)
            while self.phase=='ppo' and self.global_update<self.settings.total_updates and not self.budget.expired():
                self._ppo_update()
                if self.no_improvement>=self.cfg.runtime.early_stop_patience_evaluations:status='early_stopped';self.phase='complete';break
            if self.global_update>=self.settings.total_updates:
                self.phase='complete'
                if not self.budget.expired():self._monitor()
            if self.budget.expired() and self.phase!='complete':status='time_limit'
            self._save()
        finally:
            # On exceptions, do not save a half-completed update. The previous boundary is replayed.
            self.budget.close_session()
        summary={'status':status,'phase':self.phase,'updates':self.global_update,'pretrain_epochs':self.pretrain_epoch,'teacher_cursor':self.teacher_cursor,'best_validation_score':self.best_score if math_isfinite(self.best_score) else None,'train_instances':len(self.training_instances),'validation_instances':len(self.validation_instances),'cumulative_training_seconds':self.budget.elapsed_seconds(),'convergence_claim':False}
        _write_json(self.cfg.results_dir/'training_summary.json',summary);self._plot_training();self._log('run_end',**summary)
        return summary

    def _plot_training(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        records=[json.loads(x) for x in self.metrics_path.read_text(encoding='utf-8').splitlines()];r=[x for x in records if x['event']=='validation_monitor']
        if not r:return
        fig,ax=plt.subplots(figsize=(8,4));ax.plot(range(len(r)),[x['validation_total_tardiness'] for x in r],marker='o',label='Validation greedy, full instances')
        ax.set_xlabel('Validation event (BC then PPO)');ax.set_ylabel('Total tardiness (minutes)');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(self.cfg.results_dir/'validation_curve.png',dpi=150);plt.close(fig)

def math_isfinite(value):return bool(np.isfinite(value))
