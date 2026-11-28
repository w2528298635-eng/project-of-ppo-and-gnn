"""Frozen held-out comparison, atomic complete-instance progress and bounded resume."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import pandas as pd
import torch
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.synthetic.templates import stable_hash
from vehicle_task_rl.training.improved import _write_json
from vehicle_task_rl.training.teachers import dispatch_schedule,pair_action_index,update_teacher
from vehicle_task_rl.env.scheduling import VehicleTaskEnv
from vehicle_task_rl.env.metrics import compute_metrics

POLICIES={'model_greedy','model_best_of_8','ect','edd','min_slack','best_heuristic','hybrid'}

def summarize_comparison(frame):
    rows=[]
    for policy,g in frame.groupby('policy'):
        rows.append({'policy':policy,'total_tardiness':float(g.total_tardiness.sum()),'on_time_rate':float((g.on_time_rate*g.task_count).sum()/g.task_count.sum()),'final_imbalance':float(g.final_imbalance.sum()),'total_empty_travel':float(g.total_empty_travel.sum()),'inference_seconds_total':float(g.inference_seconds.sum()),'mean_seconds':float(g.inference_seconds.mean()),'instances':len(g)})
    return pd.DataFrame(rows).set_index('policy') if rows else pd.DataFrame()

def _instance_rows(trainer,instance,budget):
    start=time.perf_counter();greedy,_=trainer._policy_episode(instance,deterministic=True);greedy_seconds=time.perf_counter()-start;best=greedy
    for _ in range(7):
        if budget.expired():return None
        candidate,_=trainer._policy_episode(instance);best=update_teacher(best,candidate)
    search_seconds=time.perf_counter()-start;heuristics=[]
    for rule in ('ect','edd','min_slack'):
        if budget.expired():return None
        begin=time.perf_counter();candidate=dispatch_schedule(instance,rule);heuristics.append((rule,candidate,time.perf_counter()-begin))
    begin=time.perf_counter();heuristic=min((x[1] for x in heuristics),key=lambda x:x.rank);heuristic_seconds=sum(x[2] for x in heuristics)+time.perf_counter()-begin
    begin=time.perf_counter();hybrid=update_teacher(heuristic,best);hybrid_seconds=search_seconds+heuristic_seconds+time.perf_counter()-begin
    policies=[('model_greedy',greedy,greedy_seconds),('model_best_of_8',best,search_seconds),('best_heuristic',heuristic,heuristic_seconds),('hybrid',hybrid,hybrid_seconds),*heuristics]
    rows=[]
    for name,schedule,seconds in policies:
        env=VehicleTaskEnv(0,reward_scale_min=trainer.settings.reward_scale_min);env.reset(instance)
        for pair in schedule.action_pairs:env.step(pair_action_index(env,pair))
        rows.append({'instance_id':instance.instance_id,'policy':name,'task_count':instance.n_tasks,'inference_seconds':seconds,**asdict(compute_metrics(env))})
    return rows

def _write_report(trainer,frame,summary,state):
    text='# 本轮训练与最终比较\n\n'
    training_path=trainer.cfg.results_dir/'training_summary.json'
    if training_path.exists():
        r=json.loads(training_path.read_text(encoding='utf-8'));text+=f"训练状态：{r['status']}；BC {r['pretrain_epochs']}轮，PPO {r['updates']}次。累计训练 {r['cumulative_training_seconds']/3600:.2f} 小时。预算结束不等于收敛。\n\n"
    text+=f"评价状态：{state['status']}，完成 {state['completed_instances']}/{state['expected_instances']} 个测试实例，共 {len(frame)} 行。\n\n"
    if len(summary):
        text+='|策略|总拖期（分钟）|准时率|均衡指标合计|空驶（分钟）|平均推理（秒）|\n|---|---:|---:|---:|---:|---:|\n'
        for policy,row in summary.iterrows():text+=f"|{policy}|{row.total_tardiness:.2f}|{row.on_time_rate:.1%}|{row.final_imbalance:.4f}|{row.total_empty_travel:.2f}|{row.mean_seconds:.2f}|\n"
        table=frame.pivot(index='instance_id',columns='policy',values='total_tardiness')
        text+='\n## 配对比较\n\n'
        for model in ('model_greedy','model_best_of_8'):
            for baseline in ('ect','edd','min_slack','best_heuristic'):
                delta=table[model]-table[baseline];win=int((delta< -1e-8).sum());tie=int((delta.abs()<=1e-8).sum());loss=int((delta>1e-8).sum());gain=float(table[baseline].sum()-table[model].sum())
                text+=f'- {model} 对 {baseline}：胜/平/负 {win}/{tie}/{loss}，总拖期减少 {gain:.2f} 分钟。\n'
        if summary.loc['model_greedy','total_tardiness']>=summary.loc['best_heuristic','total_tardiness']:
            text+='\n纯模型greedy未胜过最优启发式组合。建议先检查验证曲线是否持续改善、KL限制与价值误差、各车型/规格瓶颈，再决定后续训练；本轮不擅自改交期或追加预算。\n'
    text+='\n## 结论边界\n\n纯模型与hybrid启发式兜底分别报告。这里是联合模板留出的合成实例评价，不是真实工厂部署证明。部分评价不能宣称全测试集优势。\n'
    (trainer.cfg.results_dir/'中文结果报告.md').write_text(text,encoding='utf-8')

def evaluate_synthetic(trainer,*,limit_seconds=7200):
    best=trainer.cfg.checkpoints_dir/trainer._best_checkpoint_name()
    if not best.exists():raise ValueError('no validated checkpoint to freeze')
    checksum=hashlib.sha256(best.read_bytes()).hexdigest();root=trainer.cfg.results_dir;state_path=root/'evaluation_state.json';csv=root/'final_comparison.csv'
    test_instances=trainer._final_instances()
    from vehicle_task_rl.training.improved import instance_fingerprint
    frozen={'model_hash':checksum,'test_fingerprint':instance_fingerprint(test_instances),'data_approval':trainer.data_approval,'config_hash':trainer.cfg.normalized_hash}
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding='utf-8'))
        if state['frozen']!=frozen:raise ValueError('evaluation frozen model/data/config changed')
    else:state={'frozen':frozen,'completed_ids':[]};_write_json(state_path,state)
    frame=pd.read_csv(csv,float_precision='round_trip') if csv.exists() else pd.DataFrame(columns=['instance_id','policy','task_count','total_tardiness','on_time_rate','final_imbalance','total_empty_travel','inference_seconds'])
    if frame.duplicated(['instance_id','policy']).any() or any(set(g.policy)!=POLICIES for _,g in frame.groupby('instance_id')):raise ValueError('incomplete or duplicate saved comparison instance')
    completed=set(frame.instance_id)
    if not completed<={i.instance_id for i in test_instances}:raise ValueError('comparison contains non-test instances')
    if completed!=set(state['completed_ids']):
        # CSV is the atomic complete-instance record; reconcile a crash before state write.
        state['completed_ids']=sorted(completed);_write_json(state_path,state)
    budget=RunBudget(root/'evaluation_budget.json',limit_seconds);budget.begin_session()
    payload=torch.load(best,map_location=trainer.device,weights_only=False);trainer.model.load_state_dict(payload['model_state']);trainer.model.eval()
    devices=[trainer.device.index or 0] if trainer.device.type=='cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):
            for instance in test_instances:
                if instance.instance_id in completed:continue
                if budget.expired():break
                torch.manual_seed(int(stable_hash((trainer.cfg.seed,'evaluation',instance.instance_id))[:12],16))
                rows=_instance_rows(trainer,instance,budget)
                if rows is None:break
                frame=pd.DataFrame(rows) if frame.empty else pd.concat([frame,pd.DataFrame(rows)],ignore_index=True)
                temporary=csv.with_suffix('.csv.tmp');frame.to_csv(temporary,index=False);temporary.replace(csv)
                completed.add(instance.instance_id);state['completed_ids']=sorted(completed);_write_json(state_path,state)
                trainer._log('test_instance_complete',instance_id=instance.instance_id,completed=len(completed),expected=len(test_instances))
    finally:budget.close_session()
    summary=summarize_comparison(frame)
    if len(summary):summary.to_csv(root/'final_summary.csv')
    status='complete' if len(completed)==len(test_instances) else 'partial'
    state.update(status=status,completed_instances=len(completed),expected_instances=len(test_instances),missing_ids=[i.instance_id for i in test_instances if i.instance_id not in completed],cumulative_evaluation_seconds=budget.elapsed_seconds(),rows=len(frame))
    _write_json(root/'evaluation_summary.json',state);_write_report(trainer,frame,summary,state)
    # Report scale and pressure comparisons on the same complete-instance subset.
    manifest_path=trainer.cfg.processed_dir/'manifest.json'
    if manifest_path.exists() and len(frame):
        records=json.loads(manifest_path.read_text(encoding='utf-8'))['records'];groups=pd.DataFrame([{k:r[k] for k in ('instance_id','task_count','vehicle_count','due_pressure')} for r in records])
        merged=frame.merge(groups,on=['instance_id','task_count'],how='left');parts=[]
        for (n,v,p),g in merged.groupby(['task_count','vehicle_count','due_pressure']):
            s=summarize_comparison(g).reset_index();s['task_count']=n;s['vehicle_count']=v;s['due_pressure']=p;parts.append(s)
        if parts:pd.concat(parts).to_csv(root/'final_by_pressure.csv',index=False)
    return frame
