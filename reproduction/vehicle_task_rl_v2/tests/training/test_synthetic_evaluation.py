import pandas as pd
import pytest
from tests.training.test_synthetic import synthetic_cfg
from vehicle_task_rl.training.synthetic import SyntheticTrainer
from vehicle_task_rl.training.synthetic_evaluation import evaluate_synthetic,summarize_comparison

def test_final_comparison_seven_policies_and_costs(synthetic_cfg):
    t=SyntheticTrainer(synthetic_cfg,'cpu');t.train()
    f=evaluate_synthetic(t,limit_seconds=60)
    assert set(f.policy)=={'model_greedy','model_best_of_8','ect','edd','min_slack','best_heuristic','hybrid'}
    assert f.duplicated(['instance_id','policy']).sum()==0
    assert set(f.instance_id)=={'test-0'}
    seconds=f.set_index('policy').inference_seconds
    assert seconds.best_heuristic>=sum(seconds[r] for r in ('ect','edd','min_slack'))
    assert seconds.hybrid>=seconds.best_heuristic+seconds.model_best_of_8
    again=evaluate_synthetic(t,limit_seconds=60)
    assert f.equals(again)

def test_aggregate_on_time_rate_weighted_by_orders():
    f=pd.DataFrame([{'policy':'model_greedy','task_count':100,'on_time_rate':1.,'total_tardiness':0.,'final_imbalance':1.,'total_empty_travel':1.,'inference_seconds':1.},{'policy':'model_greedy','task_count':200,'on_time_rate':0.,'total_tardiness':1.,'final_imbalance':1.,'total_empty_travel':1.,'inference_seconds':1.}])
    summary=summarize_comparison(f)
    assert summary.loc['model_greedy','on_time_rate']==pytest.approx(1/3)

def test_tiny_evaluation_budget_reports_partial_not_success(synthetic_cfg):
    t=SyntheticTrainer(synthetic_cfg,'cpu');t.train()
    f=evaluate_synthetic(t,limit_seconds=1e-12)
    import json
    r=json.loads((synthetic_cfg.results_dir/'evaluation_summary.json').read_text())
    assert r['status']=='partial' and r['completed_instances']==0 and len(f)==0
