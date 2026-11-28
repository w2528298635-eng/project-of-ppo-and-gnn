"""Same protected environment for all policies; commit only complete test days."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from vehicle_task_rl.env.day_guard import GUARD_VERSION
from vehicle_task_rl.synthetic.budget import RunBudget
from vehicle_task_rl.synthetic.templates import stable_hash
from vehicle_task_rl.training.day_trainer import TrainingBudgetExpired, _fingerprint, _write

POLICIES = {'model_greedy', 'model_best_of_8', 'ect', 'edd', 'min_slack', 'best_heuristic', 'hybrid'}


def summarize_comparison(frame):
    rows = []
    for policy, group in frame.groupby('policy'):
        rows.append({'policy': policy, 'total_tardiness': float(group.total_tardiness.sum()),
            'on_time_rate': float((group.on_time_rate * group.task_count).sum() / group.task_count.sum()),
            'final_imbalance': float(group.final_imbalance.sum()), 'total_empty_travel': float(group.total_empty_travel.sum()),
            'inference_seconds_total': float(group.inference_seconds.sum()), 'mean_seconds': float(group.inference_seconds.mean()),
            'guard_seconds_total': float(group.guard_seconds.sum()),
            'mean_blocked_action_fraction': float(group.blocked_action_fraction.mean()),
            'all_tasks_completed': bool(group.all_tasks_completed.all()), 'day_feasible': bool(group.day_feasible.all()),
            'instances': len(group)})
    return pd.DataFrame(rows).set_index('policy') if rows else pd.DataFrame()


def paired_results(frame):
    pivot = frame.pivot(index='instance_id', columns='policy', values='total_tardiness')
    rows = []
    for model in ('model_greedy', 'model_best_of_8'):
        if model not in pivot:
            continue
        for baseline in ('ect', 'edd', 'min_slack', 'best_heuristic'):
            if baseline not in pivot:
                continue
            delta = pivot[model] - pivot[baseline]
            rows.append({'model': model, 'baseline': baseline, 'wins': int((delta < -1e-8).sum()),
                         'ties': int((delta.abs() <= 1e-8).sum()), 'losses': int((delta > 1e-8).sum()),
                         'tardiness_reduction_min': float(-delta.sum())})
    return pd.DataFrame(rows).set_index(['model', 'baseline']) if rows else pd.DataFrame()


def _instance_rows(trainer, instance, budget):
    def search_row(winner, rows):
        row = dict(winner)
        row['guard_seconds'] = sum(r['guard_seconds'] for r in rows)
        row['blocked_candidate_count'] = sum(r['blocked_candidate_count'] for r in rows)
        row['compatible_candidate_count'] = sum(r['compatible_candidate_count'] for r in rows)
        row['blocked_action_fraction'] = row['blocked_candidate_count'] / max(1, row['compatible_candidate_count'])
        return row
    start = time.perf_counter()
    greedy, _ = trainer._policy_episode(instance, deterministic=True)
    greedy_row = dict(trainer._last_episode_diagnostics)
    greedy_seconds = time.perf_counter() - start
    best, best_row = greedy, greedy_row
    search_rows = [greedy_row]
    for _ in range(7):
        if budget.expired():
            return None
        candidate, _ = trainer._policy_episode(instance)
        search_rows.append(dict(trainer._last_episode_diagnostics))
        if candidate.rank < best.rank:
            best, best_row = candidate, dict(trainer._last_episode_diagnostics)
    search_seconds = time.perf_counter() - start
    best_row = search_row(best_row, search_rows)
    heuristics = []
    for rule in ('ect', 'edd', 'min_slack'):
        if budget.expired():
            return None
        begin = time.perf_counter()
        candidate = trainer._rule_episode(instance, rule)
        heuristics.append((rule, candidate, time.perf_counter() - begin, dict(trainer._last_episode_diagnostics)))
    begin = time.perf_counter()
    _, heuristic, _, heuristic_row = min(heuristics, key=lambda x: x[1].rank)
    heuristic_seconds = sum(x[2] for x in heuristics) + time.perf_counter() - begin
    heuristic_row = search_row(heuristic_row, [x[3] for x in heuristics])
    begin = time.perf_counter()
    hybrid_row = search_row(best_row if best.rank < heuristic.rank else heuristic_row, [best_row, heuristic_row])
    hybrid_seconds = search_seconds + heuristic_seconds + time.perf_counter() - begin
    policies = [('model_greedy', greedy_seconds, greedy_row), ('model_best_of_8', search_seconds, best_row),
                ('best_heuristic', heuristic_seconds, heuristic_row), ('hybrid', hybrid_seconds, hybrid_row)]
    policies += [(name, seconds, row) for name, _, seconds, row in heuristics]
    return [{'instance_id': instance.instance_id, 'policy': name, 'task_count': instance.n_tasks,
             'vehicle_count': len(instance.vehicles), 'inference_seconds': seconds,
             'model_only': name in {'model_greedy', 'model_best_of_8'}, **row}
            for name, seconds, row in policies]


def _validate_rows(frame, instances=None):
    if frame.empty:
        return
    required = {'instance_id', 'policy', 'all_tasks_completed', 'day_feasible', 'makespan', 'guard_mode',
                'total_tardiness', 'on_time_rate', 'final_imbalance', 'total_empty_travel', 'inference_seconds',
                'guard_seconds', 'blocked_action_fraction', 'task_count', 'vehicle_count',
                'category_specification_metrics'}
    if not required <= set(frame):
        raise ValueError('invalid saved comparison columns')
    numeric = ['makespan', 'total_tardiness', 'on_time_rate', 'final_imbalance', 'total_empty_travel',
               'inference_seconds', 'guard_seconds', 'blocked_action_fraction', 'task_count', 'vehicle_count']
    if (frame.duplicated(['instance_id', 'policy']).any() or
            any(set(group.policy) != POLICIES or len(group) != 7 for _, group in frame.groupby('instance_id')) or
            not np.isfinite(frame[numeric].to_numpy()).all() or (frame[numeric] < 0).any().any() or
            not (frame.all_tasks_completed == True).all() or not (frame.day_feasible == True).all() or
            (frame.makespan > 720).any() or not (frame.guard_mode == GUARD_VERSION).all() or
            (frame.on_time_rate > 1).any() or (frame.blocked_action_fraction > 1).any()):
        raise ValueError('invalid/incomplete/non-day-feasible saved comparison')
    expected = {i.instance_id: i for i in instances} if instances is not None else None
    for iid, rows in frame.groupby('instance_id'):
        for field in ('task_count', 'vehicle_count'):
            values = rows[field]
            if (values <= 0).any() or (values != np.floor(values)).any() or values.nunique() != 1:
                raise ValueError('invalid inconsistent saved instance counts')
        instance = expected.get(iid) if expected is not None else None
        if expected is not None and (instance is None or (rows.task_count != instance.n_tasks).any() or
                (rows.vehicle_count != len(instance.vehicles)).any()):
            raise ValueError('saved evaluation dimensions differ from frozen instance')
        expected_profile = None
        if instance is not None:
            from collections import Counter
            expected_profile = Counter((t.required_category, float(t.minimum_tonnage)) for t in instance.tasks)
        for _, row in rows.iterrows():
            try:
                profile = json.loads(row.category_specification_metrics)
                counts = {}
                for r in profile:
                    key = r['category'], r['minimum_tonnage']
                    numbers = [r[k] for k in ('minimum_tonnage', 'order_count', 'total_tardiness',
                                             'on_time_count', 'total_empty_travel', 'max_completion_min')]
                    if (key in counts or not np.isfinite(numbers).all() or min(numbers) < 0 or
                            type(r['order_count']) is not int or r['order_count'] <= 0 or
                            type(r['on_time_count']) is not int or r['on_time_count'] > r['order_count'] or
                            r['max_completion_min'] > 720):
                        raise ValueError('invalid category/specification outcomes')
                    counts[key] = r['order_count']
                if ((expected_profile is not None and counts != expected_profile) or
                        sum(counts.values()) != row.task_count or
                        not np.isclose(sum(r['total_tardiness'] for r in profile), row.total_tardiness, rtol=0, atol=1e-7) or
                        not np.isclose(sum(r['total_empty_travel'] for r in profile), row.total_empty_travel, rtol=0, atol=1e-7) or
                        not np.isclose(sum(r['on_time_count'] for r in profile) / row.task_count, row.on_time_rate, rtol=0, atol=1e-10)):
                    raise ValueError('category/specification outcomes differ from complete day')
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError('invalid category/specification outcomes') from exc


def _report(root, frame, state):
    summary, pairs = summarize_comparison(frame), paired_results(frame)
    text = '# 日内小运力训练与测试结果\n\n'
    training = root / 'training_summary.json'
    if training.exists():
        r = json.loads(training.read_text(encoding='utf-8'))
        text += f"训练状态{r['status']}：完整BC {r['bc_epochs_completed']}轮、PPO {r['updates']}更新；预算结束不等于收敛。\n\n"
    text += f"评价{state['status']}：{state['completed_instances']}/{state['expected_instances']}天，{len(frame)}行。\n\n"
    if len(summary):
        summary.to_csv(root / 'final_summary.csv')
        text += '|策略|总拖期（分钟）|加权准时率|均衡合计|空驶（分钟）|平均推理（秒）|\n|---|---:|---:|---:|---:|---:|\n'
        for name, r in summary.iterrows():
            text += f'|{name}|{r.total_tardiness:.2f}|{r.on_time_rate:.1%}|{r.final_imbalance:.4f}|{r.total_empty_travel:.2f}|{r.mean_seconds:.2f}|\n'
        pairs.to_csv(root / 'paired_comparison.csv')
        text += '\n配对胜/平/负：\n\n'
        for (model, baseline), r in pairs.iterrows():
            text += f'- {model} 对 {baseline}：{int(r.wins)}/{int(r.ties)}/{int(r.losses)}，总拖期减少{r.tardiness_reduction_min:.2f}分钟。\n'
        for (n, v), group in frame.groupby(['task_count', 'vehicle_count']):
            summarize_comparison(group).to_csv(root / f'final_scale_{n}_fleet_{v}.csv')
        detailed = [{**r, 'instance_id': row.instance_id, 'policy': row.policy}
                    for _, row in frame.iterrows() for r in json.loads(row.category_specification_metrics)]
        by_spec = []
        for (policy, category, tons), group in pd.DataFrame(detailed).groupby(['policy', 'category', 'minimum_tonnage']):
            by_spec.append({'policy': policy, 'category': category, 'minimum_tonnage': tons,
                'order_count': int(group.order_count.sum()), 'total_tardiness': float(group.total_tardiness.sum()),
                'on_time_rate': float(group.on_time_count.sum() / group.order_count.sum()),
                'total_empty_travel': float(group.total_empty_travel.sum()),
                'max_completion_min': float(group.max_completion_min.max())})
        pd.DataFrame(by_spec).to_csv(root / 'final_category_specification.csv', index=False)
        text += '\n所有有效行都完成全部订单且日内完成；车型/规格拖期、准时率、空驶和最大完工见final_category_specification.csv；推理/保护成本按完整策略计，不冒充分车型耗时。\n'
        if summary.loc['model_greedy', 'total_tardiness'] >= summary.loc['best_heuristic', 'total_tardiness']:
            text += '\n纯模型greedy未胜过启发式组合；先依据验证趋势、实际优化覆盖、完整缓冲KL和价值损失定位瓶颈，不改冻结交期或追加预算。\n'
    text += '\n纯模型与启发式兜底分别报告；所有策略使用同一保守日内证书保护。合成留出不是实际部署证明；partial不能宣称全测试集优势。\n'
    (root / '中文结果报告.md').write_text(text, encoding='utf-8')


def evaluate_day_v2(trainer, *, limit_seconds=7200):
    if not 0 < limit_seconds <= (900 if trainer.smoke else 7200):
        raise ValueError('evaluation budget exceeds approved limit')
    root = trainer.cfg.results_dir
    best = trainer.cfg.checkpoints_dir / 'best_validation.pt'
    if not best.is_file():
        raise ValueError('no validated checkpoint to freeze')
    instances = trainer._final_instances()
    if any(i.split.value != 'test' for i in instances):
        raise ValueError('evaluation requires test-only instances')
    frozen = {'model_hash': hashlib.sha256(best.read_bytes()).hexdigest(), 'test_fingerprint': _fingerprint(instances),
              'config_hash': trainer.cfg.normalized_hash, 'data_approval': trainer.data_approval,
              'guard_version': GUARD_VERSION, 'day_horizon_min': 720}
    state_path, csv = root / 'evaluation_state.json', root / 'final_comparison.csv'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['frozen'] != frozen:
            raise ValueError('evaluation frozen model/data/config/guard changed')
    else:
        state = {'frozen': frozen, 'completed_ids': []}
        _write(state_path, state)
    frame = pd.read_csv(csv, float_precision='round_trip') if csv.exists() else pd.DataFrame(columns=[
        'instance_id', 'policy', 'task_count', 'vehicle_count', 'total_tardiness', 'on_time_rate', 'final_imbalance',
        'total_empty_travel', 'inference_seconds', 'guard_seconds', 'blocked_action_fraction', 'day_feasible', 'all_tasks_completed'])
    _validate_rows(frame, instances)
    completed = set(frame.instance_id)
    if not completed <= {i.instance_id for i in instances}:
        raise ValueError('evaluation contains non-test instance')
    state['completed_ids'] = sorted(completed)
    _write(state_path, state)  # CSV is atomic truth if crash occurred before state update.
    budget = RunBudget(root / 'evaluation_budget.json', limit_seconds)
    budget.begin_session()
    previous_budget = getattr(trainer, '_operation_budget', None)
    trainer._operation_budget = budget
    devices = [trainer.device.index or 0] if trainer.device.type == 'cuda' else []
    try:
        trainer._load_best_weights()
        trainer.model.eval()
        with torch.random.fork_rng(devices=devices):
            for instance in instances:
                if instance.instance_id in completed:
                    continue
                if budget.expired():
                    break
                torch.manual_seed(int(stable_hash((trainer.cfg.seed, 'day-v2-eval', instance.instance_id))[:12], 16))
                try:
                    rows = _instance_rows(trainer, instance, budget)
                except TrainingBudgetExpired:
                    break
                if rows is None:
                    break
                current = pd.DataFrame(rows)
                _validate_rows(current, instances)
                frame = current if frame.empty else pd.concat([frame, current], ignore_index=True)
                temporary = csv.with_suffix('.csv.tmp')
                frame.to_csv(temporary, index=False)
                temporary.replace(csv)
                completed.add(instance.instance_id)
                state['completed_ids'] = sorted(completed)
                _write(state_path, state)
                trainer._log('test_instance_complete', instance_id=instance.instance_id, completed=len(completed), expected=len(instances))
    finally:
        budget.close_session()
        if previous_budget is None:
            del trainer._operation_budget
        else:
            trainer._operation_budget = previous_budget
    state.update(status='complete' if len(completed) == len(instances) else 'partial', completed_instances=len(completed),
                 expected_instances=len(instances), rows=len(frame), missing_ids=[i.instance_id for i in instances if i.instance_id not in completed],
                 cumulative_evaluation_seconds=budget.elapsed_seconds())
    _write(root / 'evaluation_summary.json', state)
    _report(root, frame, state)
    return frame
