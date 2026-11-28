import pandas as pd

from vehicle_task_rl.synthetic.day_audit import day_difficulty_gate


def pilot_rows(ect_positive=30, best_positive=12):
    return pd.DataFrame([
        {'instance_id': f'p-{i}', 'task_count': (60, 80, 100)[i // 20], 'policy': rule,
         'total_tardiness': 1. if i < (ect_positive if rule == 'ect' else best_positive) else 0.,
         'makespan': 500., 'all_tasks_completed': True, 'day_feasible': True,
         'mode': mode}
        for i in range(60) for rule in ('ect', 'edd', 'min_slack') for mode in ('guarded', 'raw_diagnostic')])


def test_gate_rejects_easy_pilot_without_per_day_filtering():
    assert not day_difficulty_gate(pilot_rows(29, 12)).passed
    assert not day_difficulty_gate(pilot_rows(30, 11)).passed
    assert day_difficulty_gate(pilot_rows(30, 12)).passed


def test_guard_induced_lateness_is_disclosed():
    rows = pilot_rows()
    rows.loc[rows['mode'] == 'raw_diagnostic', 'total_tardiness'] = 0.
    result = day_difficulty_gate(rows)
    assert not result.passed
    assert result.summary['guard_only_difficulty']
    assert 'guard_only_difficulty' in result.issues


def test_missing_failed_duplicate_and_nonfinite_pilots_never_count_as_easy():
    for rows in (pilot_rows().iloc[1:], pd.concat([pilot_rows(), pilot_rows().iloc[:1]]),
                 pilot_rows().assign(makespan=float('nan')), pilot_rows().assign(all_tasks_completed=False)):
        assert not day_difficulty_gate(rows).passed


def test_infinite_pilot_metrics_leave_a_failed_report_not_a_digest_crash():
    # Failing to sanitize diagnostic fingerprint values must not swallow the
    # non-finite gate result or prevent its failure report from being saved.
    for value in (float('inf'), float('-inf')):
        result = day_difficulty_gate(pilot_rows().assign(total_tardiness=value))
        assert not result.passed
        assert 'guarded_pilot_invalid' in result.issues
        assert 'raw_diagnostic_pilot_invalid' in result.issues
        assert len(result.fingerprint) == 64
