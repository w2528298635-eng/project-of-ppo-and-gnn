import pytest
from vehicle_task_rl.synthetic.budget import RunBudget

def test_cumulative_budget_survives_closed_resume(monkeypatch,tmp_path):
    now=[100.];monkeypatch.setattr('vehicle_task_rl.synthetic.budget.time.time',lambda:now[0])
    b=RunBudget(tmp_path/'budget.json',50);b.begin_session();now[0]=120.;b.close_session()
    now[0]=150.;c=RunBudget(tmp_path/'budget.json',50);c.begin_session();now[0]=175.
    assert c.elapsed_seconds()==45 and not c.expired()
    now[0]=180.;assert c.expired();c.close_session()
    assert RunBudget(tmp_path/'budget.json',50).elapsed_seconds()==50

def test_crash_interval_counts_until_recovery(monkeypatch,tmp_path):
    now=[100.];monkeypatch.setattr('vehicle_task_rl.synthetic.budget.time.time',lambda:now[0])
    b=RunBudget(tmp_path/'budget.json',20);b.begin_session();now[0]=125.
    recovered=RunBudget(tmp_path/'budget.json',20);recovered.begin_session()
    assert recovered.expired() and recovered.elapsed_seconds()==25
    recovered.close_session()

def test_changed_budget_limit_is_rejected(tmp_path):
    RunBudget(tmp_path/'budget.json',20).begin_session()
    with pytest.raises(ValueError,match='limit'):RunBudget(tmp_path/'budget.json',40)
