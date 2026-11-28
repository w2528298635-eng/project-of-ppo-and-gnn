from dataclasses import replace
from vehicle_task_rl.domain import DailyInstance,DatasetSplit,Task,Vehicle
from vehicle_task_rl.synthetic.generation import assign_due_dates

def make_instance(long=20):
    cars=(Vehicle('v1','叉车',3,'A'),Vehicle('v2','货车',3,'A'))
    tasks=(Task('t1','o1','物流','叉车',3,0,0,1,1,10,1,10),Task('t2','o2','物流','叉车',3,0,0,1,1,10,1,10),Task('t3','o3','物流','货车',3,0,0,1,1,long,1,long))
    return DailyInstance('fixture',DatasetSplit.TRAIN,cars,tasks,((0,0,0),(0,0,0)),((0,0,0),)*3,1)

def test_other_type_horizon_does_not_relax_forklift_due():
    a=assign_due_dates(make_instance(20),20261004,1.)
    b=assign_due_dates(make_instance(2000),20261004,1.)
    assert [t.due_min for t in a.tasks[:2]]==[t.due_min for t in b.tasks[:2]]
    assert all(t.due_min>=t.earliest_completion_min for t in b.tasks)
