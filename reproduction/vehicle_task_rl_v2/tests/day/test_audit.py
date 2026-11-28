from dataclasses import replace

import pytest

from vehicle_task_rl.env.day_guard import make_ect_certificate
from vehicle_task_rl.synthetic.day_audit import validate_day_instance, checked_path, require_day_data_approval
from vehicle_task_rl.synthetic.day_deadlines import assign_day_deadlines
from vehicle_task_rl.synthetic.day_sampling import SampledOrders
from .test_capacity import fleet_day
from .test_split import template


def audited_day(n=60):
    raw = fleet_day(n, 1)
    raw = replace(raw, tasks=tuple(replace(t, load_min=10, unload_min=10) for t in raw.tasks))
    sample = SampledOrders(tuple(template(i) for i in range(n)), (None,) * n)
    return assign_day_deadlines(raw, sample, seed=1).instance


def test_certificate_tampering_invalidates_approval(tmp_path):
    day = audited_day()
    cert = make_ect_certificate(day)
    assert not validate_day_instance(day, cert, horizon_min=720, ect_limit_min=540)
    assert 'certificate_coverage' in validate_day_instance(day, replace(cert, vehicle_orders=((),) * len(day.vehicles)),
                                                         horizon_min=720, ect_limit_min=540)
    with pytest.raises(ValueError, match='approval'):
        require_day_data_approval(tmp_path, None)


def test_path_escape_and_boundary_time_are_rejected(tmp_path):
    for path in ('../escape.pkl', str(tmp_path.parent / 'outside.pkl')):
        with pytest.raises(ValueError, match='path'):
            checked_path(tmp_path, path)
    day = audited_day()
    impossible = replace(day, tasks=tuple(replace(t, load_min=600, unload_min=0) for t in day.tasks))
    assert 'ect_capacity' in validate_day_instance(impossible, make_ect_certificate(impossible),
                                                 horizon_min=720, ect_limit_min=540)
