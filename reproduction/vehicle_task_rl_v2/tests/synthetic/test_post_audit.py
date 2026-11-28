from dataclasses import replace
import pytest
from vehicle_task_rl.synthetic.audit import validate_instance,require_data_approval
from vehicle_task_rl.synthetic.generation import generate_instance
from .test_generation import templates

@pytest.fixture
def instance(vehicles,road,settings):
    return generate_instance(templates(),vehicles,road,settings,instance_id='fixture',split='train',task_count=12,vehicle_count=3,due_pressure=1.)

@pytest.mark.parametrize('change,reason',[({'due_min':-1},'due'),({'load_min':9},'handling'),({'loaded_travel_min':float('nan')},'finite'),({'minimum_tonnage':40},'compatible'),({'task_id':'duplicate'},'duplicate')])
def test_invalid_instance_rejected(instance,settings,change,reason):
    tasks=list(instance.tasks)
    if reason=='duplicate':change={'task_id':tasks[1].task_id}
    tasks[0]=replace(tasks[0],**change)
    issues=validate_instance(replace(instance,tasks=tuple(tasks)),settings)
    assert any(reason in x for x in issues)

def test_valid_instance_passes(instance,settings):
    assert validate_instance(instance,settings)==[]

def test_missing_approval_blocks(tmp_path):
    with pytest.raises((FileNotFoundError,ValueError)):require_data_approval(tmp_path)
