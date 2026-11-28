from dataclasses import replace
import pytest
from vehicle_task_rl.synthetic.generation import handling_minutes,split_templates,select_fleet,generate_instance
from vehicle_task_rl.synthetic.schema import Template

def templates():
    return tuple(Template(f't{c}{i}','生产物流','材料配送',c,f'A{i}','B','assigned_spec_proxy',3,121.,31.,121.001,31.,i+1) for c in ('叉车','货车','牵引车') for i in range(10))

def test_handling_stable_type_ranges_independent():
    for c,(lo,hi) in {'叉车':(10,25),'货车':(15,35),'牵引车':(20,45)}.items():
        pairs=[handling_minutes(20261004,'train-0',f't{i}',c) for i in range(50)]
        assert pairs[0]==handling_minutes(20261004,'train-0','t0',c)
        assert all(type(x)==int and lo<=x<=hi for p in pairs for x in p)
        assert any(a!=b for a,b in pairs)
        assert pairs!=[handling_minutes(20261004,'train-1',f't{i}',c) for i in range(50)]

def test_split_joint_keys_disjoint_and_stratified():
    pools=split_templates(templates(),20261004)
    assert [len(pools[s]) for s in ('train','validation','test')]==[24,3,3]
    assert all({x.required_category for x in p}=={'叉车','货车','牵引车'} for p in pools.values())
    assert len(set(x.template_id for p in pools.values() for x in p))==30

def test_fleet_preserves_maximum_required_specs(vehicles):
    extra=replace(vehicles[0],vehicle_id='big',tonnage=20)
    fleet=select_fleet((*vehicles,extra),(('叉车',20),('货车',3),('牵引车',3)),3,20261004)
    assert len(fleet)==3 and extra in fleet
    with pytest.raises(ValueError):select_fleet(vehicles,(('叉车',40),),3,20261004)
    with pytest.raises(ValueError):select_fleet(vehicles,(('叉车',3),('货车',3),('牵引车',3)),2,20261004)

def test_instance_reproducible_unique_ids_and_finite_routes(vehicles,road,settings):
    kwargs=dict(instance_id='fixture',split='train',task_count=12,vehicle_count=3,due_pressure=1.)
    a=generate_instance(templates(),vehicles,road,settings,**kwargs)
    b=generate_instance(templates(),vehicles,road,settings,**kwargs)
    assert a==b and len({t.task_id for t in a.tasks})==12
    assert all(t.due_min>=t.earliest_completion_min and t.due_min%5==0 for t in a.tasks)

def test_instance_handling_obeys_settings_not_module_defaults(vehicles,road,settings):
    changed=replace(settings,handling_ranges={c:(40,40) for c in settings.handling_ranges})
    instance=generate_instance(templates(),vehicles,road,changed,instance_id='configured-range',split='train',task_count=12,vehicle_count=3,due_pressure=1.)
    assert all((t.load_min,t.unload_min)==(40,40) for t in instance.tasks)
