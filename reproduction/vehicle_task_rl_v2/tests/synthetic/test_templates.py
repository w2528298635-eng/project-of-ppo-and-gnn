import pytest
from vehicle_task_rl.synthetic.templates import build_templates

@pytest.mark.parametrize('column,value,reason',[('车辆编号','V2','multiple_vehicles'),('车辆编号','','missing_vehicle'),('车辆类型','汽车吊','core_conflict'),('起始地址','B','core_conflict'),('车辆规格','5T','core_conflict')])
def test_conflicting_rows_rejected(dispatch_rows,location_index,vehicles,road,settings,column,value,reason):
    dispatch_rows.loc[1,column]=value
    b=build_templates(dispatch_rows,location_index,vehicles,road,settings)
    assert not b.templates and len(b.excluded_orders)==1
    assert reason in b.excluded_orders.iloc[0].reasons

@pytest.mark.parametrize('column,value,reason',[('车辆类型','汽车吊','unsupported_type'),('业务小类','设备加油','non_transport_business'),('起始地址','同名堆场','origin_ambiguous'),('起始地址','未审核简称','origin_unmapped'),('送达地址','A','same_location'),('车辆规格','40T','no_compatible_vehicle'),('车辆规格','???','invalid_spec')])
def test_invalid_orders_rejected(dispatch_rows,location_index,vehicles,road,settings,column,value,reason):
    dispatch_rows[column]=value
    b=build_templates(dispatch_rows,location_index,vehicles,road,settings)
    assert not b.templates and reason in b.excluded_orders.iloc[0].reasons

def test_consistent_duplicate_rows_one_order(dispatch_rows,location_index,vehicles,road,settings):
    b=build_templates(dispatch_rows,location_index,vehicles,road,settings)
    assert len(b.templates)==len(b.retained_orders)==1
    t=b.templates[0];assert t.frequency==1 and t.requirement_source=='assigned_spec_proxy' and t.minimum_tonnage==3
    assert not any(x in t.__dataclass_fields__ for x in ('司机姓名','电话','联系人'))

def test_empty_order_ids_not_combined(dispatch_rows,location_index,vehicles,road,settings):
    dispatch_rows['订单号']=''
    b=build_templates(dispatch_rows,location_index,vehicles,road,settings)
    assert len(b.excluded_orders)==2 and not b.templates
