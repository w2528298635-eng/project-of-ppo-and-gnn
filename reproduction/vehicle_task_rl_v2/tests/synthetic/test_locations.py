def test_conflicting_coordinates_are_not_selected(location_index):
    r=location_index.resolve('同名堆场')
    assert r.status=='ambiguous' and r.location_id is None and r.lon is None

def test_explicit_cutting_alias(location_index):
    r=location_index.resolve('切割中心B跨')
    assert r.status=='matched' and r.location_id=='切割中心/切割B跨'

def test_unknown_composite_not_first_location(location_index):
    assert location_index.resolve('4跨/预处理').status=='unmapped'

def test_invalid_coordinate_and_empty_address(location_index):
    assert location_index.resolve('坏点').status!='matched'
    assert location_index.resolve('').status=='invalid'

def test_normalized_names_remain_ambiguous(tmp_path):
    import json
    from vehicle_task_rl.synthetic.locations import build_location_index
    p=tmp_path/'n.json';p.write_text(json.dumps([{'loc_name':n,'center_location':{'lon':x,'lat':31}} for n,x in [('１#堆场',121),('1号堆场',122)]]))
    assert build_location_index(p).resolve(' 1#堆场 ').status=='ambiguous'
