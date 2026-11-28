import json
from pathlib import Path
import pandas as pd
import pytest
from vehicle_task_rl.domain import Vehicle
from vehicle_task_rl.routing.road_network import RoadNetwork

@pytest.fixture
def dispatch_rows():
    row = {'订单号':'O1','业务大类':'生产物流','业务小类':'材料配送','起始地址':'A','送达地址':'B','车辆编号':'V1','车辆类型':'叉车','车辆规格':'3T','申请时间':'2025-10-01 08:00','备注':''}
    row.update({f'unused{i}':'' for i in range(51-len(row))})
    return pd.DataFrame([row.copy(),row.copy()]).assign(source_file='fixture.xls',source_row=[2,3])

@pytest.fixture
def location_file(tmp_path):
    data=[{'loc_name':'A','center_location':{'lon':121.,'lat':31.}}, {'loc_name':'B','center_location':{'lon':121.001,'lat':31.}}, {'loc_name':'同名堆场','center_location':{'lon':121.,'lat':31.}}, {'loc_name':'同名堆场','center_location':{'lon':121.002,'lat':31.}}, {'loc_name':'坏点','center_location':{'lon':float('nan'),'lat':31.}}, {'loc_name':'切割中心','center_location':{'lon':121.,'lat':31.},'children':[{'loc_name':'切割B跨','locations':[{'lon':121.001,'lat':31.}]}]}]
    p=tmp_path/'nodes.json'; p.write_text(json.dumps(data),encoding='utf-8'); return p

@pytest.fixture
def location_index(location_file):
    from vehicle_task_rl.synthetic.locations import build_location_index
    return build_location_index(location_file)

@pytest.fixture
def vehicles():
    return tuple(Vehicle(f'V{i}',c,10,'A',121.,31.) for i,c in enumerate(('叉车','货车','牵引车')))

@pytest.fixture
def road():
    import networkx as nx
    from vehicle_task_rl.routing.road_network import lonlat_to_xy
    nodes={'a':lonlat_to_xy(121.,31.,121.,31.),'b':lonlat_to_xy(121.005,31.,121.,31.)}
    g=nx.Graph();g.add_edge('a','b',weight=477.)
    return RoadNetwork(g,nodes,lon0=121.,lat0=31.)

@pytest.fixture
def settings(tmp_path,location_file):
    from vehicle_task_rl.synthetic.settings import SyntheticSettings
    import yaml
    c=yaml.safe_load((Path(__file__).parents[2]/'configs/synthetic_data_v1.yaml').read_text(encoding='utf-8'))
    c['project_root']=str(tmp_path);c['node_json']=str(location_file)
    for name in ('paths_json','parking_json'):
        p=tmp_path/(name+'.json');p.write_text('{}');c[name]=str(p)
    p=tmp_path/'vehicles.csv';p.write_text('fixture');c['vehicles_csv']='vehicles.csv'
    p=tmp_path/'fixture.xls';p.write_bytes(b'fixture');c['sources']=[str(p)]
    p=tmp_path/'settings.yaml';p.write_text(yaml.safe_dump(c),encoding='utf-8')
    return SyntheticSettings.load(p)
