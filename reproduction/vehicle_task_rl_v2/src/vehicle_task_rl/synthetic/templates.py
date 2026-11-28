"""Conservative joint templates. Never repair addresses/specification by guessing."""
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import math
import re
import pandas as pd
from vehicle_task_rl.data.raw import parse_tonnage
from vehicle_task_rl.domain import Vehicle
from .locations import normalize_address
from .schema import Template,TemplateBundle
from .sources import hash_inputs

CATEGORIES=('叉车','货车','牵引车')
EXCLUDED_BUSINESS=frozenset(('设备加油','清理场地，维修工装','直送现场卸车','沿江、荣启管子卸车','装卸车','沿江成品管卸车','工艺试验','交船仪式','木托盘确认','配合吊车','增补改单','其他','其他（需备注）'))
CORE=('业务大类','业务小类','起始地址','送达地址','车辆类型','车辆规格')

def canonical_category(value):
    value=str(value).strip();return '货车' if value=='卡车' else value

def stable_hash(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def load_vehicles(path):
    frame=pd.read_csv(path,keep_default_na=False)
    result=tuple(Vehicle(str(r.vehicle_id),canonical_category(r.category),float(r.tonnage),str(r.parking_label),float(r.initial_lon),float(r.initial_lat)) for r in frame.itertuples() if canonical_category(r.category) in CATEGORIES)
    if len({v.vehicle_id for v in result})!=len(result):raise ValueError('duplicate vehicle ids')
    if any(not all(math.isfinite(x) for x in (v.tonnage,v.initial_lon,v.initial_lat)) or v.tonnage<=0 for v in result):raise ValueError('invalid fleet')
    return result

def classify_order(group,locations,vehicles,road,settings):
    reasons=[]; first=group.iloc[0]
    order=str(first['订单号']).strip()
    if not order:reasons.append('invalid_order_id')
    for c in CORE:
        values=group[c].map(canonical_category if c=='车辆类型' else normalize_address if c in ('起始地址','送达地址') else lambda x:str(x).strip())
        if values.nunique(dropna=False)>1:reasons.append('core_conflict');break
    ids=group['车辆编号'].map(lambda x:str(x).strip())
    if (ids=='').any():reasons.append('missing_vehicle')
    if len(set(ids)-{''})>1:reasons.append('multiple_vehicles')
    cats={canonical_category(x) for x in group['车辆类型']}
    if len(cats)>1:reasons.append('multiple_types')
    category=canonical_category(first['车辆类型'])
    if category not in CATEGORIES:reasons.append('unsupported_type')
    if str(first['业务大类']).strip()=='吊装' or str(first['业务小类']).strip() in EXCLUDED_BUSINESS or not str(first['业务大类']).strip() or not str(first['业务小类']).strip():reasons.append('non_transport_business')
    if group['备注'].map(lambda x:bool(re.search(r'配合吊车|配合吊装|仅现场作业',str(x)))).any():reasons.append('onsite_note_pending')
    origin=locations.resolve(first['起始地址']);dest=locations.resolve(first['送达地址'])
    for name,p in (('origin',origin),('destination',dest)):
        if p.status!='matched':reasons.append(f'{name}_{p.status}')
    if origin.status==dest.status=='matched' and (origin.location_id==dest.location_id or (origin.lon,origin.lat)==(dest.lon,dest.lat)):reasons.append('same_location')
    tonnage=parse_tonnage(first['车辆规格'])
    compatible=[v for v in vehicles if v.category==category and tonnage is not None and v.tonnage>=tonnage]
    if tonnage is None:reasons.append('invalid_spec')
    elif not compatible:reasons.append('no_compatible_vehicle')
    if not reasons:
        try:
            projections=[]; bounds=road.bounds_xy
            for p in (origin,dest):
                x,y=road.to_xy(p.lon,p.lat)
                if not (bounds[0]-settings.bbox_margin_m<=x<=bounds[2]+settings.bbox_margin_m and bounds[1]-settings.bbox_margin_m<=y<=bounds[3]+settings.bbox_margin_m):reasons.append('outside_bbox')
                q=road.project(p.location_id,p.lon,p.lat);projections.append(q)
                if q.snap_distance_m>settings.projection_threshold_m:reasons.append('projection_too_far')
            distance=road.distance_m(*projections)
            # Every fleet parking point must connect to both locations.
            for coords in sorted({(v.initial_lon,v.initial_lat) for v in vehicles}):
                parking=road.project('parking',*coords)
                if parking.snap_distance_m>settings.projection_threshold_m:reasons.append('parking_projection_too_far')
                for point in projections:
                    if not math.isfinite(road.distance_m(parking,point)):reasons.append('unreachable')
            if not math.isfinite(distance) or distance<=0:reasons.append('invalid_route')
        except Exception as exc:
            import networkx as nx
            if not isinstance(exc,(nx.NetworkXNoPath,ValueError,KeyError)):raise
            reasons.append('unreachable')
    entry={'order_id':order,'task_type':str(first['业务大类']).strip(),'business_subtype':str(first['业务小类']).strip(),'required_category':category,'minimum_tonnage':tonnage,'requirement_source':'assigned_spec_proxy','origin_address':str(first['起始地址']),'destination_address':str(first['送达地址']),'origin_id':origin.location_id,'destination_id':dest.location_id,'origin_lon':origin.lon,'origin_lat':origin.lat,'destination_lon':dest.lon,'destination_lat':dest.lat,'origin_method':origin.method,'destination_method':dest.method,'source_refs':json.dumps(list(zip(group.source_file.astype(str),group.source_row.astype(int))),ensure_ascii=False),'source_vehicle_spec':str(first['车辆规格']),'source_vehicle_type':str(first['车辆类型'])}
    reasons=list(dict.fromkeys(reasons));entry.update(primary_reason=reasons[0] if reasons else '',reasons=';'.join(reasons))
    return entry

def order_groups(frame):
    valid=frame['订单号'].map(lambda x:bool(str(x).strip()))
    yield from frame[valid].groupby(frame.loc[valid,'订单号'].map(lambda x:str(x).strip()),sort=True)
    for idx,row in frame[~valid].iterrows():yield f'invalid:{idx}',row.to_frame().T

def joint_key(entry):
    return tuple(entry[k] for k in ('task_type','business_subtype','required_category','minimum_tonnage','origin_id','destination_id'))

def build_templates(frame,locations,vehicles,road,settings):
    retained=[];excluded=[];pending=[];groups=defaultdict(list)
    for _,g in order_groups(frame):
        e=classify_order(g,locations,vehicles,road,settings)
        if e['reasons']:
            excluded.append(e)
            for name,col in (('origin','起始地址'),('destination','送达地址')):
                status=locations.resolve(g.iloc[0][col]).status
                if status!='matched':pending.append({'order_id':e['order_id'],'side':name,'address':str(g.iloc[0][col]),'status':status,'source_refs':e['source_refs']})
        else:
            e['template_id']='tpl-'+stable_hash(joint_key(e))[:20];retained.append(e);groups[e['template_id']].append(e)
    templates=[]
    for tid,items in sorted(groups.items()):
        e=items[0];templates.append(Template(**{k:e[k] for k in Template.__dataclass_fields__ if k!='frequency'},frequency=len(items)))
    return TemplateBundle(tuple(templates),pd.DataFrame(retained),pd.DataFrame(excluded),pd.DataFrame(pending),hash_inputs(settings.input_paths()))
