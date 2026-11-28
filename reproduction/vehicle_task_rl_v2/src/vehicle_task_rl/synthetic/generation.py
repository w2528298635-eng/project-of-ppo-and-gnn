"""Versioned synthesis from joint templates; fixed randomness and routing."""
from collections import Counter,defaultdict
from dataclasses import asdict,replace
from itertools import product
import json
import math
import pickle
from pathlib import Path
import random
import numpy as np
from vehicle_task_rl.baselines import ect_reference
from vehicle_task_rl.domain import DailyInstance,DatasetSplit,Task
from vehicle_task_rl.routing import road_network as routing
from vehicle_task_rl.routing.cache import DailyRoutingCache,save_routing_cache
from vehicle_task_rl.data.prepare import _normalization
from .schema import Template,TemplateBundle
from .templates import CATEGORIES,joint_key,stable_hash,load_vehicles
from .sources import hash_inputs
from .audit import bundle_fingerprint,write_json

RANGES={'叉车':(10,25),'货车':(15,35),'牵引车':(20,45)}

def rng_for(seed,*keys):return random.Random(int(stable_hash((seed,*keys))[:16],16))

def handling_minutes(seed,instance_id,task_id,category,ranges=None):
    lo,hi=(RANGES if ranges is None else ranges)[category]
    return tuple(rng_for(seed,instance_id,task_id,stage).randint(lo,hi) for stage in ('load','unload'))

def split_templates(templates,seed):
    keys=[joint_key(asdict(t)) for t in templates]
    if len(keys)!=len(set(keys)):raise ValueError('duplicate joint template keys')
    pools={s:[] for s in ('train','validation','test')}
    for c in CATEGORIES:
        rows=sorted((t for t in templates if t.required_category==c),key=lambda t:stable_hash((seed,'split',joint_key(asdict(t)))))
        if len(rows)<10:raise ValueError(f'template coverage too small: {c}')
        hold=max(1,round(len(rows)*.1));train=len(rows)-2*hold
        for name,items in zip(pools,(rows[:train],rows[train:train+hold],rows[train+hold:])):pools[name].extend(items)
    return {k:tuple(sorted(v,key=lambda t:t.template_id)) for k,v in pools.items()}

def select_fleet(vehicles,required,count,seed):
    if count>len(vehicles) or count<=0:raise ValueError('unavailable fleet size')
    maxima={}
    for c,t in required:maxima[c]=max(maxima.get(c,0),t)
    selected=[]
    for c,ton in sorted(maxima.items()):
        eligible=[v for v in vehicles if v.category==c and v.tonnage>=ton]
        if not eligible:raise ValueError(f'no compatible vehicle: {c}/{ton}')
        selected.append(min(eligible,key=lambda v:(v.tonnage,stable_hash((seed,'mandatory',v.vehicle_id)))))
    if len(selected)>count:raise ValueError('fleet cannot cover all categories')
    population=Counter((v.category,v.tonnage) for v in vehicles)
    ordered=sorted(vehicles,key=lambda v:stable_hash((seed,'fleet',v.vehicle_id)))
    while len(selected)<count:
        current=Counter((v.category,v.tonnage) for v in selected)
        eligible=[v for v in ordered if v not in selected]
        choice=max(eligible,key=lambda v:(count*population[(v.category,v.tonnage)]/len(vehicles)-current[(v.category,v.tonnage)],-ordered.index(v)))
        selected.append(choice)
    return tuple(sorted(selected,key=lambda v:v.vehicle_id))

class RouteTable:
    def __init__(self,road,coordinates,speed):
        self.coordinates=tuple(sorted(set(coordinates)));self.index={p:i for i,p in enumerate(self.coordinates)}
        points=[road.project(str(i),*p) for i,p in enumerate(self.coordinates)]
        self.minutes=np.asarray([[road.distance_m(p,q)/(speed*1000/60) for q in points] for p in points])
    def time(self,a,b):return float(self.minutes[self.index[a],self.index[b]])

def assign_due_dates(instance,seed,pressure):
    reference=ect_reference(instance);hc=defaultdict(float)
    for t,finish in zip(instance.tasks,reference.completion_min):hc[t.required_category]=max(hc[t.required_category],finish)
    groups=defaultdict(list)
    for i,t in enumerate(instance.tasks):groups[(t.required_category,t.minimum_tonnage)].append(i)
    urgency={}
    for key,indices in groups.items():
        indices.sort(key=lambda i:stable_hash((seed,instance.instance_id,'urgency',instance.tasks[i].task_id)))
        urgent=round(len(indices)*.2);normal=round(len(indices)*.6)
        for pos,i in enumerate(indices):urgency[i]='urgent' if pos<urgent else 'normal' if pos<urgent+normal else 'relaxed'
    ranges={'urgent':(.15,.40),'normal':(.45,.80),'relaxed':(.85,1.20)};tasks=[]
    for i,t in enumerate(instance.tasks):
        empty=min(instance.initial_empty_min[v][i] for v,c in enumerate(instance.vehicles) if c.category==t.required_category and c.tonnage>=t.minimum_tonnage)
        earliest=empty+t.processing_min;kind=urgency[i]
        alpha=rng_for(seed,instance.instance_id,t.task_id,'due').uniform(*ranges[kind])
        due=math.ceil((earliest+pressure*alpha*max(0,hc[t.required_category]-earliest))/5)*5
        tasks.append(replace(t,earliest_completion_min=earliest,due_min=due,urgency=kind))
    return replace(instance,tasks=tuple(tasks),h_ref=max(reference.makespan,1.))

def _generate(templates,vehicles,road,settings,*,instance_id,split,task_count,vehicle_count,due_pressure,table=None):
    r=rng_for(settings.seed,instance_id,'template_sampling')
    sampled=r.choices(templates,weights=[t.frequency for t in templates],k=task_count)
    fleet=select_fleet(vehicles,tuple((t.required_category,t.minimum_tonnage) for t in sampled),vehicle_count,int(stable_hash((settings.seed,instance_id))[:16],16))
    if table is None:
        table=RouteTable(road,[(t.origin_lon,t.origin_lat) for t in sampled]+[(t.destination_lon,t.destination_lat) for t in sampled]+[(v.initial_lon,v.initial_lat) for v in fleet],settings.speed_kmh)
    tasks=[]
    for i,t in enumerate(sampled):
        tid=f'{instance_id}-order-{i:04d}';lo,un=handling_minutes(settings.seed,instance_id,tid,t.required_category,settings.handling_ranges)
        tasks.append(Task(tid,tid,t.task_type,t.required_category,t.minimum_tonnage,t.origin_lon,t.origin_lat,t.destination_lon,t.destination_lat,lo,table.time((t.origin_lon,t.origin_lat),(t.destination_lon,t.destination_lat)),un))
    initial=tuple(tuple(table.time((v.initial_lon,v.initial_lat),(t.origin_lon,t.origin_lat)) for t in tasks) for v in fleet)
    successor=tuple(tuple(0. if i==j else table.time((a.destination_lon,a.destination_lat),(b.origin_lon,b.origin_lat)) for j,b in enumerate(tasks)) for i,a in enumerate(tasks))
    temporary=DailyInstance(instance_id,DatasetSplit(split),fleet,tuple(tasks),initial,successor,1.)
    return assign_due_dates(temporary,settings.seed,due_pressure),[t.template_id for t in sampled]

def generate_instance(templates,vehicles,road,settings,**kwargs):return _generate(templates,vehicles,road,settings,**kwargs)[0]

def load_approved_templates(bundle_dir,settings):
    import pandas as pd
    root=Path(bundle_dir);report=json.loads((root/'audit_before.json').read_text(encoding='utf-8'))
    if report.get('passed') is not True:raise ValueError('pre-audit failed')
    templates=tuple(Template(**json.loads(line)) for line in (root/'templates.jsonl').read_text(encoding='utf-8').splitlines())
    sources=json.loads((root/'source_hashes.json').read_text(encoding='utf-8'))
    if sources!=hash_inputs(settings.input_paths()):raise ValueError('template sources changed')
    bundle=TemplateBundle(templates,pd.read_csv(root/'retained_orders.csv',keep_default_na=False,float_precision='round_trip'),pd.DataFrame(),pd.DataFrame(),sources)
    if bundle_fingerprint(bundle)!=report['fingerprint']:raise ValueError('pre-audit template fingerprint invalid')
    return templates,sources

def generate_dataset(bundle_dir,settings):
    root=Path(bundle_dir)
    if (root/'manifest.json').exists():raise FileExistsError('dataset is already frozen')
    templates,sources=load_approved_templates(root,settings);pools=split_templates(templates,settings.seed)
    vehicles=load_vehicles(settings.vehicles_csv);road=routing.RoadNetwork.from_legacy(settings.node_json,settings.paths_json)
    table=RouteTable(road,[(t.origin_lon,t.origin_lat) for t in templates]+[(t.destination_lon,t.destination_lat) for t in templates]+[(v.initial_lon,v.initial_lat) for v in vehicles],settings.speed_kmh)
    plans=[];combos=list(product(settings.fleet_sizes,settings.due_pressures))
    for split in pools:
        for n,count in zip(settings.task_counts,settings.train_counts if split=='train' else (settings.holdout_per_scale,)*len(settings.task_counts)):
            for index in range(count):
                combo=combos[(index//2 if split=='train' and index<18 else index-18 if split=='train' else index)%len(combos)]
                plans.append(dict(instance_id=f'{split}-{n:03d}-{index:03d}',split=split,task_count=n,vehicle_count=combo[0],due_pressure=combo[1],pilot=split=='train' and index<18))
    frozen_files=hash_inputs({'templates':root/'templates.jsonl','retained_orders':root/'retained_orders.csv','audit_before':root/'audit_before.json','router':Path(routing.__file__)})
    records=[];train=[]
    for index,plan in enumerate(plans):
        kwargs={k:v for k,v in plan.items() if k!='pilot'}
        instance,ids=_generate(pools[plan['split']],vehicles,road,settings,table=table,**kwargs)
        folder=root/'instances'/plan['split'];folder.mkdir(parents=True,exist_ok=True)
        p=folder/(instance.instance_id+'.pkl');p.write_bytes(pickle.dumps(instance,protocol=5))
        meta={'source_hashes':sources,'node_json_hash':sources['nodes'],'paths_json_hash':sources['roads'],'config_hash':sources['settings'],'projection_threshold_m':settings.projection_threshold_m,'gps_exclusion_hash':frozen_files['audit_before'],'coordinate_cleaning_version':'reviewed_address_exact_v1','router_version':routing.ROUTER_VERSION,'router_code_hash':frozen_files['router'],'task_ids':[t.task_id for t in instance.tasks],'speed_kmh':settings.speed_kmh,'template_ids':ids,'requirement_source':'assigned_spec_proxy'}
        cache=DailyRoutingCache(tuple(t.task_id for t in instance.tasks),np.asarray([t.loaded_travel_min for t in instance.tasks]),np.asarray(instance.initial_empty_min),np.asarray(instance.successor_empty_min),meta)
        cp=root/'routing'/f'{instance.instance_id}.routing.npz';save_routing_cache(cp,cache)
        records.append({**plan,'template_ids':ids,'instance_path':p.relative_to(root).as_posix(),'cache_path':cp.relative_to(root).as_posix(),'instance_hash':hash_inputs({'x':p})['x'],'cache_hash':hash_inputs({'x':cp})['x'],'cache_fingerprint':cache.fingerprint})
        if plan['split']=='train':train.append(instance)
        if (index+1)%25==0:print(f'generated {index+1}/{len(plans)}',flush=True)
    normalization=_normalization(train)
    # Public categorical vocabulary is problem metadata; numerical moments use train only.
    normalization['vehicle_categories']=list(CATEGORIES);normalization['task_types']=sorted({t.task_type for t in templates})
    # Include all train fleet strata, not merely the first instance's vehicle subset.
    all_train_vehicles=[v for i in train for v in i.vehicles]
    for key,values in (('vehicle_tonnage',[v.tonnage for v in all_train_vehicles]),('longitude',[v.initial_lon for v in all_train_vehicles]+[x for i in train for t in i.tasks for x in (t.origin_lon,t.destination_lon)]),('latitude',[v.initial_lat for v in all_train_vehicles]+[x for i in train for t in i.tasks for x in (t.origin_lat,t.destination_lat)])):
        normalization['continuous_mean'][key]=float(np.mean(values));normalization['continuous_std'][key]=max(float(np.std(values)),1e-8)
    write_json(root/'normalization.json',normalization)
    write_json(root/'template_splits.json',{k:[t.template_id for t in v] for k,v in pools.items()})
    manifest={'version':1,'seed':settings.seed,'source_hashes':sources,'template_files':frozen_files,'normalization_hash':hash_inputs({'x':root/'normalization.json'})['x'],'template_split_hash':hash_inputs({'x':root/'template_splits.json'})['x'],'records':records,'cache_legacy_field_note':'gps_exclusion_hash carries the approved template-audit hash; this version uses reviewed address mapping, not task GPS.','normalization_fit_split':'train'}
    if sources!=hash_inputs(settings.input_paths()):raise ValueError('sources changed during synthesis')
    write_json(root/'manifest.json',manifest)
    return root/'manifest.json'
