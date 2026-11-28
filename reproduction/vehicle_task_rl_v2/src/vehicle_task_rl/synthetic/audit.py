"""Independent checks, immutable evidence and Chinese quality reports."""
from collections import Counter,defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import math
import pandas as pd
from vehicle_task_rl.data.raw import parse_tonnage
from .locations import build_location_index,normalize_address
from .templates import CATEGORIES,CORE,EXCLUDED_BUSINESS,canonical_category,joint_key,stable_hash,order_groups
from .schema import AuditReport
from .sources import hash_inputs

def bundle_fingerprint(bundle):
    return stable_hash({'sources':bundle.source_hashes,'templates':[asdict(t) for t in bundle.templates],'retained':bundle.retained_orders.to_dict('records')})

def audit_templates(bundle,frame,vehicles,road,settings):
    issues=[];locations=build_location_index(settings.node_json)
    counts=Counter(t.required_category for t in bundle.templates)
    for c in CATEGORIES:
        if counts[c]<settings.minimum_templates_per_type:issues.append(f'coverage:{c}:{counts[c]}')
    raw={str(k):g for k,g in order_groups(frame)}
    if len(bundle.retained_orders)+len(bundle.excluded_orders)!=len(raw):issues.append('order_reconciliation')
    if sum(t.frequency for t in bundle.templates)!=len(bundle.retained_orders):issues.append('frequency_reconciliation')
    template_by_id={t.template_id:t for t in bundle.templates}
    if len(template_by_id)!=len(bundle.templates):issues.append('duplicate_template_id')
    for row in bundle.retained_orders.to_dict('records'):
        g=raw.get(row['order_id'])
        if g is None:issues.append('source_order_missing');continue
        first=g.iloc[0]
        if row['origin_address']!=str(first['起始地址']) or row['destination_address']!=str(first['送达地址']):issues.append('source_address_mismatch')
        if any(g[c].map(lambda x:canonical_category(x) if c=='车辆类型' else normalize_address(x) if c in ('起始地址','送达地址') else str(x).strip()).nunique(dropna=False)!=1 for c in CORE):issues.append('source_core_conflict')
        ids=g['车辆编号'].map(lambda x:str(x).strip())
        if ids.eq('').any() or ids.nunique()!=1:issues.append('source_vehicle_conflict')
        if row['required_category']!=canonical_category(first['车辆类型']) or row['minimum_tonnage']!=parse_tonnage(first['车辆规格']):issues.append('source_spec_mismatch')
        if str(first['业务大类']).strip()=='吊装' or str(first['业务小类']).strip() in EXCLUDED_BUSINESS:issues.append('non_transport_retained')
        if not any(v.category==row['required_category'] and v.tonnage>=row['minimum_tonnage'] for v in vehicles):issues.append('incompatible_retained_order')
        for side,col in (('origin','起始地址'),('destination','送达地址')):
            loc=locations.resolve(first[col])
            if loc.status!='matched' or (loc.location_id,loc.lon,loc.lat)!=(row[side+'_id'],row[side+'_lon'],row[side+'_lat']):issues.append('source_location_mismatch')
            if loc.status=='matched':
                p=road.project(loc.location_id,loc.lon,loc.lat)
                x,y=road.to_xy(loc.lon,loc.lat);bounds=road.bounds_xy;m=settings.bbox_margin_m
                if p.snap_distance_m>settings.projection_threshold_m or not(bounds[0]-m<=x<=bounds[2]+m and bounds[1]-m<=y<=bounds[3]+m):issues.append('retained_geometry_invalid')
        if row['origin_id']==row['destination_id'] or (row['origin_lon'],row['origin_lat'])==(row['destination_lon'],row['destination_lat']):issues.append('retained_same_location')
        t=template_by_id.get(row.get('template_id'))
        if not t or joint_key(row)!=joint_key(asdict(t)):issues.append('template_key_mismatch')
    if hash_inputs(settings.input_paths())!=bundle.source_hashes:issues.append('sources_changed')
    summary={'source_rows':len(frame),'source_orders':len(raw),'retained_orders':len(bundle.retained_orders),'excluded_orders':len(bundle.excluded_orders),'templates':len(bundle.templates),'templates_by_category':dict(counts),'retained_by_category':bundle.retained_orders.required_category.value_counts().to_dict() if len(bundle.retained_orders) else {},'exclusion_primary':bundle.excluded_orders.primary_reason.value_counts().to_dict() if len(bundle.excluded_orders) else {},'pending_address_entries':len(bundle.pending_addresses)}
    return AuditReport(not issues,tuple(sorted(set(issues))),('需求规格来自实际派车吨位代理，不是真实最低需求。','地点可解析样本有覆盖偏差，不能代表全厂车型分布。','装卸时长与交期为后续实验假设；不采用错误完工时间。'),summary,bundle_fingerprint(bundle))

def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8')

def write_template_bundle(bundle,report,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'templates.jsonl').exists():raise FileExistsError('template library already frozen')
    for name,frame in (('retained_orders',bundle.retained_orders),('excluded_orders',bundle.excluded_orders),('pending_addresses',bundle.pending_addresses)):
        frame.to_csv(output/f'{name}.csv',index=False,encoding='utf-8-sig')
    write_json(output/'audit_before.json',asdict(report));write_json(output/'source_hashes.json',bundle.source_hashes)
    text='# 合成前数据审核\n\n'+('审核通过。' if report.passed else '审核未通过，禁止合成。')+'\n\n'
    text+='## 数量与覆盖\n\n'+json.dumps(report.summary,ensure_ascii=False,indent=2)+'\n\n## 重要限制\n\n'+'\n'.join('- '+x for x in report.warnings)+'\n\n## 问题\n\n'+('\n'.join(report.issues) or '无硬错误。')+'\n'
    (output/'合成前数据审核.md').write_text(text,encoding='utf-8')
    if report.passed:
        (output/'templates.jsonl').write_text(''.join(json.dumps(asdict(t),ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for t in bundle.templates),encoding='utf-8')

def validate_instance(instance,settings):
    import numpy as np
    issues=[];n=instance.n_tasks
    if not n or len({t.task_id for t in instance.tasks})!=n:issues.append('duplicate_or_missing_orders')
    if len({v.vehicle_id for v in instance.vehicles})!=len(instance.vehicles):issues.append('duplicate_vehicles')
    if not math.isfinite(instance.h_ref) or instance.h_ref<=0:issues.append('invalid_horizon')
    initial=np.asarray(instance.initial_empty_min);successor=np.asarray(instance.successor_empty_min)
    if initial.shape!=(len(instance.vehicles),n) or successor.shape!=(n,n):return issues+['route_shape']
    if any(not np.isfinite(a).all() or (a<0).any() for a in (initial,successor)):issues.append('route_finite_nonnegative')
    for i,t in enumerate(instance.tasks):
        numeric=(t.minimum_tonnage,t.origin_lon,t.origin_lat,t.destination_lon,t.destination_lat,t.load_min,t.unload_min,t.loaded_travel_min,t.earliest_completion_min,t.due_min)
        if not all(math.isfinite(x) for x in numeric):issues.append('task_finite');continue
        if t.minimum_tonnage<=0 or t.loaded_travel_min<0:issues.append('invalid_task_values')
        compatible=[r for r,v in enumerate(instance.vehicles) if v.category==t.required_category and v.tonnage>=t.minimum_tonnage]
        if not compatible:issues.append('no_compatible_vehicle');continue
        bounds=settings.handling_ranges.get(t.required_category)
        if bounds is None or any(not bounds[0]<=x<=bounds[1] or x!=int(x) for x in (t.load_min,t.unload_min)):issues.append('handling_out_of_range')
        earliest=min(initial[r,i] for r in compatible)+t.processing_min
        if not np.isclose(earliest,t.earliest_completion_min,rtol=0,atol=1e-8):issues.append('earliest_mismatch')
        if t.due_min<t.earliest_completion_min or t.due_min%5!=0:issues.append('due_invalid')
    return sorted(set(issues))

def dataset_seal(root,manifest=None):
    root=Path(root);manifest=manifest or json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    files={'manifest':root/'manifest.json','normalization':root/'normalization.json','splits':root/'template_splits.json','templates':root/'templates.jsonl','retained_orders':root/'retained_orders.csv','audit_before':root/'audit_before.json','source_hashes':root/'source_hashes.json'}
    for r in manifest['records']:
        for key in ('instance_path','cache_path'):
            path=(root/r[key]).resolve()
            if not path.is_relative_to(root.resolve()):raise ValueError('manifest path escapes dataset')
            files[r['instance_id']+'/'+key]=path
    return stable_hash(hash_inputs(files))

def audit_dataset(dataset_root,settings):
    import pickle
    import numpy as np
    from .generation import load_approved_templates,rng_for
    from vehicle_task_rl.routing.road_network import RoadNetwork
    from vehicle_task_rl.routing.cache import load_routing_cache
    root=Path(dataset_root);manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'));issues=[]
    templates,sources=load_approved_templates(root,settings);byid={t.template_id:t for t in templates}
    if manifest['source_hashes']!=sources:issues.append('manifest_sources_changed')
    frozen=hash_inputs({'templates':root/'templates.jsonl','retained_orders':root/'retained_orders.csv','audit_before':root/'audit_before.json','router':Path(__import__('vehicle_task_rl.routing.road_network',fromlist=['x']).__file__)})
    if frozen!=manifest['template_files']:issues.append('template_files_changed')
    if hash_inputs({'x':root/'normalization.json'})['x']!=manifest['normalization_hash']:issues.append('normalization_changed')
    if hash_inputs({'x':root/'template_splits.json'})['x']!=manifest['template_split_hash']:issues.append('split_file_changed')
    split_ids=json.loads((root/'template_splits.json').read_text(encoding='utf-8'))
    for a,b in (('train','validation'),('train','test'),('validation','test')):
        if set(split_ids[a])&set(split_ids[b]):issues.append('cross_pool_template_overlap')
    if set(x for ids in split_ids.values() for x in ids)!=set(byid):issues.append('template_split_coverage')
    records=manifest['records'];counter=Counter((r['split'],r['task_count']) for r in records)
    for split in ('train','validation','test'):
        expected=settings.train_counts if split=='train' else (settings.holdout_per_scale,)*len(settings.task_counts)
        for n,count in zip(settings.task_counts,expected):
            if counter[(split,n)]!=count:issues.append('instance_count_invalid')
    if len({r['instance_id'] for r in records})!=len(records):issues.append('instance_id_duplicate')
    actual={p.relative_to(root).as_posix() for p in (root/'instances').rglob('*.pkl')}
    if actual!={r['instance_path'] for r in records}:issues.append('instance_inventory_changed')
    road=RoadNetwork.from_legacy(settings.node_json,settings.paths_json);point_cache={}
    def point(coords):
        if coords not in point_cache:point_cache[coords]=road.project(str(coords),*coords)
        return point_cache[coords]
    def direct(a,b):return road.distance_m(point(a),point(b))/(settings.speed_kmh*1000/60)
    distributions=defaultdict(list);train=[];pilot_ids=[]
    for number,r in enumerate(records):
        ip=root/r['instance_path'];cp=root/r['cache_path']
        if hash_inputs({'x':ip})['x']!=r['instance_hash']:issues.append(r['instance_id']+':instance_hash')
        if hash_inputs({'x':cp})['x']!=r['cache_hash']:issues.append(r['instance_id']+':cache_hash')
        instance=pickle.loads(ip.read_bytes());cache=load_routing_cache(cp,expected_fingerprint=r['cache_fingerprint'])
        issues.extend(r['instance_id']+':'+x for x in validate_instance(instance,settings))
        if instance.instance_id!=r['instance_id'] or instance.split.value!=r['split'] or instance.n_tasks!=r['task_count'] or len(instance.vehicles)!=r['vehicle_count']:issues.append(r['instance_id']+':manifest_mismatch')
        if len(r['template_ids'])!=instance.n_tasks:issues.append(r['instance_id']+':missing_template_ids');continue
        for task,tid in zip(instance.tasks,r['template_ids']):
            if tid not in split_ids[r['split']]:issues.append(r['instance_id']+':wrong_template_pool');continue
            t=byid[tid]
            fields=('task_type','required_category','minimum_tonnage','origin_lon','origin_lat','destination_lon','destination_lat')
            if any(getattr(task,k)!=getattr(t,k) for k in fields):issues.append(r['instance_id']+':template_task_mismatch')
            loaded=direct((task.origin_lon,task.origin_lat),(task.destination_lon,task.destination_lat))
            if not np.isclose(loaded,task.loaded_travel_min,rtol=0,atol=1e-8):issues.append(r['instance_id']+':loaded_route_mismatch')
            distributions[task.required_category].append((task.load_min,task.loaded_travel_min,task.unload_min,task.due_min))
        if cache.task_ids!=tuple(t.task_id for t in instance.tasks) or not np.array_equal(cache.initial_empty_min,np.asarray(instance.initial_empty_min)) or not np.array_equal(cache.successor_empty_min,np.asarray(instance.successor_empty_min)) or not np.array_equal(cache.loaded_travel_min,np.asarray([t.loaded_travel_min for t in instance.tasks])):issues.append(r['instance_id']+':cache_data_mismatch')
        # Fixed independent routing samples. All loaded paths, 50 successor pairs, 50 initial pairs.
        n=instance.n_tasks;rr=rng_for(settings.seed,r['instance_id'],'route_audit');pairs=set()
        target=min(50,n*(n-1))
        while len(pairs)<target:
            i,j=rr.randrange(n),rr.randrange(n)
            if i!=j:pairs.add((i,j))
        for i,j in pairs:
            a,b=instance.tasks[i],instance.tasks[j]
            if not np.isclose(direct((a.destination_lon,a.destination_lat),(b.origin_lon,b.origin_lat)),instance.successor_empty_min[i][j],atol=1e-8,rtol=0):issues.append(r['instance_id']+':successor_route_mismatch')
        for _ in range(50):
            i,j=rr.randrange(len(instance.vehicles)),rr.randrange(n);v,t=instance.vehicles[i],instance.tasks[j]
            if not np.isclose(direct((v.initial_lon,v.initial_lat),(t.origin_lon,t.origin_lat)),instance.initial_empty_min[i][j],atol=1e-8,rtol=0):issues.append(r['instance_id']+':initial_route_mismatch')
        if r['split']=='train':train.append(instance)
        if r['pilot']:
            if r['split']!='train':issues.append('pilot_not_train')
            pilot_ids.append(r['instance_id'])
        if (number+1)%50==0:print(f'audited {number+1}/{len(records)}',flush=True)
    if len(pilot_ids)!=54:issues.append('pilot_count_invalid')
    normalization=json.loads((root/'normalization.json').read_text(encoding='utf-8'))
    for key,values in (('load_min',[t.load_min for i in train for t in i.tasks]),('unload_min',[t.unload_min for i in train for t in i.tasks]),('due_min',[t.due_min for i in train for t in i.tasks])):
        if not np.isclose(normalization['continuous_mean'][key],np.mean(values),atol=1e-8,rtol=0) or not np.isclose(normalization['continuous_std'][key],max(float(np.std(values)),1e-8),atol=1e-8,rtol=0):issues.append('normalization_not_train_only')
    summary={'instances':len(records),'counts':{f'{s}/{n}':x for (s,n),x in sorted(counter.items())},'pilot_instances':len(pilot_ids),'orders':sum(r['task_count'] for r in records),'stage_and_due_quantiles':{c:{k:[float(x) for x in np.quantile(np.asarray(vals)[:,j],[0,.1,.5,.9,1])] for j,k in enumerate(('load_min','loaded_travel_min','unload_min','due_min'))} for c,vals in distributions.items()},'template_reuse_ratio':sum(r['task_count'] for r in records)/len(templates)}
    return AuditReport(not issues,tuple(sorted(set(issues))),('这是按真实业务组合合成的数据，不是590个真实工作日。','训练/验证/测试的联合模板留出；地点允许重叠。'),summary,dataset_seal(root,manifest))

def baseline_difficulty(instances):
    import time
    from vehicle_task_rl.training.teachers import dispatch_schedule,pair_action_index
    from vehicle_task_rl.env.scheduling import VehicleTaskEnv
    from vehicle_task_rl.env.metrics import compute_metrics
    rows=[]
    for number,instance in enumerate(instances):
        load={}
        for c in CATEGORIES:
            tasks=[t for t in instance.tasks if t.required_category==c];fleet=[v for v in instance.vehicles if v.category==c]
            if tasks:
                maxspec=max(t.minimum_tonnage for t in tasks)
                load[c]={'orders':len(tasks),'vehicles':len(fleet),'maxspec_orders':sum(t.minimum_tonnage==maxspec for t in tasks),'maxspec_vehicles':sum(v.tonnage>=maxspec for v in fleet)}
        for rule in ('ect','edd','min_slack'):
            start=time.perf_counter();schedule=dispatch_schedule(instance,rule);env=VehicleTaskEnv();env.reset(instance)
            for pair in schedule.action_pairs:env.step(pair_action_index(env,pair))
            metrics=compute_metrics(env)
            rows.append({'instance_id':instance.instance_id,'policy':rule,'task_count':instance.n_tasks,'total_tardiness':metrics.total_tardiness,'on_time_rate':metrics.on_time_rate,'final_imbalance':metrics.final_imbalance,'total_empty_travel':metrics.total_empty_travel,'inference_seconds':time.perf_counter()-start,'spec_load':json.dumps(load,ensure_ascii=False)})
        print(f'pilot baselines {number+1}/{len(instances)}',flush=True)
    return pd.DataFrame(rows)

def difficulty_gate(frame):
    import numpy as np
    issues=[]
    if frame.empty:return AuditReport(False,('empty_pilot',),(),{},stable_hash([]))
    if frame.duplicated(['instance_id','policy']).any() or any(set(g.policy)!={'ect','edd','min_slack'} for _,g in frame.groupby('instance_id')):issues.append('incomplete_pilot_rules')
    numeric=frame[['total_tardiness','on_time_rate','final_imbalance']].to_numpy()
    if not np.isfinite(numeric).all() or (numeric<0).any() or (frame.on_time_rate>1).any():issues.append('invalid_pilot_metrics')
    best=frame.sort_values(['total_tardiness','final_imbalance','policy']).drop_duplicates('instance_id');zero=float((best.total_tardiness<=1e-8).mean());extreme=float((best.on_time_rate<=.1+1e-12).mean())
    if zero>=.9:issues.append('too_easy')
    if extreme>=.9:issues.append('too_hard')
    summary={'instances':len(best),'zero_tardiness_fraction':zero,'extreme_lateness_fraction':extreme,'best_total_tardiness':float(best.total_tardiness.sum()),'weighted_on_time_rate':float((best.on_time_rate*best.task_count).sum()/best.task_count.sum())}
    return AuditReport(not issues,tuple(issues),('基线难度只能判断学习空间，不能保证模型收敛或胜过启发式。',),summary,stable_hash(best.drop(columns=['inference_seconds'],errors='ignore').to_dict('records')))

def require_data_approval(dataset_root):
    from .settings import SyntheticSettings
    root=Path(dataset_root);before=json.loads((root/'audit_before.json').read_text(encoding='utf-8'));after=json.loads((root/'audit_after.json').read_text(encoding='utf-8'))
    if before.get('passed') is not True or after.get('passed') is not True or after.get('difficulty',{}).get('passed') is not True:raise ValueError('data quality approval failed')
    if after.get('fingerprint')!=dataset_seal(root):raise ValueError('data changed after audit')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    s=SyntheticSettings.load(Path(__file__).resolve().parents[3]/'configs/synthetic_data_v1.yaml')
    if manifest['source_hashes']!=hash_inputs(s.input_paths()):raise ValueError('source/config changed after audit')
    return {**manifest['source_hashes'],'dataset_seal':after['fingerprint'],'manifest':hash_inputs({'x':root/'manifest.json'})['x']}
