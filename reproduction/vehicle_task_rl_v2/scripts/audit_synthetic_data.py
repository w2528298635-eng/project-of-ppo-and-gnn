from dataclasses import asdict
import json
import pickle
from pathlib import Path
from vehicle_task_rl.synthetic.settings import SyntheticSettings
from vehicle_task_rl.synthetic.audit import audit_dataset,baseline_difficulty,difficulty_gate,write_json

def main():
    s=SyntheticSettings.load(Path('configs/synthetic_data_v1.yaml'));root=s.output_root
    report=audit_dataset(root,s)
    write_json(root/'audit_structural.json',asdict(report))
    if not report.passed:
        write_json(root/'audit_after.json',asdict(report));raise RuntimeError(f'structural audit failed: {report.issues}')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    pilots=[pickle.loads((root/r['instance_path']).read_bytes()) for r in manifest['records'] if r['pilot']]
    baseline=baseline_difficulty(pilots);baseline.to_csv(root/'pilot_baselines.csv',index=False,encoding='utf-8-sig')
    gate=difficulty_gate(baseline)
    final={**asdict(report),'passed':report.passed and gate.passed,'issues':list(report.issues)+list(gate.issues),'difficulty':asdict(gate)}
    write_json(root/'audit_after.json',final)
    (root/'合成后数据审核.md').write_text('# 合成后数据审核\n\n'+('通过。' if final['passed'] else '未通过，禁止训练。')+'\n\n'+json.dumps(report.summary,ensure_ascii=False,indent=2)+'\n\n'+'\n'.join(report.warnings),encoding='utf-8')
    (root/'训练难度与预期分析.md').write_text('# 训练难度与预期分析\n\n仅使用54个训练先导实例、三条启发式。未评估测试集算法成绩。\n\n'+json.dumps(gate.summary,ensure_ascii=False,indent=2)+'\n\n'+('有非零拖期且不属于全局退化，允许进入训练。' if gate.passed else '难度警戒触发：'+str(gate.issues))+'\n\n不能承诺收敛或胜出。',encoding='utf-8')
    import pandas as pd
    rows=[]
    for instance in pilots[:2]:
        for t in instance.tasks[:10]:rows.append({'instance_id':instance.instance_id,**asdict(t)})
    pd.DataFrame(rows).to_csv(root/'数据样例.csv',index=False,encoding='utf-8-sig')
    print('AUDIT',final['passed'],gate.summary,flush=True)
    if not final['passed']:raise SystemExit(2)

if __name__=='__main__':main()
