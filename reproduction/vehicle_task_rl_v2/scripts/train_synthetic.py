"""Controlled new experiment. No old checkpoint or data is reused for optimization."""
import argparse
import ctypes
from dataclasses import replace
import json
import os
import re
from pathlib import Path
import pickle
import time
import torch
from vehicle_task_rl.config import ExperimentConfig,seed_everything
from vehicle_task_rl.training.synthetic import SyntheticTrainer
from vehicle_task_rl.training.synthetic_evaluation import evaluate_synthetic

def process_alive(pid):
    if os.name=='nt':
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes=(wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD))
        kernel.GetExitCodeProcess.restype=wintypes.BOOL
        kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
        kernel.CloseHandle.restype=wintypes.BOOL
        handle=kernel.OpenProcess(0x1000,False,int(pid))
        if not handle:
            error=ctypes.get_last_error()
            if error==87:return False  # ERROR_INVALID_PARAMETER: process does not exist.
            raise OSError(error,'cannot confirm existing run process status; restart blocked')
        try:
            exitcode=wintypes.DWORD();ok=kernel.GetExitCodeProcess(handle,ctypes.byref(exitcode))
            if not ok:raise OSError(ctypes.get_last_error(),'cannot confirm existing run process status; restart blocked')
            return exitcode.value==259
        finally:kernel.CloseHandle(handle)
    try:os.kill(int(pid),0);return True
    except ProcessLookupError:return False

def smoke_config(cfg,tag=''):
    if tag and not re.fullmatch('[a-z0-9][a-z0-9_-]{0,39}',tag):raise ValueError('invalid smoke tag')
    suffix='_smoke'+('_'+tag if tag else '')
    return replace(cfg,results_dir=cfg.results_dir.with_name(cfg.results_dir.name+suffix),checkpoints_dir=cfg.checkpoints_dir.with_name(cfg.checkpoints_dir.name+suffix),runtime=replace(cfg.runtime,max_stage_wall_hours=.25),evaluation={'every_updates':1},improvement={**cfg.improvement,'pretrain_epochs':2,'pretrain_evaluate_every':1,'total_updates':2,'episodes_per_update':2,'refresh_every_updates':2,'refresh_days':1,'refresh_samples':2,'refresh_imitation_epochs':0})

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('configs/train_synthetic_v1.yaml'));p.add_argument('--device',default='cuda');p.add_argument('--resume',type=Path);p.add_argument('--smoke',action='store_true');p.add_argument('--smoke-tag',default='');p.add_argument('--no-evaluation',action='store_true');a=p.parse_args()
    if a.smoke_tag and not a.smoke:p.error('--smoke-tag requires --smoke')
    cfg=ExperimentConfig.load(a.config)
    if a.smoke:
        cfg=smoke_config(cfg,a.smoke_tag)
    cfg.results_dir.mkdir(parents=True,exist_ok=True);lock=cfg.results_dir/'run.lock'
    if lock.exists():
        old=json.loads(lock.read_text(encoding='utf-8'))
        if process_alive(old['pid']):raise RuntimeError('same run is already active')
        if a.resume is None:raise RuntimeError('stale run lock: resume explicitly, do not restart')
        lock.replace(lock.with_name(f'run.lock.stale-{int(time.time())}'))
    if a.resume is None and (cfg.checkpoints_dir/'latest.pt').exists():raise RuntimeError('existing run checkpoint: use --resume')
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w',encoding='utf-8') as stream:json.dump({'pid':os.getpid(),'start_utc':time.time(),'smoke':a.smoke},stream)
    try:
        seed_everything(cfg.seed);trainer=SyntheticTrainer(cfg,a.device,a.resume,smoke=a.smoke)
        if a.smoke:
            folder=cfg.results_dir/'inputs';folder.mkdir(exist_ok=True)
            for instance in [*trainer.training_instances,*trainer.validation_instances,*trainer._final_instances()]:
                path=folder/(instance.instance_id+'.pkl');payload=pickle.dumps(instance,protocol=5)
                if path.exists() and path.read_bytes()!=payload:raise ValueError('smoke inputs changed')
                if not path.exists():path.write_bytes(payload)
        if trainer.device.type=='cuda':torch.cuda.reset_peak_memory_stats(trainer.device)
        result=trainer.train();print(result,flush=True)
        if not a.no_evaluation and (cfg.checkpoints_dir/trainer._best_checkpoint_name()).exists():evaluate_synthetic(trainer,limit_seconds=900 if a.smoke else 7200)
        if a.smoke:
            records=[json.loads(x) for x in trainer.metrics_path.read_text(encoding='utf-8').splitlines()];updates=[x['update_seconds'] for x in records if x['event']=='ppo_update'];performance={'small_instance_update_seconds':updates,'peak_cuda_memory_bytes':torch.cuda.max_memory_allocated(trainer.device) if trainer.device.type=='cuda' else 0,'formal_speed_warning':'Small 8–20-order smoke timings do not predict full 100–200-order updates. Use actual formal logs for the 4-hour update estimate.'}
            (cfg.results_dir/'smoke_performance.json').write_text(json.dumps(performance,indent=2),encoding='utf-8')
    finally:
        if lock.exists() and json.loads(lock.read_text(encoding='utf-8'))['pid']==os.getpid():lock.unlink()

if __name__=='__main__':main()
