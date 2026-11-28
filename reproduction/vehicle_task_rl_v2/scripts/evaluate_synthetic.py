import argparse
from pathlib import Path
from vehicle_task_rl.config import ExperimentConfig
from vehicle_task_rl.training.synthetic import SyntheticTrainer
from vehicle_task_rl.training.synthetic_evaluation import evaluate_synthetic
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('configs/train_synthetic_v1.yaml'));p.add_argument('--device',default='cuda');a=p.parse_args()
    cfg=ExperimentConfig.load(a.config);t=SyntheticTrainer(cfg,a.device,cfg.checkpoints_dir/'latest.pt');f=evaluate_synthetic(t);print('comparison rows',len(f),flush=True)
