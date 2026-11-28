"""Authorized new owned attempt; preserve the original four-hour window.

Sealed files and failed outputs are immutable. The only scientific-path
adaptation is a contiguous copy of validated MC before torch conversion.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
import numpy as np
from experiments import ppo_action_branch_audit_20261010 as sealed
from experiments import ppo_gradient_components_20261009 as cache

RUN='ppo_action_branch_fixed_20261010'
EPOCH=sealed.EPOCH
LIMIT=sealed.LIMIT
DEADLINE=sealed.DEADLINE


def worker_command(supervisor,token):
    return [sys.executable,'-B','-u','-m','experiments.ppo_action_branch_fixed_20261010',
        '--mode','worker','--token',token,'--supervisor',str(supervisor)]


@contextmanager
def runtime():
    previous_run=sealed.RUN;previous_command=sealed.worker_command;previous_validate=cache.validate_record
    def contiguous_mc(record):
        return np.array(previous_validate(record),dtype=np.float64,order='C',copy=True)
    sealed.RUN=RUN;sealed.worker_command=worker_command;cache.validate_record=contiguous_mc
    try:yield
    finally:
        sealed.RUN=previous_run;sealed.worker_command=previous_command;cache.validate_record=previous_validate


def finalize(root,*,observed_session,observed_pid,observed_returncode):
    with runtime():return sealed.finalize(root,observed_session=observed_session,
        observed_pid=observed_pid,observed_returncode=observed_returncode)


def main():
    from experiments.ppo_update_attribution import lifecycle as l
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('coordinator','worker'),required=True)
    parser.add_argument('--token');parser.add_argument('--supervisor',type=int);args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    with runtime():
        if args.mode=='coordinator':return sealed.coordinator(root)
        l.handshake(root/'diagnostics'/RUN,'worker',args.token,args.supervisor)
        return sealed.worker(root)


if __name__=='__main__':raise SystemExit(main())
