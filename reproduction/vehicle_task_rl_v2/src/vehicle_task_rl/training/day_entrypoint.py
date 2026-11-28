"""Fail-closed process checks and owner-specific exclusive day-run locks."""
import ctypes
import json
import math
import os
from pathlib import Path
import time
import uuid


def process_alive(pid):
    if type(pid) is not int or pid <= 0:
        raise ValueError('invalid process id; restart blocked')
    if os.name == 'nt':
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if error == 87:
                return False
            raise OSError(error, 'cannot confirm existing run process status; restart blocked')
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                raise OSError(ctypes.get_last_error(), 'cannot confirm existing run process status; restart blocked')
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


class RunLock:
    def __init__(self, root, *, resume=False):
        self.root, self.resume = Path(root), resume
        self.path = self.root / 'run.lock'
        self.owner = uuid.uuid4().hex

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        claim = self.root / 'run.lock.claim'
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError('startup claim exists; concurrent or interrupted startup requires diagnosis') from exc
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump({'pid': os.getpid(), 'owner': self.owner}, stream)
        try:
            return self._acquire()
        finally:
            if claim.is_file() and json.loads(claim.read_text(encoding='utf-8')).get('owner') == self.owner:
                claim.unlink()

    def _acquire(self):
        if self.path.exists():
            prior = self.path.read_bytes()
            old = json.loads(prior.decode('utf-8'))
            if process_alive(old['pid']):
                raise RuntimeError('same run already active')
            if not self.resume:
                raise RuntimeError('stale run lock requires explicit resume')
            if self.path.read_bytes() != prior:
                raise RuntimeError('run lock changed during process check; restart blocked')
            self.path.replace(self.path.with_name(f'run.lock.stale-{int(time.time())}-{self.owner}'))
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError('same run lock acquired concurrently') from exc
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump({'pid': os.getpid(), 'owner': self.owner, 'start_utc': time.time()}, stream)
        return self

    def __exit__(self, *args):
        if self.path.is_file():
            current = json.loads(self.path.read_text(encoding='utf-8'))
            if current.get('owner') == self.owner and current.get('pid') == os.getpid():
                self.path.unlink()


def validate_run_paths(cfg, resume, *, smoke=False):
    run = 'real_template_day_v2_20261005'
    expected_data = cfg.project_root / 'data/synthetic/real_templates_day_v2'
    def valid_name(name):
        return name.startswith(run + '_smoke_') if smoke else name == run
    if (cfg.processed_dir != expected_data or not valid_name(cfg.results_dir.name) or
            not valid_name(cfg.checkpoints_dir.name) or cfg.results_dir.name != cfg.checkpoints_dir.name or
            cfg.results_dir.parent != cfg.project_root / 'results' or
            cfg.checkpoints_dir.parent != cfg.project_root / 'checkpoints'):
        raise ValueError('day-v2 entrypoint refuses legacy/foreign output or data paths')
    if resume is not None and (Path(resume).resolve().parent != cfg.checkpoints_dir.resolve() or Path(resume).name != 'latest.pt'):
        raise ValueError('resume only this day-v2 latest.pt')
    if resume is None and (cfg.checkpoints_dir / 'latest.pt').exists():
        raise RuntimeError('existing checkpoint requires explicit resume')


def verify_probe_choice(cfg, approval):
    from vehicle_task_rl.training.day_probe import select_safe_batch
    path = cfg.project_root / 'diagnostics/day_v2_20261005/day_probe_choice.json'
    if not path.is_file():
        raise ValueError('verified day probe/config choice missing')
    result = json.loads(path.read_text(encoding='utf-8'))
    reward_scale = result.get('reward_scale_min')
    if (not isinstance(reward_scale, (int, float)) or not math.isfinite(reward_scale) or reward_scale <= 0 or
            result.get('final_config_hash') != cfg.normalized_hash or result.get('dataset_approval') != approval or
            result.get('selected_minibatch_size') != cfg.ppo.minibatch_size or
            select_safe_batch(result['batches']) != cfg.ppo.minibatch_size or
            result.get('reward_scale_min') != cfg.improvement.get('reward_scale_min')):
        raise ValueError('verified day probe/model/config/dataset choice differs')
    return result
