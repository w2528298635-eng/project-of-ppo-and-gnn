"""Authorized execution boundary; sealed science and old ledgers stay read-only."""
import argparse
from contextlib import contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from experiments.ppo_update_attribution import lifecycle as l

RUN='ppo_campaign_20261010'
EPOCH=1791568772
LIMIT=43200
DEADLINE=1791611972


def source_paths(root):
    root=Path(root)
    return sorted(set([
        *(root/'experiments/ppo_update_attribution').glob('*.py'),
        *(root/'tests/day').glob('test_ppo_update_attribution_*.py'),
        root/'experiments/ppo_campaign_20261010.py',
        root/'tests/day/test_ppo_campaign_20261010.py',
        root/'diagnostics/ppo_campaign_20261010/coordinator.py',
        root/'diagnostics/ppo_update_attribution_20261009/coordinator.py',
        root/'docs/superpowers/specs/2026-10-09-ppo-update-attribution-design.md',
        root/'docs/superpowers/plans/2026-10-09-ppo-update-attribution.md',
        root/'docs/superpowers/plans/2026-10-10-ppo-campaign.md',
    ]))


@contextmanager
def runtime():
    values=dict(RUN=RUN,EPOCH=EPOCH,LIMIT=LIMIT,DEADLINE=DEADLINE,
                source_paths=source_paths,launch_owned=launch_owned)
    previous={name:getattr(l,name) for name in values}
    try:
        for name,value in values.items():setattr(l,name,value)
        yield
    finally:
        for name,value in previous.items():setattr(l,name,value)


def requires_runtime(mode):
    if mode not in ('full','targeted_final','worker'):raise ValueError('Unknown owned mode')
    return mode=='worker'


class ContainedChild:
    """Create suspended; bind the launcher before any Python/import/descendant runs."""
    def __init__(self,command,root,out,err):
        import _winapi,ctypes,msvcrt
        from ctypes import wintypes
        from experiments.ppo_signal_factorial_20261009 import OwnedWindowsJob
        self.api=_winapi;self.handle=None;self.job=None;self.returncode=None
        duplicates=[];thread=None
        try:
            with open(os.devnull,'rb') as null:
                process=_winapi.GetCurrentProcess()
                for stream in (null,out,err):
                    duplicates.append(_winapi.DuplicateHandle(process,msvcrt.get_osfhandle(stream.fileno()),
                        process,0,True,_winapi.DUPLICATE_SAME_ACCESS))
                startup=subprocess.STARTUPINFO()
                startup.dwFlags=subprocess.STARTF_USESTDHANDLES
                startup.hStdInput,startup.hStdOutput,startup.hStdError=duplicates
                startup.lpAttributeList={'handle_list':duplicates}
                self.handle,thread,self.pid,_=_winapi.CreateProcess(command[0],subprocess.list2cmdline(command),
                    None,None,True,0x00000004|subprocess.CREATE_NO_WINDOW,None,str(root),startup)
            # No child thread has run yet, so assignment failure cannot orphan descendants.
            self.job=OwnedWindowsJob(self.handle)
            resume=ctypes.WinDLL('kernel32',use_last_error=True).ResumeThread
            resume.argtypes=[wintypes.HANDLE];resume.restype=wintypes.DWORD
            if resume(thread)==0xffffffff:raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            if self.handle is not None:
                if self.job is not None:self.job.terminate()
                else:_winapi.TerminateProcess(self.handle,1)
                self.wait(timeout=10)
            self.close()
            raise
        finally:
            if thread is not None:_winapi.CloseHandle(thread)
            for handle in duplicates:_winapi.CloseHandle(handle)

    def poll(self):
        if self.api.WaitForSingleObject(self.handle,0)==self.api.WAIT_OBJECT_0:
            self.returncode=self.api.GetExitCodeProcess(self.handle)
        return self.returncode

    def wait(self,timeout=None):
        milliseconds=self.api.INFINITE if timeout is None else max(0,int(timeout*1000))
        if self.api.WaitForSingleObject(self.handle,milliseconds)!=self.api.WAIT_OBJECT_0:
            raise subprocess.TimeoutExpired('owned child',timeout)
        self.returncode=self.api.GetExitCodeProcess(self.handle)
        return self.returncode

    def kill(self):self.job.terminate()

    def close(self):
        if self.job is not None:self.job.close()
        if self.handle is not None:self.api.CloseHandle(self.handle);self.handle=None


def reap_owned(child):
    if child.job.active():child.job.terminate()
    deadline=time.monotonic()+10
    while child.job.active() and time.monotonic()<deadline:time.sleep(.02)
    active=child.job.active()
    code=child.wait(timeout=max(.1,deadline-time.monotonic()))
    if active:raise RuntimeError('Owned startup descendants exit unverified; preserve active meter')
    return dict(launcher_exited=True,launcher_returncode=code,descendants_exited=True,active_processes=active)


def execute_owned(root,command,*,out,err,identity,ack,token,timeout,cleanup_path=None):
    if os.name!='nt' or not math.isfinite(timeout) or timeout<=0:
        raise ValueError('Finite Windows owned launch required')
    child=ContainedChild(command,root,out,err)
    proof_path=Path(cleanup_path) if cleanup_path is not None else Path(root)/'owned_cleanup.json'
    try:
        print(json.dumps(dict(event='contained_launcher',supervisor_pid=os.getpid(),launcher_pid=child.pid,token=token)),flush=True)
        info=l.wait_owned_worker(child,identity,ack,token=token,timeout=timeout)
        settle=time.monotonic()+1
        while child.job.active() and time.monotonic()<settle:time.sleep(.02)
        if child.job.active():
            reap_owned(child)
            info.update(descendant_cleanup_required=True,returncode=1)
        return info
    except BaseException as exc:
        try:
            proof=reap_owned(child)
        except BaseException as cleanup:
            l.publish_json(proof_path,dict(failed=True,launcher_exited=False,descendants_exited=False,
                error=str(exc),cleanup_error=str(cleanup)))
            raise RuntimeError('Owned cleanup unverified; preserve active meter') from cleanup
        l.publish_json(proof_path,dict(**proof,failed=True,error=str(exc)))
        raise
    finally:child.close()


def launch_owned(root,*,prefix,args,timeout,logdir):
    if timeout<=0:raise TimeoutError('No owned launch after deadline')
    d=Path(root)/'diagnostics'/RUN;token=uuid.uuid4().hex
    with (logdir/f'{prefix}_stdout.log').open('x',encoding='utf-8') as out,(logdir/f'{prefix}_stderr.log').open('x',encoding='utf-8') as err:
        command=[sys.executable,'-B','-u','-m','experiments.ppo_campaign_20261010',
            '--mode',prefix,'--token',token,'--supervisor',str(os.getpid()),*args]
        return execute_owned(root,command,out=out,err=err,identity=d/f'{prefix}_identity.json',
            ack=d/f'{prefix}_ack.json',token=token,timeout=timeout,cleanup_path=d/f'{prefix}_cleanup.json')


def coordinator(entry):
    entry=Path(entry).resolve();root=entry.parents[2]
    # Execute the reviewed coordinator logic under this explicitly authorized boundary.
    spec=importlib.util.spec_from_file_location('sealed_ppo_coordinator',root/'diagnostics/ppo_update_attribution_20261009/coordinator.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.__file__=str(entry)
    with runtime():return module.main()


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('targeted-launch','targeted_final','full','worker'),required=True)
    parser.add_argument('--token');parser.add_argument('--supervisor',type=int)
    args=parser.parse_args(argv);root=Path(__file__).resolve().parents[1];d=root/'diagnostics'/RUN
    if args.mode=='targeted-launch':
        source=l.hashes(source_paths(root))
        info=launch_owned(root,prefix='targeted_final',args=[],timeout=min(3600,7200-l.elapsed(d)),logdir=d)
        after=l.hashes(source_paths(root))
        l.publish_json(d/'targeted_gate.json',dict(**info,source_hashes=source,source_after=after))
        l.require_clean_exit(info)
        if source!=after:raise ValueError('Source changed during targeted gate')
        return 0
    l.handshake(d,args.mode,args.token,args.supervisor)
    if requires_runtime(args.mode):
        with runtime():return l.worker(root)
    import pytest
    files=[str(p.relative_to(root)) for p in source_paths(root) if p.parent==root/'tests/day'] if args.mode=='targeted_final' else ['tests']
    return pytest.main([*files,'-q','-ra','--basetemp='+str(d/(args.mode+'_tmp')),'-p','no:cacheprovider'])


if __name__=='__main__':raise SystemExit(main())
