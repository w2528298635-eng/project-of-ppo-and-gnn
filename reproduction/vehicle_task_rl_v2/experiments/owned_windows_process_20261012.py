"""Standard-library Windows Job ownership for future diagnostic coordinators.

The launcher is suspended and privately contained before it can import code or
spawn a descendant. The actual Python child is separately handle-bound before
the nonce ACK permits work. This module never imports the ML stack.
"""
import ctypes
from ctypes import wintypes
import json
import math
import msvcrt
import os
from pathlib import Path
import subprocess
import tempfile
import time
import _winapi


def _atomic_json(path, row):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix='.j', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(row, stream, sort_keys=True)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class OwnedWindowsJob:
    """Private kill-on-close Job; never terminate by enumerated numeric PID."""
    def __init__(self, process_handle):
        c, w = ctypes, wintypes

        class Basic(c.Structure):
            _fields_ = [('ProcessTime', c.c_longlong), ('JobTime', c.c_longlong),
                        ('Flags', w.DWORD), ('MinWorkingSet', c.c_size_t),
                        ('MaxWorkingSet', c.c_size_t), ('ActiveLimit', w.DWORD),
                        ('Affinity', c.c_size_t), ('Priority', w.DWORD),
                        ('Scheduling', w.DWORD)]

        class IO(c.Structure):
            _fields_ = [(name, c.c_ulonglong) for name in
                        ('ReadOps', 'WriteOps', 'OtherOps', 'ReadBytes',
                         'WriteBytes', 'OtherBytes')]

        class Extended(c.Structure):
            _fields_ = [('Basic', Basic), ('IO', IO),
                        ('ProcessMemory', c.c_size_t), ('JobMemory', c.c_size_t),
                        ('PeakProcessMemory', c.c_size_t), ('PeakJobMemory', c.c_size_t)]

        class Accounting(c.Structure):
            _fields_ = [(name, c.c_longlong) for name in
                        ('User', 'Kernel', 'PeriodUser', 'PeriodKernel')] + [
                (name, w.DWORD) for name in
                ('Faults', 'Total', 'Active', 'Terminated')]

        self.c, self.Accounting = c, Accounting
        self.api = c.WinDLL('kernel32', use_last_error=True)
        for name, args, result in (
            ('CreateJobObjectW', [c.c_void_p, w.LPCWSTR], w.HANDLE),
            ('SetInformationJobObject', [w.HANDLE, c.c_int, c.c_void_p, w.DWORD], w.BOOL),
            ('AssignProcessToJobObject', [w.HANDLE, w.HANDLE], w.BOOL),
            ('QueryInformationJobObject',
             [w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.c_void_p], w.BOOL),
            ('TerminateJobObject', [w.HANDLE, w.UINT], w.BOOL),
            ('CloseHandle', [w.HANDLE], w.BOOL),
        ):
            function = getattr(self.api, name)
            function.argtypes, function.restype = args, result
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise c.WinError(c.get_last_error())
        try:
            limits = Extended()
            limits.Basic.Flags = 0x00002000  # KILL_ON_JOB_CLOSE; no breakaway.
            if not self.api.SetInformationJobObject(
                    self.handle, 9, c.byref(limits), c.sizeof(limits)):
                raise c.WinError(c.get_last_error())
            if not self.api.AssignProcessToJobObject(self.handle, process_handle):
                raise c.WinError(c.get_last_error())
        except BaseException:
            self.close()
            raise

    def active(self):
        row = self.Accounting()
        if not self.api.QueryInformationJobObject(
                self.handle, 1, self.c.byref(row), self.c.sizeof(row), None):
            raise self.c.WinError(self.c.get_last_error())
        return row.Active

    def terminate(self):
        if not self.api.TerminateJobObject(self.handle, 1):
            raise self.c.WinError(self.c.get_last_error())

    def close(self):
        if self.handle:
            handle, self.handle = self.handle, None
            if not self.api.CloseHandle(handle):
                raise self.c.WinError(self.c.get_last_error())


class ContainedChild:
    """Start the launcher suspended and bind it before its first instruction."""
    def __init__(self, command, root, out, err):
        self.api, self.handle, self.job, self.returncode = _winapi, None, None, None
        duplicates, thread = [], None
        try:
            with open(os.devnull, 'rb') as null:
                process = _winapi.GetCurrentProcess()
                for stream in (null, out, err):
                    duplicates.append(_winapi.DuplicateHandle(
                        process, msvcrt.get_osfhandle(stream.fileno()), process,
                        0, True, _winapi.DUPLICATE_SAME_ACCESS))
                startup = subprocess.STARTUPINFO()
                startup.dwFlags = subprocess.STARTF_USESTDHANDLES
                startup.hStdInput, startup.hStdOutput, startup.hStdError = duplicates
                startup.lpAttributeList = {'handle_list': duplicates}
                self.handle, thread, self.pid, _ = _winapi.CreateProcess(
                    command[0], subprocess.list2cmdline(command), None, None,
                    True, 0x00000004 | subprocess.CREATE_NO_WINDOW,
                    None, str(root), startup)
            self.job = OwnedWindowsJob(self.handle)
            resume = ctypes.WinDLL('kernel32', use_last_error=True).ResumeThread
            resume.argtypes, resume.restype = [wintypes.HANDLE], wintypes.DWORD
            if resume(thread) == 0xffffffff:
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            if self.handle is not None:
                if self.job is not None:
                    self.job.terminate()
                else:
                    _winapi.TerminateProcess(self.handle, 1)
                self.wait(timeout=10)
            self.close()
            raise
        finally:
            if thread is not None:
                _winapi.CloseHandle(thread)
            for handle in duplicates:
                _winapi.CloseHandle(handle)

    def poll(self):
        if self.api.WaitForSingleObject(self.handle, 0) == self.api.WAIT_OBJECT_0:
            self.returncode = self.api.GetExitCodeProcess(self.handle)
        return self.returncode

    def wait(self, timeout=None):
        milliseconds = self.api.INFINITE if timeout is None else max(0, int(timeout*1000))
        if self.api.WaitForSingleObject(self.handle, milliseconds) != self.api.WAIT_OBJECT_0:
            raise subprocess.TimeoutExpired('owned child', timeout)
        self.returncode = self.api.GetExitCodeProcess(self.handle)
        return self.returncode

    def kill(self):
        self.job.terminate()

    def close(self):
        if self.job is not None:
            self.job.close()
        if self.handle is not None:
            self.api.CloseHandle(self.handle)
            self.handle = None


def _read_identity(path, *, launcher_pid, supervisor_pid, token):
    row = json.loads(Path(path).read_text(encoding='utf-8'))
    if (type(row.get('pid')) is not int or row['pid'] <= 0 or
            type(row.get('launcher_pid')) is not int or
            row['launcher_pid'] <= 0 or
            row.get('supervisor_pid') != supervisor_pid or
            row.get('token') != token or
            row['pid'] in (launcher_pid, supervisor_pid) or
            row['launcher_pid'] in (row['pid'], supervisor_pid)):
        raise ValueError('Worker identity is not bound to this owned launcher')
    return row['pid'], row['launcher_pid']


def _require_job_member(process_handle, job_handle):
    api = ctypes.WinDLL('kernel32', use_last_error=True).IsProcessInJob
    api.argtypes = [wintypes.HANDLE, wintypes.HANDLE,
                    ctypes.POINTER(wintypes.BOOL)]
    api.restype = wintypes.BOOL
    member = wintypes.BOOL()
    if not api(process_handle, job_handle, ctypes.byref(member)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not member.value:
        raise ValueError('Worker identity is not bound to this owned launcher')


def _wait_owned(child, identity, ack, *, token, timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Finite owned-process timeout required')
    deadline = time.monotonic()+timeout
    handle, parent_handle, job = None, None, None
    timed_out, descendant_cleanup = False, False
    try:
        while not Path(identity).exists():
            if child.poll() is not None:
                raise RuntimeError('Launcher exited before worker handshake')
            if time.monotonic() >= deadline:
                raise TimeoutError('No authenticated worker handshake')
            time.sleep(.05)
        owner, parent = _read_identity(identity, launcher_pid=child.pid,
                                       supervisor_pid=os.getpid(), token=token)
        handle = _winapi.OpenProcess(0x00101101, False, owner)
        _require_job_member(handle, child.job.handle)
        if parent != child.pid:
            parent_handle = _winapi.OpenProcess(0x1000, False, parent)
            _require_job_member(parent_handle, child.job.handle)
        job = OwnedWindowsJob(handle)
        _atomic_json(ack, {'token': token, 'pid': owner})
        remaining = max(0., deadline-time.monotonic())
        signaled = _winapi.WaitForSingleObject(handle, int(remaining*1000))
        if signaled == _winapi.WAIT_TIMEOUT:
            timed_out = True
            job.terminate()
        if _winapi.WaitForSingleObject(handle, 10000) != _winapi.WAIT_OBJECT_0:
            raise RuntimeError('Actual Python exit unverified')
        get_code = ctypes.WinDLL('kernel32', use_last_error=True).GetExitCodeProcess
        get_code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        get_code.restype = wintypes.BOOL
        actual_code = wintypes.DWORD()
        if not get_code(handle, ctypes.byref(actual_code)) or actual_code.value == 259:
            raise RuntimeError('Actual Python exit code unverified')
        settle = time.monotonic()+.2
        while job.active() and time.monotonic() < settle:
            time.sleep(.02)
        if job.active():
            descendant_cleanup = True
            job.terminate()
        cleanup_deadline = time.monotonic()+10
        while job.active() and time.monotonic() < cleanup_deadline:
            time.sleep(.02)
        if job.active():
            raise RuntimeError('Owned descendants exit unverified')
        try:
            code = child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            code, timed_out = child.wait(timeout=10), True
        return dict(owner_pid=owner, owner_exited=True, timed_out=timed_out,
                    descendants_exited=True,
                    descendant_cleanup_required=descendant_cleanup,
                    actual_returncode=actual_code.value,
                    launcher_returncode=code,
                    returncode=1 if timed_out or descendant_cleanup else
                    (actual_code.value or code))
    finally:
        if job is not None:
            job.close()
        if handle is not None:
            _winapi.CloseHandle(handle)
        if parent_handle is not None:
            _winapi.CloseHandle(parent_handle)


def _reap_owned(child):
    if child.job.active():
        child.job.terminate()
    deadline = time.monotonic()+10
    while child.job.active() and time.monotonic() < deadline:
        time.sleep(.02)
    if child.job.active():
        raise RuntimeError('Owned descendants exit unverified; preserve active meter')
    code = child.wait(timeout=max(.1, deadline-time.monotonic()))
    return dict(launcher_exited=True, launcher_returncode=code,
                descendants_exited=True, active_processes=0)


def execute_owned(root, command, *, out, err, identity, ack, token, timeout,
                  cleanup_path=None):
    """Return actual/launcher exit proof, or preserve failure evidence."""
    if os.name != 'nt' or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Finite Windows owned launch required')
    child = ContainedChild(command, root, out, err)
    proof_path = Path(cleanup_path) if cleanup_path is not None else Path(root)/'owned_cleanup.json'
    try:
        info = _wait_owned(child, identity, ack, token=token, timeout=timeout)
        settle = time.monotonic()+1
        while child.job.active() and time.monotonic() < settle:
            time.sleep(.02)
        if child.job.active():
            _reap_owned(child)
            info.update(descendant_cleanup_required=True, returncode=1)
        return info
    except BaseException as exc:
        try:
            proof = _reap_owned(child)
        except BaseException as cleanup:
            _atomic_json(proof_path, dict(failed=True, launcher_exited=False,
                                          descendants_exited=False, error=str(exc),
                                          cleanup_error=str(cleanup)))
            raise RuntimeError('Owned cleanup unverified; preserve active meter') from cleanup
        _atomic_json(proof_path, dict(**proof, failed=True, error=str(exc)))
        raise
    finally:
        child.close()
