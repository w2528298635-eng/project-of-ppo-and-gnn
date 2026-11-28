"""Keep the OS exit observation and final publication in one parent process.

This is a future-run boundary, not a way to reopen a sealed PPO experiment.
The run-specific callback returns an in-memory candidate only. This parent
validates it and writes the final success summary last.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

def _execute_owned(*args, **kwargs):
    # The owned-process boundary is independent of the ML runtime.
    from experiments.owned_windows_process_20261012 import execute_owned
    return execute_owned(*args, **kwargs)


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


def _require_clean_exit(info):
    if (info.get('owner_exited') is not True or
            info.get('descendants_exited') is not True or
            info.get('timed_out') is not False or
            info.get('descendant_cleanup_required') is not False or
            any(type(info.get(key)) is not int or info[key] != 0 for key in
                ('actual_returncode', 'launcher_returncode', 'returncode'))):
        raise ValueError('Actual/launcher/descendant clean exit required')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _digest(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode('utf-8')).hexdigest()


def verified_publication(root, run):
    """Require the matching parent commit, positive summary, and closed budget."""
    if not isinstance(run, str) or re.fullmatch(r'[A-Za-z0-9_-]+', run) is None:
        return False
    root = Path(root)
    diag, out = root/'diagnostics'/run, root/'results'/run
    try:
        summary = _read(out/'summary.json')
        budget = _read(diag/'budget.json')
        commit = _read(diag/'coordinator_publication_commit.json')
        witness = _read(diag/'coordinator_observed_exit.json')
        _require_clean_exit(witness)
        return (summary.get('complete') is True and budget.get('complete') is True and
                budget.get('session_start_utc') is None and
                budget.get('epoch') == commit.get('epoch') and
                budget.get('limit_seconds') == commit.get('limit_seconds') and
                budget.get('deadline') == commit.get('deadline') and
                float(budget['elapsed_seconds']) < float(budget['limit_seconds']) and
                float(commit['committed_utc']) < float(budget['deadline']) and
                commit.get('complete') is True and
                commit.get('summary_sha256') == _digest(summary) and
                commit.get('budget_sha256') == _digest(budget) and
                commit.get('witness_sha256') == _digest(witness) and
                commit.get('observed_token') == witness.get('token') and
                isinstance(witness.get('owner_pid'), int) and
                commit.get('observed_pid') == witness.get('owner_pid'))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _fail_closed(diag, out, reason):
    (diag/'coordinator_publication_commit.json').unlink(missing_ok=True)
    summary = out/'summary.json'
    if summary.exists():
        row = _read(summary)
        row.pop('aggregate', None)
        row.update(status='failed_closure', complete=False,
                   assessment='failed_no_comparison', error=reason)
        _atomic_json(summary, row)
    budget = diag/'budget.json'
    if budget.exists():
        row = _read(budget)
        if row.get('session_start_utc') is None:
            row.update(status='failed', complete=False,
                       elapsed_seconds=max(float(row['elapsed_seconds']),
                                           time.time()-float(row['epoch']))+5)
            _atomic_json(budget, row)
        else:
            row.update(status='failed_active_owner_unverified', complete=False)
            _atomic_json(budget, row)
    _atomic_json(diag/'coordinator_publication_failure.json',
                dict(error=reason, complete=False, comparison_allowed=False))


def supervise_and_publish(root, run, command_factory, candidate, *, deadline, reserve):
    """Run one authenticated coordinator; publish only after its actual clean exit.

    ``command_factory(token, supervisor_pid)`` must launch a child that writes
    coordinator_identity.json and waits for the matching nonce ACK. ``candidate``
    receives the observed exit proof and returns a summary dict after run-specific
    scientific receipt checks. It must not publish or mutate the receipt.
    """
    if (not isinstance(run, str) or re.fullmatch(r'[A-Za-z0-9_-]+', run) is None or
            not math.isfinite(deadline) or not math.isfinite(reserve) or reserve < 300):
        raise ValueError('Finite deadline, reserve and simple run name required')
    if time.time() >= deadline-reserve:
        raise TimeoutError('No time for an owned coordinator and publication tail')
    root = Path(root).resolve()
    diag, out = root/'diagnostics'/run, root/'results'/run
    # Refuse junctions and symlinks before the first claim or output write.
    # Even a linked, empty result directory could point at sealed artifacts.
    if any(path.resolve() != path for path in
           (diag, out, root/'checkpoints'/run, root/'snapshots'/run)):
        raise ValueError('Fresh coordinator requires unlinked run directory')
    diag.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    claim = diag/'coordinator_supervisor.claim'
    with claim.open('x', encoding='utf-8') as stream:
        stream.write(token)
    try:
        # The claim is acquired before looking at or mutating any run receipt.
        # A losing caller must never enter the failure writer for the winner.
        if (set(path.name for path in diag.iterdir()) !=
                {'budget.json', 'coordinator_supervisor.claim'} or
                (out.exists() and any(out.iterdir())) or
                any((root/part/run).exists() for part in ('checkpoints', 'snapshots'))):
            raise ValueError('Fresh coordinator only; no retry or resume')
        budget = _read(diag/'budget.json')
        epoch = float(budget['epoch'])
        limit = float(budget['limit_seconds'])
        if budget.get('session_start_utc') is not None:
            raise ValueError('Coordinator active budget cannot launch a second owner')
        if (str(budget.get('status', '')).startswith('failed') or
                int(budget.get('sessions', 0)) != 0):
            raise ValueError('Coordinator sealed budget cannot be reused')
        if (budget.get('deadline') != deadline or
                not all(math.isfinite(v) for v in (epoch, limit)) or
                abs(limit-(deadline-epoch)) > 1 or
                budget.get('complete') is not False):
            raise ValueError('Coordinator fixed deadline differs from budget')
    except BaseException:
        claim.unlink(missing_ok=True)
        raise
    try:
        out.mkdir(parents=True, exist_ok=True)
        command = command_factory(token, os.getpid())
        timeout = deadline-reserve-time.time()
        if timeout <= 0:
            raise TimeoutError('Publication tail no longer available')
        with (out/'coordinator_stdout.log').open('x', encoding='utf-8') as stdout, \
             (out/'coordinator_stderr.log').open('x', encoding='utf-8') as stderr:
            info = _execute_owned(root, command, out=stdout, err=stderr,
                identity=diag/'coordinator_identity.json',
                ack=diag/'coordinator_ack.json', token=token, timeout=timeout,
                cleanup_path=diag/'coordinator_cleanup.json')
        _atomic_json(diag/'coordinator_owner_exit.json', info)
        _require_clean_exit(info)
        if time.time() >= deadline:
            raise TimeoutError('Coordinator ended after publication deadline')
        witness = dict(info, supervisor_pid=os.getpid(), token=token,
                       observed_utc=time.time())
        _atomic_json(diag/'coordinator_observed_exit.json', witness)
        proposed = candidate(root, witness)
        pending, budget = _read(out/'summary.json'), _read(diag/'budget.json')
        if (not isinstance(proposed, dict) or
                proposed.get('complete') is True or
                pending.get('complete') is not False or
                budget.get('complete') is not False):
            raise ValueError('candidate must not publish success')
        spent = float(budget['elapsed_seconds'])
        if (any(proposed.get(key) is not True for key in
                    ('training_complete','safety_verified','owner_exit_verified',
                     'coordinator_exit_verified')) or
                proposed.get('formal_data_modified') is not False or
                budget.get('session_start_utc') is not None or
                budget.get('deadline') != deadline or
                budget.get('epoch') != epoch or
                budget.get('limit_seconds') != limit or
                not all(math.isfinite(value) for value in (spent, epoch, limit)) or
                abs(limit-(deadline-epoch)) > 1 or
                spent < witness['observed_utc']-epoch-1 or spent >= limit or
                any(path.exists() for path in (diag/'coordinator.claim',
                    out/'run.lock',out/'run.lock.claim')) or
                time.time()+5 >= deadline):
            raise ValueError('Publication did not satisfy safety and deadline gates')
        # Account for the actual parent-side tail before any positive receipt.
        budget.update(status='complete', complete=True,
                      elapsed_seconds=max(spent, time.time()-epoch)+5)
        if budget['elapsed_seconds'] >= limit:
            raise ValueError('Publication tail exceeds fixed budget')
        final = dict(proposed, status='complete', complete=True)
        commit = dict(summary_sha256=_digest(final),
                      budget_sha256=_digest(budget), witness_sha256=_digest(witness),
                      observed_token=token, observed_pid=info.get('owner_pid'),
                      epoch=epoch, limit_seconds=limit, deadline=deadline,
                      committed_utc=time.time(), complete=True)
        if time.time()+5 >= deadline:
            raise TimeoutError('Publication tail no longer available')
        _atomic_json(diag/'budget.json', budget)
        # Consumers require both this marker and the matching final summary.
        _atomic_json(diag/'coordinator_publication_commit.json', commit)
        _atomic_json(out/'summary.json', final)
        if not verified_publication(root, run) or time.time() >= deadline:
            raise ValueError('On-disk publication verification or deadline failed')
        return final
    except BaseException as exc:
        _fail_closed(diag, out, f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if claim.exists() and claim.read_text(encoding='utf-8') == token:
            claim.unlink()
