"""The publication parent must observe a real owned exit before publishing."""
import json
import os
from pathlib import Path
import sys
import time
import _winapi

import pytest

from experiments import ppo_owned_publication_20261012 as publication
from experiments.ppo_owned_publication_20261012 import supervise_and_publish


RUN = 'owned_publication_test'


def _fixture(root, *, deadline):
    diag, out = root/'diagnostics'/RUN, root/'results'/RUN
    diag.mkdir(parents=True)
    out.mkdir(parents=True)
    (diag/'budget.json').write_text(json.dumps(dict(
        epoch=time.time()-10, deadline=deadline,
        limit_seconds=deadline-(time.time()-10),
        elapsed_seconds=10, session_start_utc=None, status='pending_coordinator_exit',
        complete=False)), encoding='utf-8')
    return diag, out


def _command(diag, out, *, exit_code, spawn_descendant=False, pause=0):
    worker = """import json,os,subprocess,sys,time
from pathlib import Path
identity,ack,summary,budget_path=map(Path,sys.argv[1:5])
token,supervisor,spawn,pause,code=sys.argv[5],int(sys.argv[6]),int(sys.argv[7]),float(sys.argv[8]),int(sys.argv[9])
identity.write_text(json.dumps(dict(pid=os.getpid(),launcher_pid=os.getppid(),supervisor_pid=supervisor,token=token)))
end=time.monotonic()+8
while not ack.exists() and time.monotonic()<end:time.sleep(.01)
if not ack.exists() or json.loads(ack.read_text())!=dict(pid=os.getpid(),token=token):sys.exit(9)
summary.write_text(json.dumps(dict(status='verified_pending_exit',complete=False,training_complete=True,safety_verified=True,formal_data_modified=False)))
if spawn:
    child=subprocess.Popen([getattr(sys,'_base_executable',sys.executable),'-B','-c','import time;time.sleep(30)'])
    time.sleep(.3)
    (budget_path.parent/'descendant_probe.json').write_text(json.dumps(dict(pid=child.pid,poll=child.poll())))
time.sleep(pause)
budget=json.loads(budget_path.read_text())
budget['elapsed_seconds']=max(budget['elapsed_seconds'],time.time()-budget['epoch'])
budget_path.write_text(json.dumps(budget))
sys.exit(code)
"""
    launcher = """import subprocess,sys
worker=sys.argv[1]
result=subprocess.run([sys.executable,'-B','-c',worker,*sys.argv[2:]])
sys.exit(result.returncode)
"""
    return lambda token, supervisor: [
        sys.executable, '-B', '-c', launcher, worker,
        str(diag/'coordinator_identity.json'),
        str(diag/'coordinator_ack.json'), str(out/'summary.json'),
        str(diag/'budget.json'), token,
        str(supervisor), str(int(spawn_descendant)), str(pause), str(exit_code)]


def _fake_owned(root, command, *, identity, ack, token, **kwargs):
    code = int(command[-1])
    Path(identity).write_text(json.dumps(dict(pid=4242, token=token)))
    Path(ack).write_text(json.dumps(dict(pid=4242, token=token)))
    summary = Path(kwargs['out'].name).with_name('summary.json')
    summary.write_text(json.dumps(dict(status='verified_pending_exit', complete=False,
        training_complete=True, safety_verified=True, formal_data_modified=False)))
    return dict(owner_pid=4242, owner_exited=True, timed_out=False,
        descendants_exited=True, descendant_cleanup_required=False,
        actual_returncode=code, launcher_returncode=0, returncode=code)


def test_clean_owned_exit_publishes_before_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', _fake_owned)
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)

    def candidate(root, witness):
        assert witness['actual_returncode'] == 0
        assert witness['descendants_exited'] is True
        assert (diag/'coordinator_observed_exit.json').exists()
        row = json.loads((out/'summary.json').read_text())
        assert row['complete'] is False
        row.update(owner_exit_verified=True, coordinator_exit_verified=True)
        return row

    result = supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                                   candidate, deadline=deadline, reserve=300)
    assert result['complete'] is True
    assert result['coordinator_exit_verified'] is True
    assert json.loads((out/'summary.json').read_text())['complete'] is True
    assert (diag/'coordinator_publication_commit.json').exists()
    assert json.loads((diag/'budget.json').read_text())['complete'] is True
    assert not (diag/'coordinator_supervisor.claim').exists()
    assert publication.verified_publication(tmp_path, RUN) is True
    original_summary = (out/'summary.json').read_text()
    row = json.loads((out/'summary.json').read_text())
    row['aggregate'] = {'tampered': True}
    (out/'summary.json').write_text(json.dumps(row))
    assert publication.verified_publication(tmp_path, RUN) is False
    (out/'summary.json').write_text(original_summary)
    original_budget = (diag/'budget.json').read_text()
    budget = json.loads(original_budget)
    budget['elapsed_seconds'] = 0
    (diag/'budget.json').write_text(json.dumps(budget))
    assert publication.verified_publication(tmp_path, RUN) is False
    (diag/'budget.json').write_text(original_budget)
    witness_path = diag/'coordinator_observed_exit.json'
    witness = json.loads(witness_path.read_text())
    witness['timed_out'] = True
    witness_path.write_text(json.dumps(witness))
    assert publication.verified_publication(tmp_path, RUN) is False
    assert not (diag/'coordinator_publication_failure.json').exists()


def test_failed_owned_exit_cannot_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', _fake_owned)
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)

    def candidate(root, witness):
        (out/'forbidden_publication').write_text('called')

    with pytest.raises(ValueError, match='clean exit'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=3),
                              candidate, deadline=deadline, reserve=300)
    assert not (out/'forbidden_publication').exists()
    summary = json.loads((out/'summary.json').read_text())
    assert summary['complete'] is False
    assert summary['assessment'] == 'failed_no_comparison'
    assert json.loads((diag/'budget.json').read_text())['complete'] is False


def test_insufficient_tail_rejects_before_launch(tmp_path):
    deadline = time.time()+1
    diag, out = _fixture(tmp_path, deadline=deadline)

    with pytest.raises(TimeoutError):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              lambda *_: None, deadline=deadline, reserve=300)
    assert not (diag/'coordinator_identity.json').exists()
    assert not (out/'coordinator_stdout.log').exists()


def test_underaccounted_publication_is_revoked(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', _fake_owned)
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)

    def candidate(root, witness):
        row = json.loads((out/'summary.json').read_text())
        row.update(owner_exit_verified=True, coordinator_exit_verified=True,
                   aggregate={'wrong': True})
        budget = json.loads((diag/'budget.json').read_text())
        budget.update(elapsed_seconds=0)
        (diag/'budget.json').write_text(json.dumps(budget))
        return row

    with pytest.raises(ValueError, match='deadline gates'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              candidate, deadline=deadline, reserve=300)
    summary = json.loads((out/'summary.json').read_text())
    assert summary['complete'] is False
    assert summary['assessment'] == 'failed_no_comparison'
    assert 'aggregate' not in summary
    assert json.loads((diag/'budget.json').read_text())['elapsed_seconds'] >= 10
    assert not (diag/'coordinator_publication_commit.json').exists()


def test_existing_artifact_without_summary_is_not_touched(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', lambda *a, **k: pytest.fail('launched'))
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)
    artifact = out/'old_artifact.json'
    artifact.write_text('{"sealed":true}')
    with pytest.raises(ValueError, match='Fresh coordinator'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              lambda *_: None, deadline=deadline, reserve=300)
    assert artifact.read_text() == '{"sealed":true}'
    assert not (diag/'coordinator_publication_failure.json').exists()


def test_second_caller_cannot_revoke_first_caller(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', lambda *a, **k: pytest.fail('launched'))
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)
    (diag/'coordinator_supervisor.claim').write_text('other-owner')
    with pytest.raises(FileExistsError):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              lambda *_: None, deadline=deadline, reserve=300)
    assert not (diag/'coordinator_publication_failure.json').exists()
    assert json.loads((diag/'budget.json').read_text())['complete'] is False


def test_mismatched_fixed_deadline_rejects_before_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', lambda *a, **k: pytest.fail('launched'))
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)
    with pytest.raises(ValueError, match='fixed deadline'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              lambda *_: None, deadline=deadline+100, reserve=300)
    assert not (diag/'coordinator_publication_failure.json').exists()


def test_command_build_failure_releases_claim_without_touching_budget(tmp_path):
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)

    def bad_command(*_):
        raise RuntimeError('build failure')

    with pytest.raises(RuntimeError, match='build failure'):
        supervise_and_publish(tmp_path, RUN, bad_command,
                              lambda *_: None, deadline=deadline, reserve=300)
    assert not (diag/'coordinator_supervisor.claim').exists()
    assert json.loads((diag/'budget.json').read_text())['complete'] is False


def test_preexisting_checkpoint_blocks_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', lambda *a, **k: pytest.fail('launched'))
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)
    checkpoints = tmp_path/'checkpoints'/RUN
    checkpoints.mkdir(parents=True)
    (checkpoints/'old.pt').write_bytes(b'sealed')
    with pytest.raises(ValueError, match='Fresh coordinator'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              lambda *_: None, deadline=deadline, reserve=300)
    assert (checkpoints/'old.pt').read_bytes() == b'sealed'


def test_linked_results_directory_rejected_before_any_write(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', lambda *a, **k: pytest.fail('launched'))
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)
    sealed = tmp_path/'sealed'
    sealed.mkdir()
    out.rmdir()
    try:
        out.symlink_to(sealed, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f'Windows directory links unavailable: {exc}')
    with pytest.raises(ValueError, match='linked run directory'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              lambda *_: None, deadline=deadline, reserve=300)
    assert not list(sealed.iterdir())
    assert not (diag/'coordinator_supervisor.claim').exists()


def test_resolved_results_escape_rejected_even_without_link_privilege(tmp_path, monkeypatch):
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)
    original_resolve = Path.resolve

    def escaped_resolve(path, *args, **kwargs):
        if path == out:
            return tmp_path/'sealed'
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', escaped_resolve)
    with pytest.raises(ValueError, match='linked run directory'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              lambda *_: None, deadline=deadline, reserve=300)
    assert not (diag/'coordinator_supervisor.claim').exists()


def test_candidate_cannot_prewrite_positive_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', _fake_owned)
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)

    def bad_candidate(root, witness):
        row = json.loads((out/'summary.json').read_text())
        row.update(complete=True, training_complete=True, safety_verified=True,
                   owner_exit_verified=True, coordinator_exit_verified=True)
        (out/'summary.json').write_text(json.dumps(row))
        return row

    with pytest.raises(ValueError, match='candidate'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              bad_candidate, deadline=deadline, reserve=300)
    assert json.loads((out/'summary.json').read_text())['complete'] is False
    assert not (diag/'coordinator_publication_commit.json').exists()


def test_budget_epoch_and_limit_are_immutable_after_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', _fake_owned)
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)

    def candidate(root, witness):
        row = json.loads((out/'summary.json').read_text())
        row.update(owner_exit_verified=True, coordinator_exit_verified=True)
        budget = json.loads((diag/'budget.json').read_text())
        budget['epoch'] += 1
        budget['limit_seconds'] -= 1
        (diag/'budget.json').write_text(json.dumps(budget))
        return row

    with pytest.raises(ValueError, match='deadline gates'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              candidate, deadline=deadline, reserve=300)
    assert not (diag/'coordinator_publication_commit.json').exists()
    assert json.loads((out/'summary.json').read_text())['complete'] is False


def test_active_budget_refuses_second_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', lambda *a, **k: pytest.fail('launched'))
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)
    budget = json.loads((diag/'budget.json').read_text())
    budget['session_start_utc'] = time.time()-1
    (diag/'budget.json').write_text(json.dumps(budget))
    with pytest.raises(ValueError, match='active budget'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              lambda *_: None, deadline=deadline, reserve=300)
    assert not (diag/'coordinator_supervisor.claim').exists()
    assert json.loads((diag/'budget.json').read_text())['session_start_utc'] is not None
    assert not (diag/'coordinator_publication_failure.json').exists()


def test_failed_budget_alone_cannot_be_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', lambda *a, **k: pytest.fail('launched'))
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)
    budget = json.loads((diag/'budget.json').read_text())
    budget.update(status='failed_budget_closure', sessions=1)
    (diag/'budget.json').write_text(json.dumps(budget))
    with pytest.raises(ValueError, match='sealed budget'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              lambda *_: None, deadline=deadline, reserve=300)
    assert not (diag/'coordinator_supervisor.claim').exists()
    assert not (diag/'coordinator_publication_failure.json').exists()


def test_two_second_ledger_gap_is_not_silently_repaired(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, '_execute_owned', _fake_owned)
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)

    def candidate(root, witness):
        row = json.loads((out/'summary.json').read_text())
        row.update(owner_exit_verified=True, coordinator_exit_verified=True)
        budget = json.loads((diag/'budget.json').read_text())
        budget['elapsed_seconds'] = witness['observed_utc']-budget['epoch']-2
        (diag/'budget.json').write_text(json.dumps(budget))
        return row

    with pytest.raises(ValueError, match='deadline gates'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                              candidate, deadline=deadline, reserve=300)
    assert not (diag/'coordinator_publication_commit.json').exists()


@pytest.mark.skipif(os.name != 'nt', reason='Requires Windows Job Objects')
def test_real_windows_job_exit_binding(tmp_path):
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)

    def candidate(root, witness):
        row = json.loads((out/'summary.json').read_text())
        row.update(owner_exit_verified=True, coordinator_exit_verified=True)
        return row

    result = supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=0),
                                   candidate, deadline=deadline, reserve=300)
    assert result['complete'] is True
    assert json.loads((diag/'coordinator_owner_exit.json').read_text())['owner_exited'] is True


@pytest.mark.skipif(os.name != 'nt', reason='Requires Windows Job Objects')
def test_real_nonzero_actual_exit_fails_closed(tmp_path):
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)
    with pytest.raises(ValueError, match='clean exit'):
        supervise_and_publish(tmp_path, RUN, _command(diag,out,exit_code=3),
                              lambda *_: pytest.fail('published'),
                              deadline=deadline, reserve=300)
    proof = json.loads((diag/'coordinator_owner_exit.json').read_text())
    assert proof['actual_returncode'] == 3
    assert proof['launcher_returncode'] == 3
    assert proof['descendants_exited'] is True
    assert json.loads((out/'summary.json').read_text())['complete'] is False


@pytest.mark.skipif(os.name != 'nt', reason='Requires Windows Job Objects')
def test_real_owned_descendant_is_gone_before_publication(tmp_path):
    deadline = time.time()+400
    diag, out = _fixture(tmp_path, deadline=deadline)
    def candidate(root, witness):
        row = json.loads((out/'summary.json').read_text())
        row.update(owner_exit_verified=True, coordinator_exit_verified=True)
        return row

    try:
        result = supervise_and_publish(tmp_path, RUN,
            _command(diag,out,exit_code=0,spawn_descendant=True),
            candidate, deadline=deadline, reserve=300)
    except ValueError as exc:
        assert 'clean exit' in str(exc)
        result = None
    proof = json.loads((diag/'coordinator_owner_exit.json').read_text())
    probe = json.loads((diag/'descendant_probe.json').read_text())
    assert probe['poll'] is None
    assert proof['descendants_exited'] is True
    if proof['descendant_cleanup_required']:
        assert result is None
        assert json.loads((out/'summary.json').read_text())['complete'] is False
    else:
        assert result['complete'] is True
    try:
        handle = _winapi.OpenProcess(0x100000, False, probe['pid'])
    except OSError:
        pass  # The short-lived child has already been reaped.
    else:
        try:
            assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0
        finally:
            _winapi.CloseHandle(handle)


@pytest.mark.skipif(os.name != 'nt', reason='Requires Windows Job Objects')
def test_real_owned_timeout_fails_closed(tmp_path):
    deadline = time.time()+305
    diag, out = _fixture(tmp_path, deadline=deadline)
    with pytest.raises(ValueError, match='clean exit'):
        supervise_and_publish(tmp_path, RUN,
                              _command(diag,out,exit_code=0,pause=15),
                              lambda *_: pytest.fail('published'),
                              deadline=deadline, reserve=300)
    proof = json.loads((diag/'coordinator_owner_exit.json').read_text())
    assert proof['timed_out'] is True
    assert proof['descendants_exited'] is True
    assert json.loads((out/'summary.json').read_text())['complete'] is False
