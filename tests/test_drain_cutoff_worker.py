import json
import signal
import socket

import pytest

from scripts import drain_cutoff_worker as m


def test_identifies_only_queue_parent_for_matching_root(tmp_path):
    root = tmp_path/'data/recovery'
    args = ['python', '-u', '-m', 'opera.run.cutoff_recovery_worker', 'work', '--root', 'data/recovery']
    assert m.worker_root(args, tmp_path) == root
    assert m.worker_root([*args[:4], 'one-job', *args[5:]], tmp_path) is None
    assert m.worker_root(['python', '-m', 'bonsai.run.pretrain'], tmp_path) is None


def claim(root):
    path = root/'neural_runs/fit/.worker_claim.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(pid=111, host=socket.gethostname(), token='same-owner',
        heartbeat_at='old', claimed_at='original')))
    return path


def test_refresh_preserves_owner_and_rejects_changed_token(tmp_path):
    path = claim(tmp_path)
    assert m.owned_claims(tmp_path, 111) == [(path, 'same-owner')]
    assert m.owned_claims(tmp_path, 222) == []
    m.refresh_claim(path, 'same-owner')
    data = json.loads(path.read_text())
    assert data['heartbeat_at'] != 'old'
    assert data['pid'] == 111 and data['claimed_at'] == 'original'
    with pytest.raises(RuntimeError, match='ownership changed'):
        m.refresh_claim(path, 'wrong-owner')


def test_drain_leaves_child_running_and_releases_only_its_own_claim(tmp_path, monkeypatch):
    path = claim(tmp_path)
    other = tmp_path/'neural_runs/other/.worker_claim.json'
    other.parent.mkdir()
    other.write_text(json.dumps(dict(pid=333, host=socket.gethostname(), token='other')))
    monkeypatch.setattr(m, 'validate_worker', lambda *a: None)
    monkeypatch.setattr(m, 'process_state', lambda pid: 'T')
    monkeypatch.setattr(m, 'children', lambda pid: [222])
    monkeypatch.setattr(m, 'command', lambda pid: ['python', 'one-job'])
    signals = []
    parent_live = True
    child_polls = 0
    def live(pid):
        nonlocal child_polls
        if pid == 111:
            return parent_live
        child_polls += 1
        return child_polls == 1
    def kill(pid, sig):
        nonlocal parent_live
        signals.append((pid, sig))
        if sig == signal.SIGTERM:
            parent_live = False
    monkeypatch.setattr(m, 'live', live)
    monkeypatch.setattr(m.os, 'kill', kill)
    monkeypatch.setattr(m.time, 'sleep', lambda *a: None)
    m.drain(tmp_path, 111)
    assert signals == [(111, signal.SIGSTOP), (111, signal.SIGTERM), (111, signal.SIGCONT)]
    assert not path.exists() and other.exists()


def test_interrupted_handover_resumes_original_worker_and_keeps_claim(tmp_path, monkeypatch):
    path = claim(tmp_path)
    monkeypatch.setattr(m, 'validate_worker', lambda *a: None)
    monkeypatch.setattr(m, 'live', lambda pid: True)
    monkeypatch.setattr(m, 'process_state', lambda pid: 'T')
    monkeypatch.setattr(m, 'children', lambda pid: [222])
    monkeypatch.setattr(m, 'command', lambda pid: ['python', 'one-job'])
    signals = []
    monkeypatch.setattr(m.os, 'kill', lambda *a: signals.append(a))
    def interrupt(*a):
        raise KeyboardInterrupt()
    monkeypatch.setattr(m.time, 'sleep', interrupt)
    with pytest.raises(KeyboardInterrupt):
        m.drain(tmp_path, 111)
    assert signals == [(111, signal.SIGSTOP), (111, signal.SIGCONT)]
    assert path.exists()
