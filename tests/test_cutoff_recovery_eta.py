import json

import pytest
import yaml

from opera.run.cutoff_recovery_eta import completing_attempt_seconds, estimate
from opera.run.finish_figure_inputs import sha


def test_first_completed_attempt_ignores_retry_and_later_reuse(tmp_path):
    path = tmp_path/'attempts.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in [
        dict(status='failed', wall_seconds=999), dict(status='completed', wall_seconds=3600),
        dict(status='completed', wall_seconds=2)])+'\n{"unfinished":')
    assert completing_attempt_seconds(path, {'completed'}) == 3600


def test_estimate_excludes_deferred_and_completed_and_exposes_unknowns(tmp_path, monkeypatch):
    from opera.run import cutoff_recovery_eta as eta
    jobs = {}
    for name in ('pending', 'done', 'deferred', 'unknown'):
        jobs[name] = dict(source_bundle=str(tmp_path/'old/bundles/current'),
            source_row=dict(run_directory=name), row=dict(run_directory=name))
    plan = dict(jobs=jobs)
    (tmp_path/'queue_plan.yaml').write_text(yaml.safe_dump(plan))
    (tmp_path/'workload_policy.json').write_text(json.dumps(dict(profile='paper_first',
        deferred_jobs=['deferred'], queue_plan_sha256=sha(tmp_path/'queue_plan.yaml'))))
    path = tmp_path/'old/neural_runs/pending/worker_attempts.jsonl'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(status='completed', wall_seconds=7200)))
    monkeypatch.setattr(eta, 'completed', lambda root, digest, job: digest == 'done')
    report = estimate(tmp_path, gpus=8, productive_hours_per_day=12)
    assert report['remaining_measured_subset_gpu_hours'] == 2
    assert report['counts']['unfinished_without_historical_timing'] == 1
    assert report['ideal_remaining_fit_hours_for_measured_subset'] == 2  # one indivisible fit
    assert report['projected_days_for_measured_subset'] == pytest.approx(2/12)
