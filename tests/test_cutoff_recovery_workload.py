import copy
import json
from pathlib import Path

import pytest
import yaml

from opera.run.cutoff_recovery_workload import build_policy, filter_source, read_policy
from opera.run.finish_figure_inputs import sha


def setup_plan(root):
    manifest = root/'contrasts.yaml'
    manifest.write_text(yaml.safe_dump({'essential_contrasts': {
        'main': {'P5': 'gain(J_L,S_L)', 'R0': 'gain(N_A_L,J_L)'},
        'search': {'DS_FANCY': 'gain(R_PF5E_L,J_L)'}}}))
    source = root/'source.yaml'
    source.write_text(yaml.safe_dump(dict(contrast_manifest=str(manifest))))
    sources = root/'sources.yaml'
    sources.write_text(yaml.safe_dump([dict(source=str(source), source_sha256=sha(source), artifacts=[])]))
    def job(name, models, priority=20, phase='router_fix', seed=42):
        return dict(models=models, priority=priority, dependencies=[], pretraining_epochs=10,
                    source_row=dict(name=f'seed{seed}/L/{name}', phase=phase, seed=seed))
    jobs = dict(main=job('fix_J_OA_OWN', ['J_OA_OWN_L'], 0),
                specialist=job('S_cohort_outcome', ['S_L'], 10, 'supervision'),
                random=job('random', ['J_RI'], 20, 'pretraining_control'),
                fraction=job('fraction', ['J_L_F10'], 20, 'data_efficiency'),
                seed=job('fix_J_OA_OWN_s43', ['J_OA_OWN_s43_L'], seed=43),
                ablation=job('fix_J_OA_OWN_NODIS', ['J_OA_OWN_NODIS_L']),
                gate=job('fix_N_A', ['N_A_L']),
                sampling=job('fix_J_IPW', ['J_IPW_L']),
                original_router=job('fix_R_ORIG', ['R_ORIG_L']),
                sweep=job('fix_R_PF5E', ['R_PF5E_L']),
                sweep_seed=job('fix_R_PF5E_s43', ['R_PF5E_s43_L'], seed=43),
                dependency=job('fix_old_parent', []))
    jobs['ablation']['dependencies'] = ['dependency']
    plan = dict(jobs=jobs, analyses=str(sources), analyses_sha256=sha(sources))
    (root/'queue_plan.yaml').write_text(yaml.safe_dump(plan))
    return plan


def test_policy_defers_search_but_keeps_required_controls_seeds_and_dependencies(tmp_path):
    plan = setup_plan(tmp_path)
    frozen = (tmp_path/'queue_plan.yaml').read_bytes()
    policy = build_policy(tmp_path, plan)
    assert policy['deferred_jobs'] == ['sweep', 'sweep_seed']
    assert policy['retained_jobs'] == 10
    assert (tmp_path/'queue_plan.yaml').read_bytes() == frozen
    assert read_policy(tmp_path, plan)['deferred_jobs'] == []
    (tmp_path/'workload_policy.json').write_text(json.dumps(policy))
    assert read_policy(tmp_path, plan)['deferred_jobs'] == ['sweep', 'sweep_seed']
    (tmp_path/'queue_plan.yaml').write_text('changed')
    with pytest.raises(ValueError, match='different frozen queue'):
        read_policy(tmp_path, plan)


def test_filtered_inventory_keeps_unchanged_sources_and_records_deferrals():
    source = dict(source='/data/comparisons_core/analysis.yaml', artifacts=[
        dict(action='replace', job='keep', artifact=dict(model='J_L')),
        dict(action='replace', job='defer', artifact=dict(model='R_PF5E_L')),
        dict(action='reuse', artifact=dict(model='XP'))])
    original = copy.deepcopy(source)
    result = filter_source(source, dict(deferred_jobs=['defer']))
    assert [a['artifact']['model'] for a in result['artifacts']] == ['J_L', 'XP']
    assert result['recovery_deferred_artifacts'][0]['job'] == 'defer'
    assert source == original
    source['source'] = '/data/comparisons_design_search/analysis.yaml'
    assert filter_source(source, dict(deferred_jobs=['defer']))['recovery_defer_design_search']


def test_worker_finishes_retained_queue_without_claiming_deferred_jobs(tmp_path, monkeypatch):
    from opera.run import cutoff_recovery_worker as worker
    plan = setup_plan(tmp_path)
    bundle = tmp_path/'bundle'
    bundle.mkdir()
    (bundle/'bundle.json').write_text('{}')
    (bundle/'config.yaml').write_text('{}')
    plan.update(bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'))
    for digest, job in plan['jobs'].items():
        job['row'] = dict(seed=42, config_path='config.yaml', run_directory=digest)
    (tmp_path/'queue_plan.yaml').write_text(yaml.safe_dump(plan))
    policy = build_policy(tmp_path, plan)
    (tmp_path/'workload_policy.json').write_text(json.dumps(policy))
    monkeypatch.setattr(worker, 'completed', lambda root, digest, job: digest not in policy['deferred_jobs'])
    def unexpected(*args):
        pytest.fail('A deferred job should not reach readiness checks or claiming')
    monkeypatch.setattr(worker, 'encoder_ready', unexpected)
    worker.work(tmp_path, wait_hours=.001, poll_seconds=.001)


def test_numerical_refresh_does_not_wait_for_deferred_search(tmp_path, monkeypatch):
    from opera.run import cutoff_recovery_results as results
    source = tmp_path/'source.yaml'
    contrasts = tmp_path/'original_contrasts.yaml'
    contrasts.write_text(yaml.safe_dump(dict(essential_contrasts=dict(main={
        'P5': 'gain(J_L,S_L)', 'DS_OLD': 'gain(R_PF5E_L,J_L)'}))))
    source.write_text(yaml.safe_dump(dict(contrast_manifest=str(contrasts),
        extra_contrasts=dict(OLD='gain(R_PF5E_L,J_L)'), design_search=True)))
    (tmp_path/'analyses').mkdir()
    item = dict(source=str(source), source_sha256=sha(source),
        artifacts=[dict(action='replace', job='keep', artifact=dict(model='J_L'))],
        recovery_deferred_artifacts=[dict(job='defer', artifact=dict(model='R_PF5E_L'))])
    monkeypatch.setattr(results, 'rebound_artifacts', lambda *a: (
        [dict(model='J_L'), dict(model='S_L')], {'J_L'}, [], []))
    report = results.prepare_analysis(tmp_path, {}, item, 'paper_registered_00')
    assert report['status'] == 'ready'
    config = yaml.safe_load(Path(report['analysis']).read_text())
    assert not config['design_search'] and config['extra_contrasts'] == {}
    assert 'R_PF5E_L' in config['contrast_touch_models']
    assert config['recovery_deferred_models'] == ['R_PF5E_L']
    manifest = yaml.safe_load(Path(config['contrast_manifest']).read_text())
    assert manifest['essential_contrasts']['main'] == {'P5': 'gain(J_L,S_L)'}
