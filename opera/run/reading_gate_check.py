"""Exploratory post-test reading check (R_EA_GATE); never changes registered fits.

Pre-specified in docs/READING_GATE_CHECK_20261129.md before any result. One
refit of the corrected seed-42 adapted OPERA recipe (R_EA) in which the
outcome-specific attention reading is made trainable:

1. reading gate opened at initialisation: tanh(gate) = 0.5 for every outcome;
2. outcome queries drawn at token scale, N(0, 1.0): the encoder's final token
   states are LayerNorm outputs (unit per-dimension scale at a unit gain), so
   their norms are about sqrt(hidden); the registered N(0, 0.02) queries are
   50 times smaller (the same random draws, rescaled);
3. no weight decay on the reading gates and outcome queries.

Everything else (encoder checkpoint, seed, data, optimizer, epochs, selection,
own corrections, horizons, exports) is cloned from the registered R_EA job and
checked to be byte-for-byte identical. The fit uses the same claim/receipt path
(``opera.run.cutoff_recovery_worker one-job``) as every corrected fit, in its
own queue root, so no other worker can pick it up.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

from opera.run.cutoff_recovery_worker import read, completed, encoder_ready
from opera.run.finish_figure_inputs import immutable, sha

ALIAS = 'R_EA_GATE'
REFERENCE = 'R_EA'
SCOPE = 'Exploratory post-test reading check; no primary alias changes'
DIRECTORY = 'reading_gate_check'
GATE_OPEN = 0.5
QUERY_STD = 1.0
CHANGES = {
    'outcome_attention_gate_init': math.atanh(GATE_OPEN),
    'outcome_attention_query_init_std': QUERY_STD,
    'outcome_attention_no_weight_decay': True,
}
QUERY_REASON = ('BONSAI encoder final hidden states pass through nn.LayerNorm (bonsai_nets.BonsaiBase.encode), '
                'so each token has about unit per-dimension scale and norm about sqrt(hidden) at unit gain; '
                'N(0, 1.0) queries have the same expected norm. The registered N(0, 0.02) queries are the same '
                'draws scaled by 1/50. Learned LayerNorm gain/bias are reported (reading_parameters.json), not tuned.')
CONTEXT = ('X', 'XP')
SPLITS = ('held_out', 'tuning')


def directory(root):
    return Path(root)/DIRECTORY


def reading_recipe(source):
    """The registered R_EA config with only the three pre-specified reading settings changed."""
    risk = source.get('competing_risk', {})
    if risk.get('readout_mode') != 'outcome_attention' or not risk.get('attention_own_corrections'):
        raise ValueError('R_EA is expected to be the J_OA_OWN outcome-attention design')
    if int(risk.get('outcome_attention_query_rank', 0) or 0) != 0:
        raise ValueError('R_EA is expected to use free outcome queries (query_rank 0)')
    if int(source.get('seed', -1)) != 42:
        raise ValueError('Expected the registered seed-42 R_EA recipe')
    defaults = {'outcome_attention_gate_init': 0.0, 'outcome_attention_query_init_std': 0.02,
                'outcome_attention_no_weight_decay': False}
    for key, default in defaults.items():
        if risk.get(key, default) != default:
            raise ValueError(f'R_EA already sets {key}; refusing to clone')
    candidate = copy.deepcopy(source)
    candidate['competing_risk'].update(CHANGES)
    return candidate


def changed_keys(source, candidate):
    """Every (section, key) that differs; must be exactly the three reading settings."""
    differences = set()
    for key in set(source) | set(candidate):
        if key == 'competing_risk':
            a, b = source.get(key, {}), candidate.get(key, {})
            differences |= {(key, k) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        elif source.get(key) != candidate.get(key):
            differences.add((key, None))
    return differences


def prepare(root):
    from opera.run.cutoff_recovery_epoch20 import reference_job
    from opera.run.prepare_paper_run_bundle import write_bundle
    root = Path(root).resolve()
    plan = read(root/'queue_plan.yaml')
    if sha(Path(plan['bundle'])/'bundle.json') != plan['bundle_sha256']:
        raise ValueError('Frozen recovery bundle changed')
    reference_digest, job = reference_job(plan, REFERENCE)
    path = Path(plan['bundle'])/job['row']['config_path']
    if sha(path) != job['row']['config_sha256']:
        raise ValueError('Corrected R_EA config changed')
    source = read(path)
    candidate = reading_recipe(source)
    expected = {('competing_risk', key) for key in CHANGES}
    if changed_keys(source, candidate) != expected:
        raise ValueError('R_EA_GATE must differ from R_EA only in the three reading settings')
    splits = sorted(set(job['splits']) & set(SPLITS))
    if splits != sorted(SPLITS):
        raise ValueError(f'R_EA job does not evaluate both tuning and held_out: {job["splits"]}')
    base = directory(root)
    key = hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()
    entry = dict(name=f'seed42/{job["row"]["origin"]}/{ALIAS}', phase='supervision', origin=job['row']['origin'],
                 seed=42, condition={}, config=candidate, recovery_models=[ALIAS], source_id=key)
    bundle = base/'bundles/reading_gate'
    if (bundle/'bundle.json').is_file():
        manifest = json.loads((bundle/'bundle.json').read_text())
        actual = {r['source_id']: read(bundle/r['config_path']) for r in manifest['runs']}
        if actual != {key: candidate}:
            raise ValueError('Reading-gate add-on changed; do not overwrite its fit')
    else:
        manifest = write_bundle([entry], bundle, provenance=dict(scope=SCOPE))
    row, = manifest['runs']
    if sha(bundle/row['config_path']) != row['config_sha256']:
        raise ValueError('Reading-gate config changed')
    spec = dict(row=row, family=job['family'], models=[ALIAS], splits=splits, removal_splits=[],
                pretraining_epochs=job.get('pretraining_epochs'), priority=-1,
                dependencies=list(job.get('dependencies', [])), source_config=str(path),
                source_config_sha256=sha(path), reference_job=reference_digest)
    immutable(base/'jobs'/f'{key}.yaml', spec)
    immutable(base/'queue_plan.yaml', dict(bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'),
        jobs={key: spec}, settings='Registered corrected R_EA recipe; three reading settings changed only'))
    receipt = dict(scope=SCOPE, recovery_plan_sha256=sha(root/'queue_plan.yaml'), model=ALIAS,
                   reference_model=REFERENCE, reference_job=reference_digest,
                   reference_config_sha256=job['row']['config_sha256'], queue_root=str(base), job=key,
                   changes=dict(CHANGES), tanh_gate_init=GATE_OPEN, query_init_std=QUERY_STD,
                   query_init_reason=QUERY_REASON, prespecification='docs/READING_GATE_CHECK_20261129.md',
                   lock='Cannot replace R_EA as OPERA (lock sections 4/4b); exploratory and post-test')
    immutable(base/'manifest.yaml', receipt)
    return receipt


def registry(root):
    path = directory(root)/'manifest.yaml'
    if not path.is_file():
        return None
    receipt = read(path)
    if receipt['recovery_plan_sha256'] != sha(Path(root)/'queue_plan.yaml'):
        raise ValueError('Reading-gate registry belongs to another recovery queue')
    return receipt


def fit_details(receipt):
    base = Path(receipt['queue_root'])
    plan = read(base/'queue_plan.yaml')
    job = plan['jobs'][receipt['job']]
    if sha(Path(plan['bundle'])/'bundle.json') != plan['bundle_sha256']:
        raise ValueError('Reading-gate bundle changed')
    path = Path(plan['bundle'])/job['row']['config_path']
    if sha(path) != job['row']['config_sha256']:
        raise ValueError('Reading-gate config changed')
    return base, job, path, read(path)


def fit(root, worker):
    """Train and evaluate through the normal claim/receipt path; one worker only."""
    from opera.run.paper_worker import Claim, record_attempt, record_failure, now
    receipt = registry(root)
    if receipt is None:
        raise ValueError('Run prepare first')
    base, job, _, config = fit_details(receipt)
    digest = receipt['job']
    if completed(base, digest, job):
        return 'evaluated'
    if not encoder_ready(config):
        raise RuntimeError(f'Corrected epoch-10 adapted encoder not ready: {config["dapt_ckpt"]}')
    run = base/'neural_runs'/job['row']['run_directory']
    run.mkdir(parents=True, exist_ok=True)
    failed = run/'worker_failed.json'
    if failed.is_file() and read(failed).get('attempts', 0) >= 2:
        raise RuntimeError(f'Reading-gate fit needs inspection: {run/"recovery_job.log"}')
    claim = Claim(run, worker, 60)
    if not claim.acquire():
        return 'claimed_elsewhere'
    started, status = now(), 'failed'
    try:
        if not completed(base, digest, job):
            print(f'READING GATE FIT {ALIAS}: {run}', flush=True)
            with (run/'recovery_job.log').open('a') as log:
                subprocess.run([sys.executable, '-u', '-m', 'opera.run.cutoff_recovery_worker', 'one-job',
                                '--root', str(base), '--job', digest], check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        if not completed(base, digest, job):
            raise RuntimeError('Reading-gate fit exited without verified evaluations')
        status = 'evaluated'
        failed.unlink(missing_ok=True)
    except Exception as error:
        record_failure(run, worker, error)
        raise
    finally:
        record_attempt(run, worker, started, status)
        claim.release()
    return 'evaluated'


def selected_checkpoint(run):
    from bonsai.functional.checkpointing import verified_training_selection
    selection = verified_training_selection(run)
    return run/selection['best_checkpoint'], selection


def attention_identity(root):
    """Fit identity in the format export_attention_patterns expects."""
    receipt = registry(root)
    base, job, path, _ = fit_details(receipt)
    if not completed(base, receipt['job'], job):
        raise RuntimeError('Reading-gate fit not evaluated yet')
    checkpoint, selection = selected_checkpoint(base/'neural_runs'/job['row']['run_directory'])
    return {'fit': {'model': ALIAS, 'split': 'held_out', 'config': str(path),
                    'config_sha256': job['row']['config_sha256'], 'checkpoint': str(checkpoint),
                    'checkpoint_sha256': selection['best_checkpoint_sha256']}}


def attention_complete(output):
    manifest = output/'manifest.json'
    return (manifest.is_file() and json.loads(manifest.read_text()).get('status') == 'complete'
            and (output/'download_attention_patterns.zip').is_file())


def attention(root):
    base = directory(root)
    output = base/'attention_patterns'
    if attention_complete(output):
        return 'complete'
    identity = attention_identity(root)
    target = base/'attention_fit.json'
    if target.is_file() and json.loads(target.read_text()) != identity:
        raise ValueError('Reading-gate fit identity changed; use a fresh workspace')
    target.write_text(json.dumps(identity, indent=2))
    subprocess.run([sys.executable, '-u', '-m', 'opera.run.export_attention_patterns',
                    '--recovery-root', str(root), '--output-dir', str(output),
                    '--fit-manifest', str(target), '--expected-model', ALIAS], check=True)
    return 'complete' if attention_complete(output) else 'incomplete'


def status(root):
    receipt = registry(root)
    if receipt is None:
        return dict(status='not_prepared')
    base, job, _, config = fit_details(receipt)
    run = base/'neural_runs'/job['row']['run_directory']
    state = ('evaluated' if completed(base, receipt['job'], job) else
             'claimed_check_heartbeat' if (run/'.worker_claim.json').exists() else
             'failed_or_retryable' if (run/'worker_failed.json').exists() else
             'ready' if encoder_ready(config) else 'waiting_for_encoder')
    analysis = base/'analysis/results/analysis_manifest.json'
    archive = base/'download_reading_gate_check.zip'
    return dict(scope=SCOPE, model=ALIAS, fit=state, run=str(run),
                attention='complete' if attention_complete(base/'attention_patterns') else 'pending',
                analysis='complete' if analysis.is_file() else 'pending',
                download=str(archive) if archive.is_file() else None)


def prepare_analysis(root):
    from opera.run.cutoff_recovery_results import rebound_artifacts, deduplicate_artifacts
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        return dict(status='not_prepared')
    base, job, _, _ = fit_details(receipt)
    if not completed(base, receipt['job'], job):
        return dict(status='waiting', models=[ALIAS])
    plan = read(root/'queue_plan.yaml')
    if sha(Path(plan['analyses'])) != plan['analyses_sha256']:
        raise ValueError('Registered analysis inventory changed')
    sources = read(plan['analyses'])
    wanted = {REFERENCE, 'J_EA', *CONTEXT}
    declarations = [d for source in sources for d in source['artifacts']
                    if d['artifact']['model'] in wanted and int(d['artifact'].get('seed', 42)) == 42
                    and d['artifact'].get('split') in SPLITS]
    artifacts, _, waiting, _ = rebound_artifacts(root, plan, declarations)
    if waiting:
        return dict(status='waiting', jobs=waiting)
    present = {a['model'] for a in artifacts}
    if not {REFERENCE, 'J_EA'} <= present:
        raise ValueError(f'Registered corrected R_EA/J_EA predictions missing: {sorted({REFERENCE, "J_EA"} - present)}')
    for split in SPLITS:
        templates = [a for a in artifacts if a['model'] == REFERENCE and a['split'] == split]
        if len(templates) != 1:
            raise ValueError(f'Need one corrected R_EA {split} prediction contract')
        declaration = copy.deepcopy(templates[0])
        declaration.update(model=ALIAS, format='direct_cif', cohort_from_metadata=True,
                           path=str(base/'predictions'/job['row']['run_directory']/split/'direct_cr_predictions.parquet'))
        declaration.pop('model_alias', None)
        if not Path(declaration['path']).is_file():
            raise FileNotFoundError(declaration['path'])
        artifacts.append(declaration)
    contrasts = dict(GATE_MINUS_R_EA=f'gain({ALIAS},{REFERENCE})',
                     GATE_MINUS_J_EA=f'gain({ALIAS},J_EA)',
                     ARCHITECTURE_ADAPTED=f'gain({REFERENCE},J_EA)')
    for baseline in CONTEXT:
        if baseline in present:
            contrasts[f'{ALIAS}_VS_{baseline}'] = f'gain({ALIAS},{baseline})'
            contrasts[f'{REFERENCE}_VS_{baseline}'] = f'gain({REFERENCE},{baseline})'
    output = base/'analysis'
    output.mkdir(parents=True, exist_ok=True)
    config = read(sources[0]['source'])
    manifest = read(config['contrast_manifest'])
    manifest['essential_contrasts'] = {'reading_gate_check': contrasts}
    immutable(output/'contrasts.yaml', manifest)
    config.update(artifacts=deduplicate_artifacts(artifacts), contrast_manifest=str(output/'contrasts.yaml'),
        extra_contrasts={}, opera_model=None, route_weights=None, design_search=False,
        strategy_candidates=[], clinical_threshold_artifacts=[], identity_date_sensitivity=False,
        stratified_reanalysis={}, patient_groups={}, operating_points={'rules': [], 'pairs': []},
        patient_gain_contrasts=[], contrast_touch_models=[ALIAS], coverage_roster=None, compute_inventory=None)
    immutable(output/'analysis.yaml', config)
    return dict(status='ready', analysis=str(output/'analysis.yaml'), scope=SCOPE, contrasts=contrasts)


def reading_parameters(checkpoint):
    """Aggregate reading parameters: tanh(gate), query norms, encoder final-LayerNorm scale."""
    import torch
    from bonsai.functional.checkpointing import clean_lightning_state_dict
    data = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = clean_lightning_state_dict(data['state_dict'])
    names = list(data.get('hyper_parameters', {}).get('outcome_names', []))
    gates = state['outcome_attention_readout.residual_gates'].float()
    queries = state['outcome_attention_readout.queries'].float()
    weight, bias = state.get('encoder.layernorm.weight'), state.get('encoder.layernorm.bias')
    result = dict(outcomes=names or None, tanh_gate=torch.tanh(gates).tolist(),
                  median_abs_tanh_gate=float(torch.tanh(gates).abs().median()),
                  query_norm=queries.norm(dim=1).tolist(), median_query_norm=float(queries.norm(dim=1).median()),
                  hidden_size=int(queries.shape[1]))
    if weight is not None:
        expected = weight.float().pow(2).sum() + (bias.float().pow(2).sum() if bias is not None else 0)
        result.update(final_layernorm_gain_rms=float(weight.float().pow(2).mean().sqrt()),
                      expected_token_norm_unit_variance=float(expected.sqrt()))
    del data
    return result


def package(root):
    from opera.run.cutoff_recovery_results import AGGREGATES
    from opera.evaluation.aggregate_export_files import aggregate_export_paths
    from opera.run.package_figure_review import PATIENT_COLUMNS
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        raise ValueError('Run prepare first')
    base = directory(root)
    results = base/'analysis/results'
    if not (results/'analysis_manifest.json').is_file():
        raise ValueError('Reading-gate analysis not complete; run results first')

    def safe(path):
        if path.suffix == '.csv':
            with path.open(newline='') as handle:
                columns = {c.lower().strip() for c in next(csv.reader(handle), [])}
            if columns & PATIENT_COLUMNS:
                raise ValueError(f'Patient column in aggregate export: {path}')
        return path

    # Reading parameters of the selected R_EA_GATE and R_EA checkpoints (aggregates only).
    plan = read(root/'queue_plan.yaml')
    gate_base, gate_job, _, _ = fit_details(receipt)
    reference = plan['jobs'][receipt['reference_job']]
    parameters = {}
    for label, run in ((ALIAS, gate_base/'neural_runs'/gate_job['row']['run_directory']),
                       (REFERENCE, root/'neural_runs'/reference['row']['run_directory'])):
        checkpoint, selection = selected_checkpoint(run)
        parameters[label] = dict(selection={k: v for k, v in selection.items() if not isinstance(v, (list, dict))},
                                 **reading_parameters(checkpoint))
    parameters['initialisation'] = {ALIAS: dict(tanh_gate=GATE_OPEN, query_init_std=QUERY_STD),
                                    REFERENCE: dict(tanh_gate=0.0, query_init_std=0.02)}
    parameter_path = base/'reading_parameters.json'
    parameter_path.write_text(json.dumps(parameters, indent=2))
    target = base/'download_reading_gate_check.zip'
    temporary = target.with_suffix('.writing')
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for path in aggregate_export_paths(results, AGGREGATES):
            archive.write(safe(path), f'analysis/{path.name}')
        for name in ('contrasts.yaml',):
            archive.write(base/'analysis'/name, f'analysis/{name}')
        attention_dir = base/'attention_patterns'
        if attention_complete(attention_dir):
            for path in sorted(attention_dir.glob('*.csv')) + [attention_dir/'manifest.json']:
                archive.write(safe(path), f'attention_{ALIAS}/{path.name}')
        registered = root/'exports/attention_patterns_v1'
        if attention_complete(registered):
            archive.write(safe(registered/'outcome_attention_summary.csv'),
                          f'attention_{REFERENCE}_registered/outcome_attention_summary.csv')
        archive.write(parameter_path, 'reading_parameters.json')
        archive.write(base/'manifest.yaml', 'manifest.yaml')
        archive.writestr('status.json', json.dumps(status(root), indent=2))
    temporary.replace(target)
    print('DOWNLOAD:', target, flush=True)
    return target


def main():
    from dotenv import load_dotenv
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['prepare', 'fit', 'attention', 'status', 'results', 'package'])
    p.add_argument('--root', type=Path, default=Path('data/cutoff_recovery_20261121'))
    p.add_argument('--wait-hours', type=float, default=24)
    a = p.parse_args()
    root = a.root.resolve()
    if a.stage == 'prepare':
        print(json.dumps(prepare(root), indent=2))
    elif a.stage == 'status':
        print(json.dumps(status(root), indent=2))
    elif a.stage == 'attention':
        print('Attention:', attention(root), flush=True)
    elif a.stage == 'fit':
        deadline = time.monotonic() + a.wait_hours*3600
        worker = f'{socket.gethostname()}-{os.getpid()}'
        while (state := fit(root, worker)) == 'claimed_elsewhere':
            if time.monotonic() > deadline:
                raise TimeoutError('Another worker still owns the reading-gate fit')
            print('Fit claimed by another worker; waiting', flush=True)
            time.sleep(60)
        print(f'{ALIAS} fit: {state}', flush=True)
        print('Attention:', attention(root), flush=True)
    elif a.stage == 'results':
        from opera.run.cutoff_recovery_results import run_analysis
        report = prepare_analysis(root)
        print(json.dumps(report, indent=2), flush=True)
        if report['status'] != 'ready':
            raise SystemExit(3)
        run_analysis(Path(report['analysis']).parent)
        package(root)
    else:
        package(root)


if __name__ == '__main__':
    main()
