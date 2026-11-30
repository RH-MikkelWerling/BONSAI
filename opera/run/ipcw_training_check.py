"""Exploratory IPCW-training sensitivity check (R_EA_IPCW, XP_IPCW); never changes registered fits.

Pre-specified in docs/IPCW_TRAINING_CHECK_20261129.md before any result. Two
refits that train with censoring weights in the horizon cross-entropy:

* ``R_EA_IPCW``: the corrected seed-42 adapted OPERA recipe (R_EA) with one
  setting changed, ``competing_risk.censoring_weights: ipcw``. Every known
  (patient, horizon) label gets weight 1/G(min(T, h)-), G the Kaplan-Meier
  survival of administrative censoring on training patients by fine disease
  and outcome; the loss takes the self-normalised weighted mean within each
  outcome and horizon. Encoder checkpoint, seed, data, optimizer, epochs,
  checkpoint selection (unweighted ``val/cr_horizon_bce_endpoint_group_macro``)
  and exports are cloned from the registered R_EA job and checked identical.
  The fit uses the normal claim/receipt path in its own queue root.
* ``XP_IPCW``: every registered pooled XGBoost (XP) outcome/horizon fit,
  rerun through ``opera.run.train_tabular_ipcw`` with the same command,
  features (hash-checked), known-status rows, tuning and test rows, with the
  same horizon-specific weights as ``sample_weight``.

Results pair both against the registered predictions in the corrected results
machinery (equal-cell pooled horizons, paired patient bootstrap, calibration).
"""
import argparse
import copy
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

from opera.run.cutoff_recovery_worker import read, completed, encoder_ready
from opera.run.finish_figure_inputs import immutable, sha
from opera.run.reading_gate_check import changed_keys

ALIAS = 'R_EA_IPCW'
REFERENCE = 'R_EA'
TABULAR_ALIAS = 'XP_IPCW'
TABULAR_REFERENCE = 'XP'
SCOPE = 'Exploratory IPCW-training sensitivity check; no primary alias changes'
DIRECTORY = 'ipcw_training_check'
CHANGES = {'censoring_weights': 'ipcw'}
SPLITS = ('held_out', 'tuning')
XP_CANDIDATES = ('data/paper_256_v3/tabular_runs', 'data/paper_256_v3_national_20261111/tabular_runs')
TABULAR_OUTPUTS = ('xgboost_predictions.csv', 'xgboost_tuning_predictions.csv', 'xgboost_metadata.json')
CONTRASTS = {
    'IPCW_MINUS_R_EA': f'gain({ALIAS},{REFERENCE})',
    'IPCW_MINUS_XP': f'gain({TABULAR_ALIAS},{TABULAR_REFERENCE})',
    'R_EA_VS_XP': f'gain({REFERENCE},{TABULAR_REFERENCE})',
    'R_EA_IPCW_VS_XP_IPCW': f'gain({ALIAS},{TABULAR_ALIAS})',
}


def directory(root):
    return Path(root)/DIRECTORY


# ── Neural recipe ─────────────────────────────────────────────────────────

def ipcw_recipe(source):
    """The registered R_EA config with only ``competing_risk.censoring_weights`` set to ipcw."""
    risk = source.get('competing_risk', {})
    if int(source.get('seed', -1)) != 42:
        raise ValueError('Expected the registered seed-42 R_EA recipe')
    if str(risk.get('objective', 'piecewise_exponential')).lower() != 'horizon_bce':
        raise ValueError('R_EA is expected to train with horizon_bce')
    if str(risk.get('censoring_weights', 'none')).lower() != 'none':
        raise ValueError('R_EA already sets censoring_weights; refusing to clone')
    candidate = copy.deepcopy(source)
    candidate['competing_risk'].update(CHANGES)
    return candidate


# ── Registered XP lineage ─────────────────────────────────────────────────

def xp_declarations(plan):
    """Registered seed-42 XP prediction declarations on tuning and held-out."""
    if not plan.get('analyses'):
        return []
    if sha(Path(plan['analyses'])) != plan['analyses_sha256']:
        raise ValueError('Registered analysis inventory changed')
    return [d['artifact'] for source in read(plan['analyses']) for d in source['artifacts']
            if d['artifact']['model'] == TABULAR_REFERENCE and int(d['artifact'].get('seed', 42)) == 42
            and d['artifact'].get('split') in SPLITS]


def _table(path):
    import pandas as pd
    frame = pd.read_parquet(path)
    frame['subject_id'] = frame.subject_id.astype(str)
    return frame


def _cell(frame):
    keys = ('cohort', 'outcome', 'horizon_days', 'split')
    values = {key: frame[key].unique().tolist() for key in keys}
    if any(len(v) != 1 for v in values.values()):
        raise ValueError(f'Registered XP table is not one cell: {values}')
    return {key: (int(v[0]) if key == 'horizon_days' else str(v[0])) for key, v in values.items()}


def _real(frame):
    if 'prediction_absent_zero_weight' in frame:
        return frame.loc[~frame.prediction_absent_zero_weight.astype(bool)]
    return frame


def _predictions(path):
    import pandas as pd
    frame = pd.read_csv(path, dtype={'subject_id': str})
    if frame.subject_id.duplicated().any():
        raise ValueError(f'Duplicate patients in {path}')
    return frame.set_index('subject_id').probability


def relative_dir(cell):
    return f'seed42/pooled/{cell["outcome"]}/{cell["horizon_days"]}d'


def prediction_file(split):
    return 'xgboost_tuning_predictions.csv' if split == 'tuning' else 'xgboost_predictions.csv'


def lineage_matches(tabular_dir, declarations, limit=3):
    """Do the first registered XP tables equal this tabular root's pooled predictions?"""
    import numpy as np
    checked = 0
    for declaration in declarations[:limit]:
        frame = _table(declaration['path'])
        cell = _cell(frame)
        path = Path(tabular_dir)/relative_dir(cell)/prediction_file(cell['split'])
        if not path.is_file():
            return False
        real = _real(frame)
        source = _predictions(path).reindex(real.subject_id)
        if source.isna().any() or not np.allclose(source.to_numpy(float), real.probability.to_numpy(float), rtol=0, atol=1e-12):
            return False
        checked += 1
    return checked > 0


def discover_xp_dir(root, explicit, declarations):
    if explicit:
        return Path(explicit).resolve()
    if os.environ.get('OPERA_IPCW_XP_TABULAR_DIR'):
        return Path(os.environ['OPERA_IPCW_XP_TABULAR_DIR']).resolve()
    candidates = [Path(c).resolve() for c in XP_CANDIDATES if (Path(c)/'seed42/pooled').is_dir()]
    matching = [c for c in candidates if declarations and lineage_matches(c, declarations)]
    if len(matching) != 1:
        raise ValueError(f'Cannot identify the registered XP tabular root among {[str(c) for c in candidates]} '
                         f'(matching registered XP predictions: {[str(c) for c in matching]}); '
                         'pass --xp-tabular-dir')
    return matching[0]


def xp_jobs(tabular_dir):
    """Completed registered pooled XGBoost fits (seed 42) and their exact inputs."""
    from opera.run.run_paper_queue import file_hash
    jobs, not_estimable, hashes = [], [], {}
    for marker in sorted(Path(tabular_dir).glob('seed42/pooled/*/*d/training_complete.json')):
        saved = json.loads(marker.read_text())
        job = saved['inputs']['job']
        if not job.get('pooled') or int(job['seed']) != 42 or marker.parent != Path(tabular_dir)/job['relative_dir']:
            raise ValueError(f'Unexpected registered pooled fit: {marker}')
        metadata = json.loads((marker.parent/'xgboost_metadata.json').read_text())
        features = str(Path(metadata['features']).resolve())
        if features not in hashes:
            hashes[features] = file_hash(features)
        if hashes[features] != saved['inputs']['feature_sha256']:
            raise ValueError(f'Registered XP feature matrix changed since the fit: {features}')
        jobs.append(dict(job=job, features=features, feature_sha256=hashes[features],
                         input_sha256=saved['inputs']['input_sha256'],
                         xp_directory=str(marker.parent),
                         xp_training_code_sha256=saved['inputs']['training_code_sha256']))
    for marker in sorted(Path(tabular_dir).glob('seed42/pooled/*/*d/not_estimable.json')):
        if not (marker.parent/'training_complete.json').is_file():
            not_estimable.append(str(marker.parent.relative_to(tabular_dir)))
    return jobs, not_estimable


# ── Prepare ───────────────────────────────────────────────────────────────

def prepare(root, xp_tabular_dir=None):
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
    candidate = ipcw_recipe(source)
    if changed_keys(source, candidate) != {('competing_risk', key) for key in CHANGES}:
        raise ValueError('R_EA_IPCW must differ from R_EA only in competing_risk.censoring_weights')
    splits = sorted(set(job['splits']) & set(SPLITS))
    if splits != sorted(SPLITS):
        raise ValueError(f'R_EA job does not evaluate both tuning and held_out: {job["splits"]}')
    base = directory(root)
    key = hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()
    entry = dict(name=f'seed42/{job["row"]["origin"]}/{ALIAS}', phase='supervision', origin=job['row']['origin'],
                 seed=42, condition={}, config=candidate, recovery_models=[ALIAS], source_id=key)
    bundle = base/'bundles/ipcw'
    if (bundle/'bundle.json').is_file():
        manifest = json.loads((bundle/'bundle.json').read_text())
        actual = {r['source_id']: read(bundle/r['config_path']) for r in manifest['runs']}
        if actual != {key: candidate}:
            raise ValueError('IPCW add-on changed; do not overwrite its fit')
    else:
        manifest = write_bundle([entry], bundle, provenance=dict(scope=SCOPE))
    row, = manifest['runs']
    if sha(bundle/row['config_path']) != row['config_sha256']:
        raise ValueError('IPCW config changed')
    spec = dict(row=row, family=job['family'], models=[ALIAS], splits=splits, removal_splits=[],
                pretraining_epochs=job.get('pretraining_epochs'), priority=-1,
                dependencies=list(job.get('dependencies', [])), source_config=str(path),
                source_config_sha256=sha(path), reference_job=reference_digest)
    immutable(base/'jobs'/f'{key}.yaml', spec)
    immutable(base/'queue_plan.yaml', dict(bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'),
        jobs={key: spec}, settings='Registered corrected R_EA recipe; competing_risk.censoring_weights=ipcw only'))

    # Tabular: clone every registered pooled XGBoost fit.
    declarations = xp_declarations(plan)
    tabular_dir = discover_xp_dir(root, xp_tabular_dir, declarations)
    tabular, not_estimable = xp_jobs(tabular_dir)
    if not tabular:
        raise ValueError(f'No completed registered pooled XGBoost fits under {tabular_dir}')
    immutable(base/'tabular_plan.yaml', dict(xp_tabular_dir=str(tabular_dir), jobs=tabular,
                                             xp_not_estimable=not_estimable, censoring_group_col='cohort_fine'))
    receipt = dict(scope=SCOPE, recovery_plan_sha256=sha(root/'queue_plan.yaml'), model=ALIAS,
                   reference_model=REFERENCE, reference_job=reference_digest,
                   reference_config_sha256=job['row']['config_sha256'], queue_root=str(base), job=key,
                   changes=dict(CHANGES), tabular_model=TABULAR_ALIAS, tabular_reference=TABULAR_REFERENCE,
                   xp_tabular_dir=str(tabular_dir), tabular_fits=len(tabular),
                   tabular_plan_sha256=sha(base/'tabular_plan.yaml'),
                   prespecification='docs/IPCW_TRAINING_CHECK_20261129.md',
                   lock='Cannot replace R_EA as OPERA or XP as the pooled baseline; exploratory and post-test')
    immutable(base/'manifest.yaml', receipt)
    return receipt


def registry(root):
    path = directory(root)/'manifest.yaml'
    if not path.is_file():
        return None
    receipt = read(path)
    if receipt['recovery_plan_sha256'] != sha(Path(root)/'queue_plan.yaml'):
        raise ValueError('IPCW registry belongs to another recovery queue')
    return receipt


def fit_details(receipt):
    base = Path(receipt['queue_root'])
    plan = read(base/'queue_plan.yaml')
    job = plan['jobs'][receipt['job']]
    if sha(Path(plan['bundle'])/'bundle.json') != plan['bundle_sha256']:
        raise ValueError('IPCW bundle changed')
    path = Path(plan['bundle'])/job['row']['config_path']
    if sha(path) != job['row']['config_sha256']:
        raise ValueError('IPCW config changed')
    return base, job, path, read(path)


def tabular_plan(receipt):
    path = Path(receipt['queue_root'])/'tabular_plan.yaml'
    if sha(path) != receipt['tabular_plan_sha256']:
        raise ValueError('IPCW tabular plan changed')
    return read(path)


# ── Fits ──────────────────────────────────────────────────────────────────

def fit(root, worker):
    """R_EA_IPCW: train and evaluate through the normal claim/receipt path; one worker only."""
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
        raise RuntimeError(f'IPCW fit needs inspection: {run/"recovery_job.log"}')
    claim = Claim(run, worker, 60)
    if not claim.acquire():
        return 'claimed_elsewhere'
    started, status = now(), 'failed'
    try:
        if not completed(base, digest, job):
            print(f'IPCW FIT {ALIAS}: {run}', flush=True)
            with (run/'recovery_job.log').open('a') as log:
                subprocess.run([sys.executable, '-u', '-m', 'opera.run.cutoff_recovery_worker', 'one-job',
                                '--root', str(base), '--job', digest], check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        if not completed(base, digest, job):
            raise RuntimeError('IPCW fit exited without verified evaluations')
        status = 'evaluated'
        failed.unlink(missing_ok=True)
    except Exception as error:
        record_failure(run, worker, error)
        raise
    finally:
        record_attempt(run, worker, started, status)
        claim.release()
    return 'evaluated'


def tabular_command(spec, output, group_column='cohort_fine'):
    """The registered XP command, run through the IPCW wrapper, into ``output``."""
    from types import SimpleNamespace
    from opera.run.paper_tabular_queue import feature_matrix, training_command
    features = Path(spec['features'])
    profile = features.stem.removeprefix('all__')
    args = SimpleNamespace(features_dir=features.parent, feature_profile=profile, output_dir=Path(output))
    job = spec['job']
    if feature_matrix(job, args).resolve() != features.resolve():
        raise ValueError(f'Cannot reproduce the registered XP feature path: {features}')
    command = training_command(job, args)
    command[command.index('opera.run.train_tabular_baselines')] = 'opera.run.train_tabular_ipcw'
    command[command.index('--output_dir') + 1] = str(output)
    return command + ['--censoring_group_col', group_column]


def tabular_signature(spec):
    from opera.run.run_paper_queue import file_hash
    here = Path(__file__).resolve().parent
    return dict(spec=spec, code_sha256={name: file_hash(path) for name, path in (
        ('train_tabular_baselines', here/'train_tabular_baselines.py'),
        ('train_tabular_ipcw', here/'train_tabular_ipcw.py'),
        ('ipcw', here.parent/'functional/ipcw.py'))})


def tabular_directory(base, spec):
    return base/'tabular_runs'/spec['job']['relative_dir']


def tabular_state(base, spec):
    output = tabular_directory(base, spec)
    if (output/'training_complete.json').is_file():
        return 'fitted'
    if (output/'not_estimable.json').is_file():
        return 'not_estimable'
    return 'pending'


def fit_tabular_one(base, spec, group_column):
    from opera.run.paper_tabular_queue import NOT_ESTIMABLE_REASONS
    from opera.run.run_paper_queue import file_hash
    output = tabular_directory(base, spec)
    output.mkdir(parents=True, exist_ok=True)
    signature = tabular_signature(spec)
    with (output/'.tabular.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 'running_elsewhere'
        marker, not_estimable = output/'training_complete.json', output/'not_estimable.json'
        for path in (marker, not_estimable):
            if path.is_file():
                if json.loads(path.read_text())['inputs'] != signature:
                    raise ValueError(f'IPCW tabular inputs changed; use a fresh workspace: {output}')
                return 'fitted' if path == marker else 'not_estimable'
        command = tabular_command(spec, output, group_column)
        log_path = output/'training.log'
        start = log_path.stat().st_size if log_path.exists() else 0
        with log_path.open('a') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            with log_path.open('rb') as handle:
                handle.seek(start)
                tail = handle.read().decode(errors='replace')
            reason = next((r for r in NOT_ESTIMABLE_REASONS if r in tail), None)
            if reason:
                not_estimable.write_text(json.dumps(dict(reason=reason, inputs=signature), indent=2, default=str))
                return 'not_estimable'
            raise subprocess.CalledProcessError(result.returncode, command)
        if not all((output/name).is_file() for name in TABULAR_OUTPUTS):
            raise RuntimeError(f'IPCW tabular fit did not produce both splits: {output}')
        marker.write_text(json.dumps(dict(inputs=signature, command=command,
            outputs={name: file_hash(output/name) for name in TABULAR_OUTPUTS}), indent=2, default=str))
    return 'fitted'


def fit_tabular(root):
    """XP_IPCW: every registered pooled XGBoost fit, IPCW-weighted. Safe to run in parallel shells."""
    receipt = registry(root)
    if receipt is None:
        raise ValueError('Run prepare first')
    base, plan = Path(receipt['queue_root']), tabular_plan(receipt)
    states, failures = {}, []
    for spec in plan['jobs']:
        name = spec['job']['relative_dir']
        try:
            states[name] = fit_tabular_one(base, spec, plan.get('censoring_group_col', 'cohort_fine'))
        except subprocess.CalledProcessError:
            states[name] = 'failed_fit'
            failures.append(name)
        print(f'{TABULAR_ALIAS} {name}: {states[name]}', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} IPCW tabular fits failed; see training.log in {failures[:3]}')
    return states


# ── Status ────────────────────────────────────────────────────────────────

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
    states = {}
    for spec in tabular_plan(receipt)['jobs']:
        value = tabular_state(base, spec)
        states[value] = states.get(value, 0) + 1
    archive = base/'download_ipcw_training_check.zip'
    return dict(scope=SCOPE, model=ALIAS, fit=state, run=str(run), tabular_model=TABULAR_ALIAS,
                tabular=states, tabular_total=sum(states.values()),
                analysis='complete' if (base/'analysis/results/analysis_manifest.json').is_file() else 'pending',
                download=str(archive) if archive.is_file() else None,
                analysis_neural='complete' if (base/'analysis_neural/results/analysis_manifest.json').is_file()
                else 'pending')


# ── Results ───────────────────────────────────────────────────────────────

def swap_probabilities(registered, predictions):
    """XP_IPCW table for one cell: the registered XP table with XP_IPCW probabilities.

    Labels, follow-up, weights' inputs and patients stay exactly those of the
    registered XP cell (so the comparison is paired); the patients with a real
    XP prediction must be exactly the patients XP_IPCW predicted in this cell.
    """
    table = registered.copy()
    real = _real(table)
    present = predictions.reindex(table.subject_id)
    if set(predictions.index[predictions.index.isin(set(table.subject_id))]) != set(real.subject_id):
        raise ValueError('XP_IPCW and XP predicted different patients in a cell')
    table['probability'] = present.to_numpy(float)
    if 'prediction_absent_zero_weight' in table:
        absent = table.prediction_absent_zero_weight.astype(bool).to_numpy()
        table.loc[absent, 'probability'] = 0.0
    if table.probability.isna().any():
        raise ValueError('Missing XP_IPCW prediction for a status-known patient')
    return table


def tabular_artifacts(base, receipt, declarations):
    """XP_IPCW declarations, cell by cell, from the registered XP declarations."""
    import numpy as np
    plan = tabular_plan(receipt)
    specs = {spec['job']['relative_dir']: spec for spec in plan['jobs']}
    output = base/'analysis_tables'
    output.mkdir(parents=True, exist_ok=True)
    artifacts, cache, waiting = [], {}, []
    for declaration in declarations:
        registered = _table(declaration['path'])
        if registered.empty:
            continue
        cell = _cell(registered)
        relative = relative_dir(cell)
        if relative not in specs:
            raise ValueError(f'Registered XP cell has no registered pooled fit in the plan: {relative}')
        state = tabular_state(base, specs[relative])
        if state != 'fitted':
            waiting.append(f'{relative}:{state}')
            continue
        for label, directory_ in (('xp', Path(specs[relative]['xp_directory'])),
                                  ('ipcw', tabular_directory(base, specs[relative]))):
            key = (label, relative, cell['split'])
            if key not in cache:
                cache[key] = _predictions(directory_/prediction_file(cell['split']))
        # Lineage: the registered table must hold the source XP fit's probabilities.
        real = _real(registered)
        source = cache[('xp', relative, cell['split'])].reindex(real.subject_id)
        if source.isna().any() or not np.allclose(source.to_numpy(float), real.probability.to_numpy(float), rtol=0, atol=1e-12):
            raise ValueError(f'Registered XP table does not match its source fit: {declaration["path"]}')
        table = swap_probabilities(registered, cache[('ipcw', relative, cell['split'])])
        target = output/f'{relative.replace("/", "__")}__{cell["cohort"]}__{cell["split"]}.parquet'
        table.to_parquet(target, index=False)
        item = copy.deepcopy(declaration)
        item.update(model=TABULAR_ALIAS, path=str(target))
        item.pop('model_alias', None)
        artifacts.append(item)
    return artifacts, waiting


def prepare_analysis(root, neural_only=False):
    """neural_only: R_EA_IPCW vs R_EA alone (no XP_IPCW fits needed), in analysis_neural/."""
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
    wanted = {REFERENCE} if neural_only else {REFERENCE, TABULAR_REFERENCE}
    declarations = [d for source in sources for d in source['artifacts']
                    if d['artifact']['model'] in wanted and int(d['artifact'].get('seed', 42)) == 42
                    and d['artifact'].get('split') in SPLITS]
    artifacts, _, waiting, _ = rebound_artifacts(root, plan, declarations)
    if waiting:
        return dict(status='waiting', jobs=waiting)
    present = {a['model'] for a in artifacts}
    if not wanted <= present:
        raise ValueError(f'Registered corrected predictions missing: {sorted(wanted - present)}')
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
    tabular = []
    if not neural_only:
        xp = [a for a in artifacts if a['model'] == TABULAR_REFERENCE]
        tabular, pending = tabular_artifacts(base, receipt, xp)
        if pending:
            return dict(status='waiting', tabular=pending[:20], n_tabular_waiting=len(pending))
        artifacts.extend(tabular)
    contrasts = {'IPCW_MINUS_R_EA': CONTRASTS['IPCW_MINUS_R_EA']} if neural_only else dict(CONTRASTS)
    output = base/analysis_name(neural_only)
    output.mkdir(parents=True, exist_ok=True)
    config = read(sources[0]['source'])
    manifest = read(config['contrast_manifest'])
    manifest['essential_contrasts'] = {'ipcw_training_check': contrasts}
    immutable(output/'contrasts.yaml', manifest)
    config.update(artifacts=deduplicate_artifacts(artifacts), contrast_manifest=str(output/'contrasts.yaml'),
        extra_contrasts={}, opera_model=None, route_weights=None, design_search=False,
        strategy_candidates=[], clinical_threshold_artifacts=[], identity_date_sensitivity=False,
        stratified_reanalysis={}, patient_groups={}, operating_points={'rules': [], 'pairs': []},
        patient_gain_contrasts=[], contrast_touch_models=[ALIAS] if neural_only else [ALIAS, TABULAR_ALIAS], coverage_roster=None,
        compute_inventory=None)
    immutable(output/'analysis.yaml', config)
    return dict(status='ready', analysis=str(output/'analysis.yaml'), scope=SCOPE, contrasts=contrasts,
                n_tabular_cells=len(tabular))


def analysis_name(neural_only):
    return 'analysis_neural' if neural_only else 'analysis'


def calibration_by_horizon(results):
    """Calibration slope and O/E per model, split and horizon over the cells both models estimate.

    Medians over cells of the cell-level IPCW-weighted calibration
    (``calibration_summary.csv``), and the median paired difference
    (IPCW fit minus registered fit) over cells estimated for both.
    """
    import pandas as pd
    frame = pd.read_csv(results/'calibration_summary.csv')
    frame = frame[frame.status.eq('estimated')]
    keys = ['split', 'seed', 'cohort', 'outcome', 'horizon_days']
    rows = []
    for candidate, reference in ((ALIAS, REFERENCE), (TABULAR_ALIAS, TABULAR_REFERENCE)):
        a = frame[frame.model.eq(candidate)].set_index(keys)
        b = frame[frame.model.eq(reference)].set_index(keys)
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        a, b = a.loc[common], b.loc[common]
        for (split, horizon), index in pd.Series(range(len(common)), index=common).groupby(
                level=['split', 'horizon_days']):
            cells = index.index
            row = dict(comparison=f'{candidate}_vs_{reference}', split=split, horizon_days=int(horizon),
                       n_cells=len(cells))
            for metric in ('calibration_slope', 'observed_expected_ratio', 'calibration_in_the_large'):
                row[f'{candidate}_median_{metric}'] = float(a.loc[cells, metric].median())
                row[f'{reference}_median_{metric}'] = float(b.loc[cells, metric].median())
                row[f'median_paired_difference_{metric}'] = float((a.loc[cells, metric] - b.loc[cells, metric]).median())
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(results/'ipcw_calibration_by_horizon.csv', index=False)
    return table


# ── Package ───────────────────────────────────────────────────────────────

def weight_summaries(base, receipt):
    """Aggregate censoring-weight diagnostics of both fits (no patient rows, no counts)."""
    import pandas as pd
    _, job, _, _ = fit_details(receipt)
    neural = sorted((base/'neural_runs'/job['row']['run_directory']).rglob('censoring_weight_summary.csv'))
    rows = []
    for spec in tabular_plan(receipt)['jobs']:
        path = tabular_directory(base, spec)/'censoring_weight_summary.json'
        if path.is_file():
            rows.append(dict(outcome=spec['job']['outcome'], horizon_days=spec['job']['horizon_days'],
                             **json.loads(path.read_text())))
    tabular = base/'tabular_censoring_weight_summary.csv'
    pd.DataFrame(rows).to_csv(tabular, index=False)
    return ([neural[-1]] if neural else []) + [tabular]


def package(root, neural_only=False):
    from opera.run.cutoff_recovery_results import AGGREGATES
    from opera.evaluation.aggregate_export_files import aggregate_export_paths
    from opera.run.package_figure_review import PATIENT_COLUMNS
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        raise ValueError('Run prepare first')
    base = directory(root)
    analysis = base/analysis_name(neural_only)
    results = analysis/'results'
    if not (results/'analysis_manifest.json').is_file():
        raise ValueError('IPCW analysis not complete; run results first')
    calibration_by_horizon(results)

    def safe(path):
        if path.suffix == '.csv':
            with path.open(newline='') as handle:
                columns = {c.lower().strip() for c in next(csv.reader(handle), [])}
            if columns & PATIENT_COLUMNS:
                raise ValueError(f'Patient column in aggregate export: {path}')
        return path

    target = base/('download_ipcw_training_check_neural.zip' if neural_only
                   else 'download_ipcw_training_check.zip')
    temporary = target.with_suffix('.writing')
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for path in aggregate_export_paths(results, AGGREGATES | {'ipcw_calibration_by_horizon.csv'}):
            archive.write(safe(path), f'analysis/{path.name}')
        archive.write(analysis/'contrasts.yaml', 'analysis/contrasts.yaml')
        for path in weight_summaries(base, receipt):
            archive.write(safe(path), f'weights/{path.name}')
        archive.write(base/'manifest.yaml', 'manifest.yaml')
        archive.writestr('status.json', json.dumps(status(root), indent=2))
    temporary.replace(target)
    print('DOWNLOAD:', target, flush=True)
    return target


def main():
    from dotenv import load_dotenv
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['prepare', 'fit', 'fit-neural', 'fit-tabular', 'status', 'results', 'package'])
    p.add_argument('--root', type=Path, default=Path('data/cutoff_recovery_20261121'))
    p.add_argument('--xp-tabular-dir', type=Path, default=None,
                   help='Registered pooled XGBoost root (default: auto-detected by matching registered XP predictions)')
    p.add_argument('--wait-hours', type=float, default=24)
    p.add_argument('--neural-only', action='store_true',
                   help='results/package: R_EA_IPCW vs R_EA only, without the XP_IPCW fits')
    a = p.parse_args()
    root = a.root.resolve()
    if a.stage == 'prepare':
        print(json.dumps(prepare(root, a.xp_tabular_dir), indent=2))
    elif a.stage == 'status':
        print(json.dumps(status(root), indent=2))
    elif a.stage in {'fit', 'fit-neural'}:
        deadline = time.monotonic() + a.wait_hours*3600
        worker = f'{socket.gethostname()}-{os.getpid()}'
        while (state := fit(root, worker)) == 'claimed_elsewhere':
            if time.monotonic() > deadline:
                raise TimeoutError('Another worker still owns the IPCW fit')
            print('Fit claimed by another worker; waiting', flush=True)
            time.sleep(60)
        print(f'{ALIAS} fit: {state}', flush=True)
    if a.stage in {'fit', 'fit-tabular'}:
        states = fit_tabular(root)
        print(json.dumps({s: list(states.values()).count(s) for s in set(states.values())}), flush=True)
    elif a.stage == 'results':
        from opera.run.cutoff_recovery_results import run_analysis
        report = prepare_analysis(root, a.neural_only)
        print(json.dumps(report, indent=2), flush=True)
        if report['status'] != 'ready':
            raise SystemExit(3)
        run_analysis(Path(report['analysis']).parent)
        package(root, a.neural_only)
    elif a.stage == 'package':
        package(root, a.neural_only)


if __name__ == '__main__':
    main()
