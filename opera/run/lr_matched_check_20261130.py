"""Matched encoder learning-rate refit (30 Nov 2026); never changes registered fits.

Pre-specified in docs/LR_MATCHED_CHECK_20261130.md before any result. The
cohort-encoder fits fine-tuned the encoder at 0.05 x the head's learning rate,
the national and adapted fits at 0.1 x, so every comparison across encoder
families also changes the encoder's fine-tuning rate. This add-on refits the
two cohort models the paper compares across families at exactly 0.1 x:

* ``J_L_LR01``        the corrected seed-42 cohort joint model (J_L)
* ``J_OA_OWN_L_LR01`` the corrected seed-42 cohort OPERA (J_OA_OWN_L)

Each clone changes ONLY ``training.encoder_lr_multiplier`` (0.05 -> 0.1),
checked key by key; encoder checkpoint, seed, data, optimizer, epochs,
checkpoint selection, splits and exports are the registered recovery job's.
Fits run through the normal claim/receipt path (``cutoff_recovery_worker
one-job``) in their own queue root. Results pair them with the registered
forecasts (rebound through the recovery inventory, as national20_check does)
in the corrected results machinery with the paper_registered_01 settings.

    python -m opera.run.lr_matched_check_20261130 prepare
    python -m opera.run.lr_matched_check_20261130 fit [--model J_L_LR01|J_OA_OWN_L_LR01]   (GPU)
    python -m opera.run.lr_matched_check_20261130 status|results|package
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

from opera.run.cutoff_recovery_worker import completed, encoder_ready, read
from opera.run.finish_figure_inputs import immutable, sha

NAME = 'lr_matched_check_20261130'
DIRECTORY = NAME
SCOPE = ('Exploratory matched encoder learning-rate refit (cohort encoder at 0.1 x, as the '
         'national/adapted fits); no primary alias changes')
SPLITS = ('held_out', 'tuning')
FITS = {'J_L_LR01': 'J_L', 'J_OA_OWN_L_LR01': 'J_OA_OWN_L'}
CHANGE = ('training', 'encoder_lr_multiplier')
REGISTERED_RATE = 0.05
MATCHED_RATE = 0.1
REQUIRED = ('J_L', 'J_OA_OWN_L', 'J_E', 'R_E', 'J_EA', 'R_EA')
FRACTIONS = ('J_EA_F10', 'J_EA_F25', 'J_EA_F50')
# Second-seed refits of the registered cohort fits (any seed label): the seed-noise reference
# against which the encoder-rate sensitivity is read. Optional: used only if declared.
SEED_TWINS = {'J_s43_L': ('J_L', 'SEED_J'), 'J_OA_OWN_s43_L': ('J_OA_OWN_L', 'SEED_OAOWN')}


def contrast_family(fractions=(), seed_twins=()):
    """Pre-specified contrasts (docs/LR_MATCHED_CHECK_20261130.md)."""
    contrasts = {
        # Sensitivity of the cohort models to the encoder rate.
        'LRM_J': 'gain(J_L_LR01,J_L)',
        'LRM_OAOWN': 'gain(J_OA_OWN_L_LR01,J_OA_OWN_L)',
        # National-pretraining and cross-family contrasts with matched cohort fits ...
        'E1_MATCHED': 'gain(J_E,J_L_LR01)',
        'E2_MATCHED': 'gain(R_E,J_OA_OWN_L_LR01)',
        'E3_MATCHED': 'gain(J_EA,J_L_LR01)',
        'E4_MATCHED': 'gain(R_EA,J_OA_OWN_L_LR01)',
        'R_EA_VS_J_L_MATCHED': 'gain(R_EA,J_L_LR01)',
        'ARCH_COHORT_MATCHED': 'gain(J_OA_OWN_L_LR01,J_L_LR01)',
        # ... and their registered counterparts, recomputed in the same bootstrap.
        'E1': 'gain(J_E,J_L)',
        'E2': 'gain(R_E,J_OA_OWN_L)',
        'E3': 'gain(J_EA,J_L)',
        'E4': 'gain(R_EA,J_OA_OWN_L)',
        'R_EA_VS_J_L': 'gain(R_EA,J_L)',
        'ARCH_COHORT': 'gain(J_OA_OWN_L,J_L)',
    }
    for model in fractions:
        share = model.rsplit('_F', 1)[1]
        contrasts[f'FD{share}_MATCHED'] = f'gain({model},J_L_LR01)'
        contrasts[f'FD{share}'] = f'gain({model},J_L)'
    for model in seed_twins:
        reference, name = SEED_TWINS[model]
        contrasts[name] = f'gain({model},{reference})'
    return contrasts


def directory(root):
    return Path(root)/DIRECTORY


# ── Recipe ────────────────────────────────────────────────────────────────

def flatten(value, prefix=()):
    if isinstance(value, dict) and value:
        result = {}
        for key, child in value.items():
            result.update(flatten(child, prefix + (key,)))
        return result
    return {prefix: value}


def changed_paths(source, candidate):
    missing = object()
    a, b = flatten(source), flatten(candidate)
    return {key for key in set(a) | set(b) if a.get(key, missing) != b.get(key, missing)}


def matched_recipe(source, label):
    """The registered cohort config with only the encoder rate set to 0.1 x."""
    if int(source.get('seed', -1)) != 42:
        raise ValueError(f'{label}: expected the registered seed-42 recipe')
    training = source.get('training', {})
    rate = training.get('encoder_lr_multiplier')
    if rate is None or abs(float(rate) - REGISTERED_RATE) > 1e-12:
        raise ValueError(f'{label}: expected encoder_lr_multiplier {REGISTERED_RATE}, found {rate}')
    if source.get('model', {}).get('freeze_encoder', False):
        raise ValueError(f'{label}: expected a fine-tuned encoder')
    if training.get('train_patient_fraction') not in (None, 1, 1.):
        raise ValueError(f'{label}: expected the full-training-data recipe')
    candidate = copy.deepcopy(source)
    candidate['training']['encoder_lr_multiplier'] = MATCHED_RATE
    differences = changed_paths(source, candidate)
    if differences != {CHANGE}:
        raise ValueError(f'{label}: clone differs beyond {CHANGE}: {sorted(differences)}')
    return candidate


# ── Prepare ───────────────────────────────────────────────────────────────

def verified_plan(root):
    plan = read(Path(root)/'queue_plan.yaml')
    if sha(Path(plan['bundle'])/'bundle.json') != plan['bundle_sha256']:
        raise ValueError('Frozen recovery bundle changed')
    return plan


def prepare(root):
    from opera.run.cutoff_recovery_epoch20 import reference_job
    from opera.run.prepare_paper_run_bundle import write_bundle
    root = Path(root).resolve()
    plan = verified_plan(root)
    base = directory(root)
    entries, specs, fits = [], {}, []
    for alias, reference in FITS.items():
        reference_digest, job = reference_job(plan, reference)
        path = Path(plan['bundle'])/job['row']['config_path']
        if sha(path) != job['row']['config_sha256']:
            raise ValueError(f'Corrected {reference} config changed')
        if sorted(set(job['splits']) & set(SPLITS)) != sorted(SPLITS):
            raise ValueError(f'{reference} job does not evaluate both tuning and held_out: {job["splits"]}')
        source = read(path)
        candidate = matched_recipe(source, reference)
        key = hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()
        entries.append(dict(name=f'seed42/{job["row"]["origin"]}/{alias}', phase='supervision',
                            origin=job['row']['origin'], seed=42, condition={}, config=candidate,
                            recovery_models=[alias], source_id=key))
        specs[key] = dict(family=job['family'], models=[alias], splits=list(SPLITS), removal_splits=[],
                          pretraining_epochs=job.get('pretraining_epochs'), priority=-1,
                          dependencies=list(job.get('dependencies', [])), source_config=str(path),
                          source_config_sha256=sha(path), reference_job=reference_digest,
                          reference_model=reference)
        fits.append(dict(model=alias, reference_model=reference, job=key, reference_job=reference_digest,
                         reference_config_sha256=job['row']['config_sha256'],
                         reference_run=str(root/'neural_runs'/job['row']['run_directory']),
                         change=dict(key='.'.join(CHANGE), registered=REGISTERED_RATE, matched=MATCHED_RATE)))
    bundle = base/'bundle'
    expected = {e['source_id']: e['config'] for e in entries}
    if (bundle/'bundle.json').is_file():
        manifest = json.loads((bundle/'bundle.json').read_text())
        actual = {r['source_id']: read(bundle/r['config_path']) for r in manifest['runs']}
        if actual != expected:
            raise ValueError(f'Matched-rate add-on changed; do not overwrite its fits: {bundle}')
    else:
        manifest = write_bundle(entries, bundle, provenance=dict(scope=SCOPE))
    for row in manifest['runs']:
        if sha(bundle/row['config_path']) != row['config_sha256']:
            raise ValueError('Matched-rate config changed')
        specs[row['source_id']]['row'] = row
    for key, spec in specs.items():
        immutable(base/'jobs'/f'{key}.yaml', spec)
    immutable(base/'queue_plan.yaml', dict(
        bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'), jobs=specs,
        settings='Registered corrected cohort J_L and J_OA_OWN_L recipes; training.encoder_lr_multiplier=0.1 only'))
    receipt = dict(scope=SCOPE, recovery_plan_sha256=sha(root/'queue_plan.yaml'), queue_root=str(base),
                   fits=fits, prespecification='docs/LR_MATCHED_CHECK_20261130.md',
                   lock='Cannot replace J_L or J_OA_OWN_L; exploratory, post-test and single seed')
    immutable(base/'manifest.yaml', receipt)
    return receipt


def registry(root):
    path = directory(root)/'manifest.yaml'
    if not path.is_file():
        return None
    receipt = read(path)
    if receipt['recovery_plan_sha256'] != sha(Path(root)/'queue_plan.yaml'):
        raise ValueError('Matched-rate registry belongs to another recovery queue')
    return receipt


def fit_details(receipt, fit_):
    base = Path(receipt['queue_root'])
    plan = read(base/'queue_plan.yaml')
    if sha(Path(plan['bundle'])/'bundle.json') != plan['bundle_sha256']:
        raise ValueError('Matched-rate bundle changed')
    job = plan['jobs'][fit_['job']]
    path = Path(plan['bundle'])/job['row']['config_path']
    if sha(path) != job['row']['config_sha256']:
        raise ValueError('Matched-rate config changed')
    return base, job, read(path)


# ── Fits ──────────────────────────────────────────────────────────────────

def fit(root, models=None):
    """Train and evaluate the matched fits through the claim/receipt path (one GPU per fit).

    Without ``--model`` a worker takes each fit not claimed elsewhere, in turn, so two
    allocations running ``fit`` split the work.
    """
    from opera.run.paper_worker import Claim, now, record_attempt, record_failure
    receipt = registry(Path(root).resolve())
    if receipt is None:
        raise ValueError('Run prepare first')
    worker = f'{socket.gethostname()}-{os.getpid()}'
    report = {}
    for fit_ in receipt['fits']:
        if models and fit_['model'] not in models:
            continue
        base, job, config = fit_details(receipt, fit_)
        digest = fit_['job']
        if completed(base, digest, job):
            report[fit_['model']] = 'evaluated'
            continue
        if not encoder_ready(config):
            raise RuntimeError(f'Corrected cohort encoder not ready: {config["dapt_ckpt"]}')
        run = base/'neural_runs'/job['row']['run_directory']
        run.mkdir(parents=True, exist_ok=True)
        failed = run/'worker_failed.json'
        if failed.is_file() and read(failed).get('attempts', 0) >= 2:
            raise RuntimeError(f'{fit_["model"]} needs inspection: {run/"recovery_job.log"}')
        claim = Claim(run, worker, 60)
        if not claim.acquire():
            report[fit_['model']] = 'claimed_elsewhere'
            continue
        started, status_ = now(), 'failed'
        try:
            print(f'MATCHED-RATE FIT {fit_["model"]}: {run}', flush=True)
            with (run/'recovery_job.log').open('a') as log:
                subprocess.run([sys.executable, '-u', '-m', 'opera.run.cutoff_recovery_worker', 'one-job',
                                '--root', str(base), '--job', digest], check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            if not completed(base, digest, job):
                raise RuntimeError(f'{fit_["model"]} exited without verified evaluations')
            status_ = 'evaluated'
            failed.unlink(missing_ok=True)
        except Exception as error:
            record_failure(run, worker, error)
            raise
        finally:
            record_attempt(run, worker, started, status_)
            claim.release()
        report[fit_['model']] = status_
    return report


def status(root):
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        return dict(status='not_prepared')
    fits = {}
    for fit_ in receipt['fits']:
        base, job, config = fit_details(receipt, fit_)
        run = base/'neural_runs'/job['row']['run_directory']
        fits[fit_['model']] = ('evaluated' if completed(base, fit_['job'], job) else
                               'claimed_check_heartbeat' if (run/'.worker_claim.json').exists() else
                               'failed_or_retryable' if (run/'worker_failed.json').exists() else
                               'ready' if encoder_ready(config) else 'waiting_for_encoder')
    archive = directory(root)/f'download_{NAME}.zip'
    return dict(scope=SCOPE, fits=fits,
                analysis='complete' if (directory(root)/'analysis/results/analysis_manifest.json').is_file()
                else 'pending',
                download=str(archive) if archive.is_file() else None)


# ── Results ───────────────────────────────────────────────────────────────

def prepare_analysis(root):
    from opera.run.cutoff_recovery_results import deduplicate_artifacts, rebound_artifacts
    from opera.run.national20_check import BASE_RECIPE, base_recipe, effective_strata
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        return dict(status='not_prepared')
    pending = [f['model'] for f in receipt['fits']
               if not completed(Path(receipt['queue_root']), f['job'], fit_details(receipt, f)[1])]
    if pending:
        return dict(status='waiting', models=pending)
    plan = verified_plan(root)
    if sha(Path(plan['analyses'])) != plan['analyses_sha256']:
        raise ValueError('Registered analysis inventory changed')
    wanted = set(REQUIRED) | set(FRACTIONS)
    declarations = [d for source in read(plan['analyses']) for d in source['artifacts']
                    if d['artifact'].get('split') in SPLITS and (
                        (d['artifact']['model'] in wanted and int(d['artifact'].get('seed', 42)) == 42)
                        or d['artifact']['model'] in SEED_TWINS)]
    artifacts, _, waiting, _ = rebound_artifacts(root, plan, declarations)
    if waiting:
        return dict(status='waiting', jobs=waiting)
    present = {a['model'] for a in artifacts}
    if not set(REQUIRED) <= present:
        raise ValueError(f'Registered seed-42 predictions missing: {sorted(set(REQUIRED) - present)}')
    fractions = tuple(m for m in FRACTIONS
                      if {a['split'] for a in artifacts if a['model'] == m} >= {'held_out'})
    seed_twins = tuple(m for m in SEED_TWINS
                       if {a['split'] for a in artifacts if a['model'] == m} >= {'held_out'})
    artifacts = [a for a in artifacts if a['model'] in set(REQUIRED) | set(fractions) | set(seed_twins)]
    config = base_recipe(root)
    # The registered held-out recipe must bind the same forecasts as the rebound inventory.
    for model in REQUIRED:
        registered = {a['path'] for a in config['artifacts'] if a.get('model') == model
                      and a.get('split') == 'held_out' and int(a.get('seed', 42)) == 42 and not a.get('model_alias')}
        rebound = {a['path'] for a in artifacts if a['model'] == model and a['split'] == 'held_out'
                   and not a.get('model_alias')}
        if registered and registered != rebound:
            raise ValueError(f'{BASE_RECIPE} binds different {model} forecasts than the recovery inventory')
    for fit_ in receipt['fits']:
        base, job, _ = fit_details(receipt, fit_)
        for split in SPLITS:
            templates = [a for a in artifacts if a['model'] == fit_['reference_model']
                         and a['split'] == split and not a.get('model_alias')]
            if len(templates) != 1:
                raise ValueError(f'Need one registered {fit_["reference_model"]} {split} prediction contract')
            declaration = copy.deepcopy(templates[0])
            declaration.update(model=fit_['model'], format='direct_cif', cohort_from_metadata=True,
                               path=str(base/'predictions'/job['row']['run_directory']/split/'direct_cr_predictions.parquet'))
            declaration.pop('model_alias', None)
            if not Path(declaration['path']).is_file():
                raise FileNotFoundError(declaration['path'])
            artifacts.append(declaration)
    contrasts = contrast_family(fractions, seed_twins)
    output = directory(root)/'analysis'
    output.mkdir(parents=True, exist_ok=True)
    manifest = read(config['contrast_manifest'])
    manifest['essential_contrasts'] = {NAME: contrasts}
    immutable(output/'contrasts.yaml', manifest)
    for key in ('recovery_original_analysis', 'recovery_deferred_models', 'recovery_scope'):
        config.pop(key, None)  # never merge earlier (uncorrected) summaries into these results
    config.update(artifacts=deduplicate_artifacts(artifacts), contrast_manifest=str(output/'contrasts.yaml'),
        extra_contrasts={}, opera_model=None, route_weights=None, design_search=False,
        strategy_candidates=[], clinical_threshold_artifacts=[], identity_date_sensitivity=False,
        stratified_reanalysis={}, patient_groups={}, operating_points={'rules': [], 'pairs': []},
        patient_gain_contrasts=[], contrast_touch_models=sorted(FITS), coverage_roster=None,
        compute_inventory=None)
    immutable(output/'analysis.yaml', config)
    report = dict(status='ready', analysis=str(output/'analysis.yaml'), contrasts=contrasts,
                  fractions_included=list(fractions), seed_twins_included=list(seed_twins),
                  base_recipe=str(root/'analyses'/BASE_RECIPE/'analysis.yaml'),
                  estimand=config.get('estimand'),
                  bootstrap_replicates=int(config.get('bootstrap_replicates', 1000)),
                  strata=effective_strata(config))
    immutable(output/'preparation.yaml', report)
    return report


def selections(root, receipt):
    """Selected checkpoints of the matched fits and their registered twins (aggregates only)."""
    from bonsai.functional.checkpointing import verified_training_selection
    rows = {}
    for fit_ in receipt['fits']:
        base, job, _ = fit_details(receipt, fit_)
        for label, run in ((fit_['model'], base/'neural_runs'/job['row']['run_directory']),
                           (fit_['reference_model'], Path(fit_['reference_run']))):
            try:
                rows[label] = verified_training_selection(run)
            except Exception as error:  # noqa: BLE001 - report, do not stop the package
                rows[label] = dict(error=repr(error))
    return rows


def results(root):
    from opera.run.cutoff_recovery_results import run_analysis
    report = prepare_analysis(root)
    print(json.dumps(report, indent=2, default=str), flush=True)
    if report['status'] != 'ready':
        raise SystemExit(3)
    output = Path(report['analysis']).parent
    try:
        run_analysis(output)
    except Exception as error:  # noqa: BLE001 - review plot tables are optional here
        if not (output/'results/analysis_manifest.json').is_file():
            raise
        print(f'contrast results complete; review plot tables not built: {error}', flush=True)
    return package(root)


def package(root):
    from opera.evaluation.aggregate_export_files import aggregate_export_paths
    from opera.run.cutoff_recovery_results import AGGREGATES
    from opera.run.national20_check import PATIENT_COLUMNS, _header
    from scripts.audit_paper_download_archives import audit_archive
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        raise ValueError('Run prepare first')
    output = directory(root)/'analysis'
    results_dir = output/'results'
    if not (results_dir/'analysis_manifest.json').is_file():
        raise ValueError('Matched-rate analysis not complete; run results first')
    files = {f'{DIRECTORY}/analysis/{p.name}': p for p in aggregate_export_paths(results_dir, AGGREGATES)}
    for name in ('contrasts.yaml', 'preparation.yaml'):
        files[f'{DIRECTORY}/analysis/{name}'] = output/name
    files[f'{DIRECTORY}/manifest.yaml'] = directory(root)/'manifest.yaml'
    for member, path in files.items():
        if path.suffix in {'.csv', '.gz'} and _header(path) & PATIENT_COLUMNS:
            raise ValueError(f'Patient column in aggregate export: {path}')
    target = directory(root)/f'download_{NAME}.zip'
    temporary = target.with_name(f'.{target.name}.{uuid.uuid4().hex}.writing')
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for member, path in sorted(files.items()):
            if path.suffix == '.yaml':  # the download audit accepts JSON, not YAML
                archive.writestr(member[:-len('.yaml')] + '.json', json.dumps(read(path), indent=2, default=str))
            else:
                archive.write(path, member)
        archive.writestr(f'{DIRECTORY}/checkpoint_selection.json',
                         json.dumps(selections(root, receipt), indent=2, default=str))
        archive.writestr(f'{DIRECTORY}/status.json', json.dumps(status(root), indent=2, default=str))
    audit = audit_archive(temporary)
    if not audit['automated_check_passed']:
        raise ValueError(f'Archive requires disclosure review; kept at {temporary}: {audit["issues"]}')
    temporary.replace(target)
    print('DOWNLOAD:', target, flush=True)
    return target


def main():
    from dotenv import load_dotenv
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['prepare', 'fit', 'status', 'results', 'package'])
    p.add_argument('--root', type=Path, default=Path('data/cutoff_recovery_20261121'))
    p.add_argument('--model', choices=sorted(FITS), help='fit: one model only (default: any unclaimed)')
    a = p.parse_args()
    root = a.root.resolve()
    if a.stage == 'prepare':
        print(json.dumps(prepare(root), indent=2, default=str))
    elif a.stage == 'fit':
        print(json.dumps(fit(root, [a.model] if a.model else None), indent=2))
    elif a.stage == 'status':
        print(json.dumps(status(root), indent=2))
    elif a.stage == 'results':
        results(root)
    else:
        package(root)


if __name__ == '__main__':
    main()
