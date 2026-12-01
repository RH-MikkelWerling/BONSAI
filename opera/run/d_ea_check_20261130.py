"""Adapted-encoder disease-pooled models (30 Nov 2026); never changes registered fits.

Pre-specified in docs/D_EA_CHECK_20261130.md before any result. Pooled XGBoost (XP),
the one comparator that discriminated better than adapted OPERA on average, is one
model per outcome (and horizon) pooled across diseases. Its sequence-model twin was
fitted only on the cohort encoder (D_L). This add-on fits it on the adapted encoder:

* ``D_EA``  one model per outcome, pooled across all diseases, fine-tuned from the
            corrected adapted encoder; 69 fits, combined into one alias exactly as
            the 69 D_L fits form D_L.

Each D_EA recipe is the corrected seed-42 J_EA recipe narrowed to one outcome in
exactly the way D_L is the corrected J_L recipe narrowed to that outcome
(``narrow_to_outcome``, the outcome branch of
``prepare_supervision_factorial.factorial_configs``). ``prepare`` proves this on the
registered cohort jobs first: narrowing J_L must reproduce every registered D_L
config key for key, and the J_EA -> D_EA difference may touch only outcome-selection
keys. Encoder, vocabulary, encoder rate (0.1 x), epochs, selection, seed and splits
stay those of J_EA. Fits run through the recovery queue's claim/receipt path in
their own root; results pair D_EA with the registered forecasts in the corrected
results machinery with the paper_registered_01 settings.

    python -m opera.run.d_ea_check_20261130 prepare
    python -m opera.run.d_ea_check_20261130 fit [--max-jobs N] [--outcome O ...]   (GPU; many allocations)
    python -m opera.run.d_ea_check_20261130 status|results|package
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

NAME = 'd_ea_check_20261130'
DIRECTORY = NAME
SCOPE = ('Exploratory adapted-encoder disease-pooled models (one per outcome, pooled across '
         'diseases); no primary alias changes')
ALIAS = 'D_EA'
JOINT_REFERENCE = 'J_EA'          # recipe cloned and narrowed
COHORT_JOINT, COHORT_POOLED = 'J_L', 'D_L'   # the registered pair that defines the narrowing
SPLITS = ('held_out', 'tuning')
REQUIRED = ('XP', 'J_EA', 'R_EA', 'J_L', 'D_L')
# Keys the narrowing may change (outcome selection only); anything else is refused.
ALLOWED = (('outcomes',), ('cohorts',), ('cross_outcome', 'endpoint_groups'),
           ('cross_outcome', 'outcome_families'), ('supervision_factorial',),
           ('cutoff_recovery', 'export_embeddings'))


def contrast_family():
    """Pre-specified contrasts (docs/D_EA_CHECK_20261130.md)."""
    return {
        'D_EA_VS_XP': 'gain(D_EA,XP)',        # matched in structure to pooled XGBoost
        'P4_EA': 'gain(J_EA,D_EA)',           # outcome pooling after adaptation
        'R_EA_VS_D_EA': 'gain(R_EA,D_EA)',    # adapted OPERA against its disease-pooled twin
        'D_EA_VS_D_L': 'gain(D_EA,D_L)',      # adapted vs cohort disease-pooled
        # Registered references, recomputed in the same bootstrap.
        'EXT_R_EA_VS_XP': 'gain(R_EA,XP)',
        'P4': 'gain(J_L,D_L)',
    }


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


def outside_allowed(paths):
    return sorted(p for p in paths if not any(p[:len(a)] == a for a in ALLOWED))


def narrow_to_outcome(config, outcome):
    """One outcome across all diseases: the D branch of factorial_configs, applied to a J recipe."""
    if outcome not in config.get('outcomes', {}):
        raise ValueError(f'{outcome} is not an outcome of the joint recipe')
    result = copy.deepcopy(config)
    result['outcomes'] = {outcome: copy.deepcopy(config['outcomes'][outcome])}
    result['cohorts'] = {name: copy.deepcopy(cohort) for name, cohort in config['cohorts'].items()
                         if outcome not in cohort.get('exclude_outcomes', [])}
    if not result['cohorts']:
        raise ValueError(f'No disease keeps {outcome}')
    for key in ('endpoint_groups', 'outcome_families'):
        groups = config.get('cross_outcome', {}).get(key)
        if groups is not None:
            result['cross_outcome'][key] = {group: [n for n in members if n == outcome]
                                            for group, members in groups.items() if outcome in members}
    if 'supervision_factorial' in result:
        result['supervision_factorial'].update(regime='D', fine_cohort=None, outcome=outcome)
    if 'export_embeddings' in result.get('cutoff_recovery', {}):
        result['cutoff_recovery']['export_embeddings'] = False   # as for every D_L recovery job
    return result


def pooled_outcome(config):
    outcomes = list(config.get('outcomes', {}))
    if len(outcomes) != 1:
        raise ValueError(f'Disease-pooled recipe must have one outcome, found {len(outcomes)}')
    return outcomes[0]


def check_narrowing(joint, pooled_by_outcome):
    """The narrowing must reproduce every registered D_L config from J_L, key for key."""
    differences = {}
    for outcome, pooled in pooled_by_outcome.items():
        diff = changed_paths(pooled, narrow_to_outcome(joint, outcome))
        if diff:
            differences[outcome] = sorted('.'.join(map(str, p)) for p in diff)[:8]
        beyond = outside_allowed(changed_paths(joint, pooled))
        if beyond:
            raise ValueError(f'{COHORT_POOLED} {outcome} differs from {COHORT_JOINT} beyond outcome '
                             f'selection: {[".".join(map(str, p)) for p in beyond[:8]]}')
    if differences:
        raise ValueError(f'Narrowing {COHORT_JOINT} does not reproduce the registered {COHORT_POOLED} '
                         f'configs: {dict(list(differences.items())[:5])}')
    return sorted({'.'.join(map(str, p)) for pooled in pooled_by_outcome.values()
                   for p in changed_paths(joint, pooled)})


def adapted_recipe(joint, outcome):
    """J_EA narrowed to one outcome; refuse anything beyond outcome selection."""
    if int(joint.get('seed', -1)) != 42:
        raise ValueError(f'{JOINT_REFERENCE}: expected the registered seed-42 recipe')
    if joint.get('training', {}).get('train_patient_fraction') not in (None, 1, 1.):
        raise ValueError(f'{JOINT_REFERENCE}: expected the full-training-data recipe')
    candidate = narrow_to_outcome(joint, outcome)
    beyond = outside_allowed(changed_paths(joint, candidate))
    if beyond:
        raise ValueError(f'{ALIAS} {outcome} differs beyond outcome selection: {beyond[:8]}')
    return candidate


# ── Prepare ───────────────────────────────────────────────────────────────

def verified_plan(root):
    plan = read(Path(root)/'queue_plan.yaml')
    if sha(Path(plan['bundle'])/'bundle.json') != plan['bundle_sha256']:
        raise ValueError('Frozen recovery bundle changed')
    return plan


def job_config(plan, job, label):
    path = Path(plan['bundle'])/job['row']['config_path']
    if sha(path) != job['row']['config_sha256']:
        raise ValueError(f'Corrected {label} config changed')
    return path, read(path)


def registered_pooled_jobs(plan):
    """Seed-42 epoch-10 D_L recovery jobs, keyed by outcome (exactly one each)."""
    jobs = {}
    for digest, job in plan['jobs'].items():
        if COHORT_POOLED in job['models'] and int(job['row']['seed']) == 42 \
                and job.get('pretraining_epochs') == 10:
            _, config = job_config(plan, job, COHORT_POOLED)
            outcome = pooled_outcome(config)
            if outcome in jobs:
                raise ValueError(f'Two registered {COHORT_POOLED} jobs for {outcome}')
            jobs[outcome] = (digest, job, config)
    if not jobs:
        raise ValueError(f'No registered seed-42 {COHORT_POOLED} jobs in the recovery plan')
    return jobs


def prepare(root):
    from opera.run.cutoff_recovery_epoch20 import reference_job
    from opera.run.prepare_paper_run_bundle import write_bundle
    root = Path(root).resolve()
    plan = verified_plan(root)
    base = directory(root)
    _, cohort_joint = reference_job(plan, COHORT_JOINT)
    _, joint_l = job_config(plan, cohort_joint, COHORT_JOINT)
    pooled = registered_pooled_jobs(plan)
    narrowing = check_narrowing(joint_l, {o: c for o, (_, _, c) in pooled.items()})
    joint_digest, joint_job = reference_job(plan, JOINT_REFERENCE)
    joint_path, joint_ea = job_config(plan, joint_job, JOINT_REFERENCE)
    if sorted(set(joint_job['splits']) & set(SPLITS)) != sorted(SPLITS):
        raise ValueError(f'{JOINT_REFERENCE} job does not evaluate both tuning and held_out')
    missing = sorted(set(pooled) - set(joint_ea['outcomes']))
    if missing:
        raise ValueError(f'{JOINT_REFERENCE} lacks outcomes that have {COHORT_POOLED} fits: {missing}')
    entries, specs, fits = [], {}, []
    for outcome in sorted(pooled):
        pooled_digest, pooled_job, _ = pooled[outcome]
        candidate = adapted_recipe(joint_ea, outcome)
        key = hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()
        origin = joint_job['row']['origin']
        entries.append(dict(name=f'seed42/{origin}/D_all_diseases__{outcome}', phase='supervision',
                            origin=origin, seed=42, condition={}, config=candidate,
                            recovery_models=[ALIAS], source_id=key))
        specs[key] = dict(family=joint_job['family'], models=[ALIAS], splits=list(SPLITS),
                          removal_splits=[], pretraining_epochs=joint_job.get('pretraining_epochs'),
                          priority=-1, dependencies=list(joint_job.get('dependencies', [])),
                          source_config=str(joint_path), source_config_sha256=sha(joint_path),
                          reference_job=joint_digest, reference_model=JOINT_REFERENCE, outcome=outcome)
        fits.append(dict(model=ALIAS, outcome=outcome, job=key, reference_job=joint_digest,
                         cohort_pooled_job=pooled_digest,
                         cohort_pooled_run_directory=pooled_job['row']['run_directory'],
                         changed=sorted('.'.join(map(str, p)) for p in changed_paths(joint_ea, candidate))))
    bundle = base/'bundle'
    expected = {e['source_id']: e['config'] for e in entries}
    if (bundle/'bundle.json').is_file():
        manifest = json.loads((bundle/'bundle.json').read_text())
        actual = {r['source_id']: read(bundle/r['config_path']) for r in manifest['runs']}
        if actual != expected:
            raise ValueError(f'D_EA add-on changed; do not overwrite its fits: {bundle}')
    else:
        manifest = write_bundle(entries, bundle, provenance=dict(scope=SCOPE))
    for row in manifest['runs']:
        if sha(bundle/row['config_path']) != row['config_sha256']:
            raise ValueError('D_EA config changed')
        specs[row['source_id']]['row'] = row
    for key, spec in specs.items():
        immutable(base/'jobs'/f'{key}.yaml', spec)
    immutable(base/'queue_plan.yaml', dict(
        bundle=str(bundle), bundle_sha256=sha(bundle/'bundle.json'), jobs=specs,
        settings=f'Registered corrected {JOINT_REFERENCE} recipe narrowed to one outcome, as {COHORT_POOLED} narrows {COHORT_JOINT}'))
    receipt = dict(scope=SCOPE, recovery_plan_sha256=sha(root/'queue_plan.yaml'), queue_root=str(base),
                   fits=fits, n_fits=len(fits), registered_narrowing_keys=narrowing,
                   reference=dict(joint=JOINT_REFERENCE, joint_job=joint_digest,
                                  encoder_lr_multiplier=joint_ea.get('training', {}).get('encoder_lr_multiplier'),
                                  dapt_ckpt=joint_ea.get('dapt_ckpt')),
                   prespecification='docs/D_EA_CHECK_20261130.md',
                   lock='Cannot replace any registered alias; exploratory, post-test and single seed')
    immutable(base/'manifest.yaml', receipt)
    return receipt


def registry(root):
    path = directory(root)/'manifest.yaml'
    if not path.is_file():
        return None
    receipt = read(path)
    if receipt['recovery_plan_sha256'] != sha(Path(root)/'queue_plan.yaml'):
        raise ValueError('D_EA registry belongs to another recovery queue')
    return receipt


def fit_details(receipt, fit_):
    base = Path(receipt['queue_root'])
    plan = read(base/'queue_plan.yaml')
    if sha(Path(plan['bundle'])/'bundle.json') != plan['bundle_sha256']:
        raise ValueError('D_EA bundle changed')
    job = plan['jobs'][fit_['job']]
    path = Path(plan['bundle'])/job['row']['config_path']
    if sha(path) != job['row']['config_sha256']:
        raise ValueError('D_EA config changed')
    return base, job, read(path)


# ── Fits ──────────────────────────────────────────────────────────────────

def fit(root, outcomes=None, max_jobs=None):
    """Claim and run pending D_EA fits until none remain (or ``max_jobs``); one GPU per worker.

    Several allocations can run this at once: each claims a fit before training it.
    """
    from opera.run.paper_worker import Claim, now, record_attempt, record_failure
    receipt = registry(Path(root).resolve())
    if receipt is None:
        raise ValueError('Run prepare first')
    worker = f'{socket.gethostname()}-{os.getpid()}'
    report, finished, failures = {}, 0, 0
    for fit_ in receipt['fits']:
        if outcomes and fit_['outcome'] not in outcomes:
            continue
        if max_jobs is not None and finished >= max_jobs:
            break
        base, job, config = fit_details(receipt, fit_)
        digest = fit_['job']
        if completed(base, digest, job):
            report[fit_['outcome']] = 'evaluated'
            continue
        if not encoder_ready(config):
            raise RuntimeError(f'Corrected adapted encoder not ready: {config["dapt_ckpt"]}')
        run = base/'neural_runs'/job['row']['run_directory']
        run.mkdir(parents=True, exist_ok=True)
        failed = run/'worker_failed.json'
        if failed.is_file() and read(failed).get('attempts', 0) >= 2:
            report[fit_['outcome']] = 'failed_needs_inspection'
            continue
        claim = Claim(run, worker, 60)
        if not claim.acquire():
            report[fit_['outcome']] = 'claimed_elsewhere'
            continue
        started, status_ = now(), 'failed'
        try:
            if completed(base, digest, job):  # finished elsewhere between scan and claim
                status_ = 'evaluated'
            else:
                print(f'D_EA FIT {fit_["outcome"]}: {run}', flush=True)
                with (run/'recovery_job.log').open('a') as log:
                    subprocess.run([sys.executable, '-u', '-m', 'opera.run.cutoff_recovery_worker', 'one-job',
                                    '--root', str(base), '--job', digest], check=True,
                                   stdout=log, stderr=subprocess.STDOUT)
                if not completed(base, digest, job):
                    raise RuntimeError(f'{fit_["outcome"]} exited without verified evaluations')
                status_ = 'evaluated'
                finished += 1
            failures = 0
            failed.unlink(missing_ok=True)
        except Exception as error:  # noqa: BLE001 - record, move on, stop after three in a row
            record_failure(run, worker, error)
            failures += 1
            print(f'FAILED {fit_["outcome"]}: {error!r}; inspect {run/"recovery_job.log"}', flush=True)
            if failures >= 3:
                raise RuntimeError('Three consecutive D_EA failures; inspect allocation/configuration') from error
        finally:
            record_attempt(run, worker, started, status_)
            claim.release()
        report[fit_['outcome']] = status_
    return report


def status(root):
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        return dict(status='not_prepared')
    states = {}
    for fit_ in receipt['fits']:
        base, job, config = fit_details(receipt, fit_)
        run = base/'neural_runs'/job['row']['run_directory']
        states[fit_['outcome']] = ('evaluated' if completed(base, fit_['job'], job) else
                                   'claimed_check_heartbeat' if (run/'.worker_claim.json').exists() else
                                   'failed_or_retryable' if (run/'worker_failed.json').exists() else
                                   'ready' if encoder_ready(config) else 'waiting_for_encoder')
    counts = {s: list(states.values()).count(s) for s in sorted(set(states.values()))}
    archive = directory(root)/f'download_{NAME}.zip'
    return dict(scope=SCOPE, n_fits=len(states), counts=counts,
                pending=sorted(o for o, s in states.items() if s != 'evaluated'),
                analysis='complete' if (directory(root)/'analysis/results/analysis_manifest.json').is_file()
                else 'pending',
                download=str(archive) if archive.is_file() else None)


# ── Results ───────────────────────────────────────────────────────────────

def pooled_templates(artifacts, run_directory, split):
    return [a for a in artifacts if a['model'] == COHORT_POOLED and a['split'] == split
            and f'/{run_directory}/' in a['path']]


def prepare_analysis(root):
    from opera.run.cutoff_recovery_results import deduplicate_artifacts, rebound_artifacts
    from opera.run.national20_check import BASE_RECIPE, base_recipe, effective_strata
    root = Path(root).resolve()
    receipt = registry(root)
    if receipt is None:
        return dict(status='not_prepared')
    pending = [f['outcome'] for f in receipt['fits']
               if not completed(Path(receipt['queue_root']), f['job'], fit_details(receipt, f)[1])]
    if pending:
        return dict(status='waiting', outcomes=pending)
    plan = verified_plan(root)
    if sha(Path(plan['analyses'])) != plan['analyses_sha256']:
        raise ValueError('Registered analysis inventory changed')
    declarations = [d for source in read(plan['analyses']) for d in source['artifacts']
                    if d['artifact']['model'] in REQUIRED and int(d['artifact'].get('seed', 42)) == 42
                    and d['artifact'].get('split') in SPLITS]
    artifacts, _, waiting, _ = rebound_artifacts(root, plan, declarations)
    if waiting:
        return dict(status='waiting', jobs=waiting)
    present = {a['model'] for a in artifacts}
    if not set(REQUIRED) <= present:
        raise ValueError(f'Registered seed-42 predictions missing: {sorted(set(REQUIRED) - present)}')
    artifacts = [a for a in artifacts if not a.get('model_alias')]
    config = base_recipe(root)
    # The registered held-out recipe must bind the same forecasts as the rebound inventory.
    for model in REQUIRED:
        registered = {a['path'] for a in config['artifacts'] if a.get('model') == model
                      and a.get('split') == 'held_out' and int(a.get('seed', 42)) == 42 and not a.get('model_alias')}
        rebound = {a['path'] for a in artifacts if a['model'] == model and a['split'] == 'held_out'}
        if registered and registered != rebound:
            raise ValueError(f'{BASE_RECIPE} binds different {model} forecasts than the recovery inventory')
    # D_EA declarations: each outcome's D_L declaration as template, pointed at the D_EA fit.
    added, without = [], []
    for fit_ in receipt['fits']:
        base, job, _ = fit_details(receipt, fit_)
        for split in SPLITS:
            templates = pooled_templates(artifacts, fit_['cohort_pooled_run_directory'], split)
            if len(templates) > 1:
                raise ValueError(f'Several {COHORT_POOLED} {split} contracts for {fit_["outcome"]}')
            if not templates:
                without.append(f'{fit_["outcome"]}/{split}')
                continue
            declaration = copy.deepcopy(templates[0])
            declaration.update(model=ALIAS, format='direct_cif', cohort_from_metadata=True,
                               path=str(base/'predictions'/job['row']['run_directory']/split/'direct_cr_predictions.parquet'))
            if not Path(declaration['path']).is_file():
                raise FileNotFoundError(declaration['path'])
            added.append(declaration)
    if not any(a['split'] == 'held_out' for a in added):
        raise ValueError(f'No registered held-out {COHORT_POOLED} declaration to pair D_EA with')
    artifacts.extend(added)
    contrasts = contrast_family()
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
        patient_gain_contrasts=[], contrast_touch_models=[ALIAS], coverage_roster=None,
        compute_inventory=None)
    immutable(output/'analysis.yaml', config)
    report = dict(status='ready', analysis=str(output/'analysis.yaml'), contrasts=contrasts,
                  d_ea_declarations=len(added),
                  outcomes_without_registered_d_l_contract=without,
                  base_recipe=str(root/'analyses'/BASE_RECIPE/'analysis.yaml'),
                  estimand=config.get('estimand'),
                  bootstrap_replicates=int(config.get('bootstrap_replicates', 1000)),
                  strata=effective_strata(config))
    immutable(output/'preparation.yaml', report)
    return report


def selections(receipt):
    """Selected epochs of the D_EA fits (aggregates only)."""
    from bonsai.functional.checkpointing import verified_training_selection
    rows = {}
    for fit_ in receipt['fits']:
        base, job, _ = fit_details(receipt, fit_)
        try:
            rows[fit_['outcome']] = verified_training_selection(base/'neural_runs'/job['row']['run_directory'])
        except Exception as error:  # noqa: BLE001 - report, do not stop the package
            rows[fit_['outcome']] = dict(error=repr(error))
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
        raise ValueError('D_EA analysis not complete; run results first')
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
                         json.dumps(selections(receipt), indent=2, default=str))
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
    p.add_argument('--outcome', nargs='*', help='fit: only these outcomes (default: any unclaimed)')
    p.add_argument('--max-jobs', type=int, help='fit: stop after this many completed fits')
    a = p.parse_args()
    root = a.root.resolve()
    if a.stage == 'prepare':
        print(json.dumps(prepare(root), indent=2, default=str))
    elif a.stage == 'fit':
        print(json.dumps(fit(root, a.outcome, a.max_jobs), indent=2))
    elif a.stage == 'status':
        print(json.dumps(status(root), indent=2))
    elif a.stage == 'results':
        results(root)
    else:
        package(root)


if __name__ == '__main__':
    main()
