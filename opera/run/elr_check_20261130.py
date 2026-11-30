"""Encoder learning-rate sensitivity on corrected forecasts (30 Nov 2026); no training or inference.

The cohort-encoder fits fine-tuned the encoder at 0.05 x the head's learning
rate and the national/adapted fits at 0.1 x. The corrected release already holds
cohort fits with the encoder at the head's full rate (1.0 x, a 20-fold
increase). This add-on pairs them with their primary twins:

    ELR_J      = gain(J_ELR10_L, J_L)
    ELR_OAOWN  = gain(J_OA_OWN_ELR10_L, J_OA_OWN_L)

Forecasts, cell metadata, estimand and bootstrap settings are taken from the
registered recipe ``analyses/paper_registered_00/analysis.yaml`` (seed 42,
held-out and tuning). The paired patient bootstrap runs through the corrected
results machinery (``cutoff_recovery_results.run_analysis``). Only aggregates
are packaged. The contrasts are not in scope 00 itself because the registered
recovery deferred the historical design search that carries ENCODER_LR.

    python -m opera.run.elr_check_20261130 prepare|results|status|package
"""
import argparse
import copy
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from opera.run.cutoff_recovery_worker import read
from opera.run.finish_figure_inputs import immutable, sha

NAME = 'elr_check_20261130'
SOURCE_SCOPE = 'paper_registered_00'
CONTRASTS = {'ELR_J': 'gain(J_ELR10_L,J_L)',
             'ELR_OAOWN': 'gain(J_OA_OWN_ELR10_L,J_OA_OWN_L)'}
MODELS = ('J_L', 'J_ELR10_L', 'J_OA_OWN_L', 'J_OA_OWN_ELR10_L')
SPLITS = ('held_out', 'tuning')
SCOPE = 'Exploratory encoder learning-rate sensitivity on corrected forecasts; no primary alias changes'


def directory(root):
    return Path(root)/NAME


def _names(artifact):
    """Every name a declaration answers to: its model, its alias, and either without the _L suffix."""
    names = {artifact.get('model'), artifact.get('model_alias')} - {None}
    return names | {n + '_L' for n in names if not n.endswith('_L')}


def select_artifacts(config):
    """Seed-42 held-out and tuning declarations of the four models; fail if any is absent.

    Scope 00 can declare a model under an alias (``model_alias``) or without the ``_L``
    suffix; such declarations are accepted and renamed to the canonical model, but each
    model and split must resolve to exactly one forecast file.
    """
    chosen, missing, ambiguous = [], [], []
    for model in MODELS:
        for split in SPLITS:
            found = {}
            for a in config['artifacts']:
                if (model in _names(a) and a.get('split') == split
                        and int(a.get('seed', 42)) == 42):
                    found.setdefault(a['path'], a)
            if not found:
                missing.append(f'{model}/{split}')
            elif len(found) > 1:
                ambiguous.append(f'{model}/{split}: {sorted(found)}')
            else:
                item = copy.deepcopy(next(iter(found.values())))
                item['model'] = model
                item.pop('model_alias', None)
                chosen.append(item)
    if missing or ambiguous:
        near = sorted({f"{a.get('model')}|{a.get('model_alias')}" for a in config['artifacts']
                       if 'ELR' in str(a.get('model')) + str(a.get('model_alias'))})
        raise ValueError(f'{SOURCE_SCOPE}: missing {missing}; ambiguous {ambiguous}; '
                         f'ELR declarations present (model|alias): {near}')
    absent = [a['path'] for a in chosen if not Path(a['path']).is_file()]
    if absent:
        raise FileNotFoundError(f'{len(absent)} forecast files absent, e.g. {absent[0]}')
    return chosen


def check_registered(root, artifacts, config):
    """The forecasts must be the corrected ones scope 00 analysed (same paths and hashes)."""
    touched = set(config.get('contrast_touch_models') or [])
    stale = [m for m in MODELS if m not in touched]
    if stale:
        raise ValueError(f'{SOURCE_SCOPE} did not refresh {stale}; these may be uncorrected forecasts')
    manifest_path = root/'analyses'/SOURCE_SCOPE/'results/analysis_manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'{manifest_path}: scope 00 must be complete before this check')
    hashes = json.loads(manifest_path.read_text()).get('input_sha256', {})
    for artifact in artifacts:
        recorded = hashes.get(artifact['path'])
        if recorded is None:
            raise ValueError(f'{artifact["path"]} was not an input of {SOURCE_SCOPE}')
        if sha(artifact['path']) != recorded:
            raise ValueError(f'{artifact["path"]} changed after {SOURCE_SCOPE} analysed it')
    return len(artifacts)


def prepare(root):
    root = Path(root).resolve()
    source = root/'analyses'/SOURCE_SCOPE/'analysis.yaml'
    if not source.is_file():
        raise FileNotFoundError(source)
    config = read(source)
    artifacts = select_artifacts(config)
    checked = check_registered(root, artifacts, config)
    if int(config.get('bootstrap_replicates', 1000)) != 1000:
        raise ValueError('Registered contrasts use B=1000 paired patient replicates')
    base = directory(root)
    base.mkdir(parents=True, exist_ok=True)
    manifest = read(config['contrast_manifest'])
    manifest['essential_contrasts'] = {NAME: dict(CONTRASTS)}
    immutable(base/'contrasts.yaml', manifest)
    for key in ('recovery_original_analysis', 'recovery_deferred_models', 'recovery_scope'):
        config.pop(key, None)  # never merge earlier (uncorrected) summaries into these results
    config.update(artifacts=artifacts, contrast_manifest=str(base/'contrasts.yaml'),
                  extra_contrasts={}, opera_model=None, route_weights=None, design_search=False,
                  strategy_candidates=[], clinical_threshold_artifacts=[],
                  identity_date_sensitivity=False, stratified_reanalysis={}, patient_groups={},
                  operating_points={'rules': [], 'pairs': []}, patient_gain_contrasts=[],
                  contrast_touch_models=list(MODELS), coverage_roster=None, compute_inventory=None)
    immutable(base/'analysis.yaml', config)
    report = dict(status='ready', scope=SCOPE, analysis=str(base/'analysis.yaml'),
                  source=str(source), source_sha256=sha(source), contrasts=CONTRASTS,
                  artifacts_checked_against_scope_00=checked, splits=list(SPLITS), seed=42,
                  estimand=config.get('estimand'),
                  bootstrap_replicates=int(config.get('bootstrap_replicates', 1000)))
    immutable(base/'preparation.yaml', report)
    return report


def results(root):
    from opera.run.cutoff_recovery_results import run_analysis
    report = prepare(root)
    print(json.dumps(report, indent=2, default=str), flush=True)
    base = directory(Path(root).resolve())
    try:
        run_analysis(base)
    except Exception as error:  # noqa: BLE001 - plot tables are optional here
        if not (base/'results/analysis_manifest.json').is_file():
            raise
        print(f'contrast results complete; review plot tables not built: {error}', flush=True)
    return package(root)


def status(root):
    base = directory(Path(root).resolve())
    archive = base/f'download_{NAME}.zip'
    return dict(scope=SCOPE, prepared=(base/'analysis.yaml').is_file(),
                analysis='complete' if (base/'results/analysis_manifest.json').is_file() else 'pending',
                download=str(archive) if archive.is_file() else None)


def package(root):
    from opera.evaluation.aggregate_export_files import aggregate_export_paths
    from opera.run.cutoff_recovery_results import AGGREGATES
    from opera.run.package_figure_review import PATIENT_COLUMNS
    base = directory(Path(root).resolve())
    results_dir = base/'results'
    if not (results_dir/'analysis_manifest.json').is_file():
        raise ValueError('ELR analysis not complete; run results first')

    def safe(path):
        if path.suffix == '.csv':
            with path.open(newline='') as handle:
                columns = {c.lower().strip() for c in next(csv.reader(handle), [])}
            if columns & PATIENT_COLUMNS:
                raise ValueError(f'Patient column in aggregate export: {path}')
        return path

    target = base/f'download_{NAME}.zip'
    temporary = target.with_suffix('.writing')
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for path in aggregate_export_paths(results_dir, AGGREGATES):
            archive.write(safe(path), f'analysis/{path.name}')
        archive.write(base/'contrasts.yaml', 'analysis/contrasts.yaml')
        archive.write(base/'preparation.yaml', 'preparation.yaml')
        archive.writestr('status.json', json.dumps(status(root), indent=2))
    temporary.replace(target)
    print('DOWNLOAD:', target, flush=True)
    return target


def main():
    from dotenv import load_dotenv
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['prepare', 'results', 'status', 'package'])
    p.add_argument('--root', type=Path, default=Path('data/cutoff_recovery_20261121'))
    a = p.parse_args()
    if a.stage == 'prepare':
        print(json.dumps(prepare(a.root), indent=2, default=str))
    elif a.stage == 'results':
        results(a.root)
    elif a.stage == 'status':
        print(json.dumps(status(a.root), indent=2))
    else:
        package(a.root)


if __name__ == '__main__':
    main()
