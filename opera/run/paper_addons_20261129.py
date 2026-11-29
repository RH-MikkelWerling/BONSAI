"""Paper add-ons, 29 Nov 2026: three aggregate outputs from existing corrected forecasts.

No training, inference or refit. Everything reads forecasts the cutoff recovery
already produced and reuses the registered analysis code:

1. contrasts    CORRECTED_R_EA_VS_S_L = gain(R_EA,S_L) and CORRECTED_R_EA_VS_LR =
                gain(R_EA,LR), held-out, seed 42, through analyse_locked_predictions
                (via cutoff_recovery_results.run_analysis), configured like core_damage
                on the held-out paper_registered_01 recipe. A train-only cell group
                ``tabular_comparator_cells`` adds the same contrasts summarised over
                the cells where the tabular fits exist (the O7/T3 cell set).
2. reliability  per-task probability bins for R_EA, J_EA, XP and X under their own
                model ids, from core_damage's raw calibration table.
3. flipi2       FLIPI2 against second-line treatment or death at one year for the
                corrected R_EA, with the pre-17-Nov treatment-failure definition, on
                the same score-available patients, through the clinical
                discrimination code that wrote clinical_discrimination.csv.

    python -m opera.run.paper_addons_20261129 prepare|run|status|package [--only ...]
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

NAME = 'paper_addons_20261129'
CONTRASTS = {'CORRECTED_R_EA_VS_S_L': 'gain(R_EA,S_L)',
             'CORRECTED_R_EA_VS_LR': 'gain(R_EA,LR)'}
MATCHED_GROUP = 'tabular_comparator_cells'
MATCHED_COLUMN = 'tabular_fits_present'
RELIABILITY_MODELS = ('R_EA', 'J_EA', 'XP', 'X')
# Treatment-failure FLIPI2 comparison as first reported (uncorrected adapted OPERA,
# clinical_discrimination.csv): labels, weights and index ranks do not depend on the model.
FLIPI2_EXPECTED = dict(n_patients=293, n_cases=136, n_controls=76, index_auc=0.4388596325341239)
REPO = Path(__file__).resolve().parents[2]
RELEASE_RECIPE = REPO/'opera/configs/clinical_score_panels.release_20261109.yaml'
# Frozen held-out R_EA clinical workspace before the FLIPI2 OS change (finish_story_inputs).
ORIGINAL_RECIPE = Path('data/paper_256_v3_national_20261111/clinical_20261115/R_EA/clinical_scores.yaml')
PATIENT_COLUMNS = {'patient_id', 'subject_id', 'person_id', 'pid', 'cpr', 'pnr'}
COMPONENTS = ('reliability', 'flipi2', 'contrasts')


def read(path):
    return yaml.safe_load(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def immutable(path, data):
    from opera.run.finish_figure_inputs import immutable as write_once
    write_once(Path(path), data)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.writing')
    temporary.write_text(json.dumps(data, indent=2, default=str) + '\n')
    temporary.replace(path)


def held_out(artifacts, model, *, many=False):
    """Seed-42 held-out declarations of one model; aliased copies (UNCORRECTED_*) excluded."""
    found = [copy.deepcopy(a) for a in artifacts if a.get('model') == model
             and a.get('split') == 'held_out' and int(a.get('seed', 42)) == 42
             and not a.get('model_alias')]
    if not found or (not many and len(found) != 1):
        raise ValueError(f'Need {"at least" if many else "exactly"} one held-out seed-42 {model} '
                         f'forecast; found {len(found)}')
    return found


# -- 1. paired contrasts --------------------------------------------------------------------

def tabular_cells(estimates_path):
    """Cells with tabular (X and LR) held-out seed-42 fits: the O7/T3 cell set.

    Presence of a fit is decided at training time (no fit where a task lacked
    training support), never by held-out performance.
    """
    import pandas as pd
    keys = ['cohort', 'outcome', 'horizon_days']
    parts = []
    for chunk in pd.read_csv(estimates_path, usecols=['split', 'seed', 'model', *keys],
                             chunksize=2_000_000, low_memory=False):
        chunk = chunk.loc[(chunk.split == 'held_out') & (pd.to_numeric(chunk.seed) == 42)
                          & chunk.model.isin(['X', 'LR'])]
        parts.append(chunk.drop_duplicates())
    frame = pd.concat(parts, ignore_index=True).drop_duplicates()
    cells = {model: set(zip(part.cohort.astype(str), part.outcome.astype(str), part.horizon_days.astype(int)))
             for model, part in frame.groupby('model')}
    if set(cells) != {'X', 'LR'} or cells['X'] != cells['LR']:
        raise ValueError('X and LR held-out fits cover different cells; the matched cell set is ambiguous')
    return cells['X']


def with_tabular_cells(cell_metadata, cells):
    import numpy as np
    frame = cell_metadata.copy()
    present = list(zip(frame.cohort.astype(str), frame.outcome.astype(str), frame.horizon_days.astype(int)))
    frame[MATCHED_COLUMN] = np.where([cell in cells for cell in present], 'yes', 'no')
    return frame


def contrast_config(core, ext, cell_metadata_path, manifest_path):
    """core_damage's contrast set-up on the held-out paper_registered_01 recipe."""
    r_ea, = held_out(core['artifacts'], 'R_EA')
    if any(a.get('model') == 'R_EA' for a in ext['artifacts']):
        ext_r_ea, = held_out(ext['artifacts'], 'R_EA')
        if ext_r_ea['path'] != r_ea['path']:
            raise ValueError('core_damage and paper_registered_01 bind different corrected R_EA forecasts')
    s_l = held_out(ext['artifacts'], 'S_L', many=True)
    lr = held_out(ext['artifacts'], 'LR', many=True)
    for key in ('estimand', 'bootstrap_replicates', 'bootstrap_seed', 'bootstrap_method'):
        if core.get(key) != ext.get(key):
            raise ValueError(f'core_damage and paper_registered_01 differ in {key}')
    if int(ext.get('bootstrap_replicates', 1000)) != 1000:
        raise ValueError('Registered contrasts use B=1000 paired patient replicates')
    groups = copy.deepcopy(ext.get('cell_groups') or {})
    groups[MATCHED_GROUP] = dict(provenance='train_only', column=MATCHED_COLUMN, values=['yes'], label='yes')
    config = copy.deepcopy(ext)
    for key in ('recovery_original_analysis', 'recovery_deferred_models', 'recovery_scope'):
        config.pop(key, None)
    # Same exclusions as prepare_core (core_damage): only the named contrasts.
    config.update(artifacts=[r_ea, *s_l, *lr], contrast_manifest=str(manifest_path),
                  extra_contrasts={}, opera_model=None, route_weights=None, design_search=False,
                  strategy_candidates=[], clinical_threshold_artifacts=[],
                  identity_date_sensitivity=False, stratified_reanalysis={}, patient_groups={},
                  operating_points={'rules': [], 'pairs': []}, patient_gain_contrasts=[],
                  contrast_touch_models=['R_EA'], coverage_roster=None, compute_inventory=None,
                  cell_metadata=str(cell_metadata_path), cell_groups=groups)
    if config.get('cell_summary_strata'):
        config['cell_summary_strata'] = [*config['cell_summary_strata'], MATCHED_GROUP]
    return config


def prepare_contrasts(root):
    import pandas as pd
    from opera.run.analyse_locked_predictions import read_table
    directory = root/'analyses'/NAME
    core = read(root/'analyses/core_damage/analysis.yaml')
    ext = read(root/'analyses/paper_registered_01/analysis.yaml')
    estimates = root/'analyses/paper_registered_01/results/estimates.csv'
    if not estimates.is_file():
        raise FileNotFoundError(estimates)
    directory.mkdir(parents=True, exist_ok=True)
    source_cells = Path(ext['cell_metadata'])
    suffix = '.parquet' if source_cells.suffix in {'.parquet', '.pq'} else '.csv'
    cell_path = directory/f'cell_metadata_tabular_cells{suffix}'
    cells = with_tabular_cells(read_table(source_cells), tabular_cells(estimates))
    if cell_path.is_file():
        if not read_table(cell_path).reset_index(drop=True).equals(cells.reset_index(drop=True)):
            raise ValueError(f'Inputs changed; use a fresh add-on directory: {cell_path}')
    else:
        temporary = cell_path.with_name(cell_path.name + '.writing')
        cells.to_parquet(temporary, index=False) if suffix == '.parquet' else cells.to_csv(temporary, index=False)
        temporary.replace(cell_path)
    manifest = read(ext['contrast_manifest'])
    manifest['essential_contrasts'] = {NAME: dict(CONTRASTS)}
    immutable(directory/'contrasts.yaml', manifest)
    config = contrast_config(core, ext, cell_path, directory/'contrasts.yaml')
    missing = [a['path'] for a in config['artifacts'] if not Path(a['path']).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} forecast files absent, e.g. {missing[0]}')
    registered = root/'analyses/paper_registered_00/analysis.yaml'
    if registered.is_file():
        reg_paths = {a['path'] for a in read(registered)['artifacts'] if a.get('model') == 'S_L'
                     and a.get('split') == 'held_out' and int(a.get('seed', 42)) == 42}
        s_l_paths = {a['path'] for a in config['artifacts'] if a['model'] == 'S_L'}
        if reg_paths and reg_paths != s_l_paths:
            raise ValueError('paper_registered_00 and paper_registered_01 bind different corrected S_L forecasts')
    immutable(directory/'analysis.yaml', config)
    counts = pd.Series([a['model'] for a in config['artifacts']]).value_counts().to_dict()
    report = dict(status='ready', analysis=str(directory/'analysis.yaml'), contrasts=CONTRASTS,
                  base_recipe=str(root/'analyses/paper_registered_01/analysis.yaml'),
                  r_ea_source=str(root/'analyses/core_damage/analysis.yaml'),
                  artifacts_per_model={k: int(v) for k, v in counts.items()},
                  matched_cell_group=dict(stratum=MATCHED_GROUP, value='yes',
                                          cells=int((cells[MATCHED_COLUMN] == 'yes').sum()),
                                          definition='cells with held-out X and LR fits (O7/T3 set)'),
                  estimand=config.get('estimand'), bootstrap_replicates=int(config.get('bootstrap_replicates', 1000)))
    immutable(directory/'preparation.yaml', report)
    return report


def run_contrasts(root):
    from opera.run.cutoff_recovery_results import run_analysis
    directory = root/'analyses'/NAME
    if not (directory/'analysis.yaml').is_file():
        raise FileNotFoundError('Run the prepare stage first')
    try:
        run_analysis(directory)
    except Exception as error:  # noqa: BLE001 - plot tables are optional here
        if not (directory/'results/analysis_manifest.json').is_file():
            raise
        print(f'contrast results complete; review plot tables not built: {error}', flush=True)
    return dict(status='complete', results=str(directory/'results'))


# -- 2. reliability bins --------------------------------------------------------------------

def export_reliability(root, *, scope='core_damage', min_bin_count=5):
    import pandas as pd
    from opera.run.analyse_locked_predictions import read_table
    from opera.run.build_paper_plot_tables import reliability_by_model
    analysis = read(root/'analyses'/scope/'analysis.yaml')
    source = root/'analyses'/scope/'results/calibration.csv'
    if not source.is_file():
        raise FileNotFoundError(source)
    parts = []
    for chunk in pd.read_csv(source, chunksize=1_000_000, low_memory=False):
        parts.append(chunk.loc[(chunk.split == 'held_out') & (pd.to_numeric(chunk.seed) == 42)
                               & chunk.model.isin(RELIABILITY_MODELS)])
    raw = pd.concat(parts, ignore_index=True)
    table = reliability_by_model(raw, read_table(analysis['cell_metadata']), RELIABILITY_MODELS,
                                 seed=42, min_bin_count=min_bin_count)
    if {c.lower() for c in table.columns} & PATIENT_COLUMNS:
        raise ValueError('Patient column in reliability bins')
    output = root/'exports'/NAME/'reliability'
    output.mkdir(parents=True, exist_ok=True)
    target = output/'calibration.csv.gz'
    temporary = output/'calibration.writing.csv.gz'
    table.to_csv(temporary, index=False)
    temporary.replace(target)
    manifest = dict(status='complete', scope=scope, source=str(source), source_sha256=sha(source),
                    estimand=analysis.get('estimand'), split='held_out', seed=42,
                    models=list(RELIABILITY_MODELS), min_bin_count=min_bin_count,
                    suppressed_bins=int(len(raw) - len(table)),
                    rows={m: int(n) for m, n in table.model.value_counts().items()},
                    horizons={m: sorted(int(h) for h in part.horizon_days.unique())
                              for m, part in table.groupby('model')},
                    observed_fraction='IPCW-weighted event fraction per bin (secondary_analysis.reliability_tables)')
    write_json(output/'manifest.json', manifest)
    return manifest


# -- 3. FLIPI2 treatment failure ------------------------------------------------------------

def is_flipi2(value):
    return ''.join(c for c in str(value).casefold() if c.isalnum()) == 'flipi2'


def os_patch_keys():
    """Exactly the fields finish_story_inputs.flipi2_os_config changes."""
    from opera.run.finish_story_inputs import flipi2_os_config
    return sorted(flipi2_os_config({'native_endpoints': {'FLIPI2': {}}})['native_endpoints']['FLIPI2'])


def flipi2_entries(recipe):
    entries = []
    for entry in recipe.get('scores') or []:
        values = entry.get('index_values') or []
        values = [values] if isinstance(values, str) else values
        if any(is_flipi2(v) for v in [*values, entry.get('score_label', '')]):
            entries.append(entry)
    return entries


def treatment_failure_spec(recipe, release):
    """Undo the 17 Nov FLIPI2 OS patch on the corrected export's expanded entry.

    The endpoint fields come from the release recipe's FLIPI2 native endpoint
    (second-line treatment or death, one year); population, grouping and every
    other field stay those of the corrected export. Re-applying the OS patch
    must give back the exported entry exactly.
    """
    from opera.run.finish_story_inputs import flipi2_os_config
    entries = flipi2_entries(recipe)
    if len(entries) != 1:
        raise ValueError(f'Need exactly one FLIPI2 entry in the corrected clinical recipe; found {len(entries)}')
    exported = entries[0]
    if exported.get('outcome') != 'overall_survival':
        raise ValueError('Expected the OS-patched FLIPI2 entry of the corrected export')
    native = [v for k, v in (release.get('native_endpoints') or {}).items() if is_flipi2(k)]
    if len(native) != 1 or native[0].get('outcome') != 'treatment_failure':
        raise ValueError('Release recipe lacks the FLIPI2 treatment-failure endpoint')
    native = native[0]
    spec = copy.deepcopy(exported)
    for key in os_patch_keys():
        if key == 'horizon_days':
            spec[key] = int(max(native['horizons_days']))
        elif key in native:
            spec[key] = copy.deepcopy(native[key])
        else:
            raise ValueError(f'Release FLIPI2 endpoint lacks {key}')
    if flipi2_os_config({'scores': [copy.deepcopy(spec)]})['scores'][0] != exported:
        raise ValueError('FLIPI2 entry differs from the corrected export beyond the endpoint fields')
    if spec.get('model') != 'R_EA' or int(spec.get('seed', 42)) != 42:
        raise ValueError('Corrected clinical recipe is not the seed-42 R_EA recipe')
    return spec


# Fields that change which patients, labels or ranks enter the comparison; wording
# fields (labels, notes) are reported when they differ but cannot change a number.
SUBSTANTIVE = ('outcome', 'horizons_days', 'death_in_endpoint', 'id', 'cohorts', 'group_column',
               'group_map', 'group_order', 'index_column', 'index_values', 'endpoint_role', 'age_column',
               'score_column', 'score_date_column', 'model', 'seed')


def compare_original(spec, path):
    """Same endpoint, population and grouping as the frozen pre-OS recipe, when present."""
    if not Path(path).is_file():
        return dict(status='original_recipe_absent', path=str(path))
    original = read(path)
    entries = flipi2_entries(original)
    keys = [k for k in os_patch_keys() if k != 'horizon_days']
    if entries:
        if len(entries) != 1:
            raise ValueError('Original recipe has several FLIPI2 entries')
        reference = entries[0]
        keys = list(dict.fromkeys([*keys, *SUBSTANTIVE]))
    else:
        native = [v for k, v in (original.get('native_endpoints') or {}).items() if is_flipi2(k)]
        if len(native) != 1:
            raise ValueError('Original recipe has no FLIPI2 entry')
        reference = native[0]
    compared = [k for k in keys if k in reference]
    differing = [k for k in compared if reference[k] != spec.get(k)]
    substantive = [k for k in differing if k in SUBSTANTIVE]
    if substantive:
        raise ValueError(f'Treatment-failure FLIPI2 differs from the original recipe in {substantive}')
    return dict(status='matches' if not differing else 'matches_except_wording', path=str(path),
                sha256=sha(path), compared=compared, wording_differences=differing)


def reproduction_check(row, expected=FLIPI2_EXPECTED, tolerance=5e-4):
    observed = {key: row.get(key) for key in expected}
    passed = (row.get('status') == 'estimated'
              and all(int(row[key]) == expected[key] for key in ('n_patients', 'n_cases', 'n_controls'))
              and abs(float(row['index_auc']) - expected['index_auc']) < tolerance)
    return dict(passed=bool(passed), expected=expected, observed=observed, index_auc_tolerance=tolerance,
                note='Index AUC, patients and events depend only on labels, censoring weights and '
                     'index categories, so they must equal the earlier treatment-failure comparison.')


def flipi2_paths(root):
    clinical = root/'exports/clinical/R_EA'
    return clinical, root/'exports'/NAME/'flipi2_treatment_failure'


def prepare_flipi2(root, original_recipe=ORIGINAL_RECIPE):
    clinical, output = flipi2_paths(root)
    spec = treatment_failure_spec(read(clinical/'clinical_scores.yaml'), read(RELEASE_RECIPE))
    original = compare_original(spec, original_recipe)
    r_ea, = held_out(read(root/'analyses/core_damage/analysis.yaml')['artifacts'], 'R_EA')
    source = Path(r_ea['path'])
    intent = read(clinical/'intent.yaml')
    marker = read(source.parent/'evaluation_complete.json')
    if marker['prediction_sha256'] != intent['prediction_sha256']['held_out']:
        raise ValueError('core_damage R_EA held-out forecast is not the one behind the corrected clinical export')
    output.mkdir(parents=True, exist_ok=True)
    immutable(output/'flipi2_treatment_failure_spec.yaml', spec)
    return dict(status='ready', spec=str(output/'flipi2_treatment_failure_spec.yaml'),
                original_recipe=original, prediction_sha256=marker['prediction_sha256'])


def run_flipi2(root, original_recipe=ORIGINAL_RECIPE):
    import pandas as pd
    from opera.run.analyse_locked_predictions import read_table
    from opera.run.launch_adapted_clinical_comparison import compact, discrimination
    preparation = prepare_flipi2(root, original_recipe)
    clinical, output = flipi2_paths(root)
    spec = read(output/'flipi2_treatment_failure_spec.yaml')
    analysis = read(clinical/'analysis.yaml')
    metadata = read_table(analysis['patient_metadata'])
    metadata.subject_id = metadata.subject_id.astype(str)
    metadata = metadata.rename(columns=analysis.get('patient_metadata_column_map') or {})
    r_ea, = held_out(read(root/'analyses/core_damage/analysis.yaml')['artifacts'], 'R_EA')
    source = Path(r_ea['path'])
    if sha(source) != preparation['prediction_sha256']:
        raise ValueError('R_EA held-out forecast changed after its evaluation marker')
    private = output/'predictions_INTERNAL/held_out_flipi2_treatment_failure.parquet'
    private.parent.mkdir(exist_ok=True)
    if not private.exists():
        temporary = private.with_suffix('.writing')
        compact(str(source), temporary, [spec], metadata)
        temporary.replace(private)
    target = output/'clinical_discrimination_flipi2_treatment_failure.csv'
    temporary = output/'clinical_discrimination_flipi2_treatment_failure.writing.csv'
    discrimination(dict(opera_model='R_EA', artifacts=[{**r_ea, 'split': 'held_out', 'path': str(private)}]),
                   [spec], metadata, temporary)
    row = pd.read_csv(temporary).iloc[0].to_dict()
    temporary.replace(target)
    check = reproduction_check(row)
    write_json(output/'reproduction_check.json', check)
    manifest = dict(status='complete' if check['passed'] else 'reproduction_check_failed',
                    score_id=spec['id'], model='R_EA', outcome=spec['outcome'], horizon_days=int(row['horizon_days']),
                    original_recipe=preparation['original_recipe'], prediction_sha256=preparation['prediction_sha256'],
                    endpoint_source=str(RELEASE_RECIPE.relative_to(REPO)),
                    code='launch_adapted_clinical_comparison.compact + discrimination (as refresh_discrimination)')
    write_json(output/'manifest.json', manifest)
    if not check['passed']:
        raise ValueError(f'FLIPI2 reproduction check failed: {check["observed"]}')
    return manifest


# -- stages ---------------------------------------------------------------------------------

def _each(steps):
    """Run independent components; one failure does not stop the others."""
    report, failed = {}, []
    for name, step in steps:
        try:
            report[name] = step()
        except Exception as error:  # noqa: BLE001 - reported, re-raised below
            report[name] = dict(status='failed', reason=f'{type(error).__name__}: {error}')
            failed.append(name)
            print(f'[{name}] failed: {error}', flush=True)
    return report, failed


def prepare_reliability(root, scope='core_damage'):
    source = root/'analyses'/scope/'results/calibration.csv'
    if not source.is_file():
        raise FileNotFoundError(source)
    return dict(status='ready', source=str(source))


def prepare(root, only=COMPONENTS, original_recipe=ORIGINAL_RECIPE):
    steps = [('contrasts', lambda: prepare_contrasts(root)),
             ('reliability', lambda: prepare_reliability(root)),
             ('flipi2', lambda: prepare_flipi2(root, original_recipe))]
    report, failed = _each([(n, s) for n, s in steps if n in only])
    write_json(root/'exports'/NAME/'preparation.json', report)
    print(json.dumps(report, indent=2, default=str))
    if failed:
        raise SystemExit(f'Not ready: {failed}')
    return report


def run(root, only=COMPONENTS, original_recipe=ORIGINAL_RECIPE, min_bin_count=5):
    # Quick aggregates first; the paired bootstrap last.
    steps = [('reliability', lambda: export_reliability(root, min_bin_count=min_bin_count)),
             ('flipi2', lambda: run_flipi2(root, original_recipe)),
             ('contrasts', lambda: run_contrasts(root))]
    report, failed = _each([(n, s) for n, s in steps if n in only])
    print(json.dumps(report, indent=2, default=str))
    if failed:
        raise SystemExit(f'Failed: {failed}')
    return report


def status(root):
    directory = root/'analyses'/NAME
    exports = root/'exports'/NAME
    def manifest(path):
        try:
            return json.loads(Path(path).read_text()).get('status')
        except (OSError, ValueError):
            return 'absent'
    state = dict(
        contrasts=('complete' if (directory/'results/analysis_manifest.json').is_file() else
                   'prepared' if (directory/'analysis.yaml').is_file() else 'not_prepared'),
        contrast_logs=str(directory/'logs'),
        reliability=manifest(exports/'reliability/manifest.json'),
        flipi2=manifest(exports/'flipi2_treatment_failure/manifest.json'),
        package=str(root/f'download_{NAME}.zip') if (root/f'download_{NAME}.zip').is_file() else 'absent')
    return state


def _header(path):
    import gzip
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', newline='') as handle:
        return {c.lower().strip() for c in next(csv.reader(handle), [])}


def package(root):
    from opera.evaluation.aggregate_export_files import aggregate_export_paths
    from opera.run.cutoff_recovery_results import AGGREGATES
    from scripts.audit_paper_download_archives import audit_archive
    directory = root/'analyses'/NAME
    exports = root/'exports'/NAME
    files, missing = {}, []
    results = directory/'results'
    if (results/'analysis_manifest.json').is_file():
        for path in aggregate_export_paths(results, AGGREGATES):
            files[f'{NAME}/{path.name}'] = path
        files[f'{NAME}/preparation.yaml'] = directory/'preparation.yaml'
    else:
        missing.append('contrasts')
    for component, names in (('reliability', ['calibration.csv.gz', 'manifest.json']),
                             ('flipi2_treatment_failure', ['clinical_discrimination_flipi2_treatment_failure.csv',
                              'reproduction_check.json', 'flipi2_treatment_failure_spec.yaml', 'manifest.json'])):
        paths = [exports/component/name for name in names]
        if all(p.is_file() for p in paths) and json.loads(paths[-1].read_text()).get('status') == 'complete':
            files.update({f'{NAME}/{component}/{p.name}': p for p in paths})
        else:
            missing.append(component)
    for member, path in files.items():
        if path.suffix in {'.csv', '.gz'} and _header(path) & PATIENT_COLUMNS:
            raise ValueError(f'Patient column in aggregate export: {path}')
    inventory = dict(status='complete' if not missing else 'complete_with_gaps', missing=missing,
                     contrasts=CONTRASTS, matched_cell_stratum=f'{MATCHED_GROUP}=yes',
                     reliability_models=list(RELIABILITY_MODELS),
                     source_sha256={member: sha(path) for member, path in files.items()})
    target = root/f'download_{NAME}.zip'
    temporary = target.with_name(f'.{target.name}.{uuid.uuid4().hex}.writing')
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for member, path in sorted(files.items()):
            if path.suffix == '.yaml':  # the download audit accepts JSON, not YAML
                archive.writestr(member[:-len('.yaml')] + '.json', json.dumps(read(path), indent=2, default=str))
            else:
                archive.write(path, member)
        archive.writestr(f'{NAME}/addons_inventory.json', json.dumps(inventory, indent=2))
    report = audit_archive(temporary)
    if not report['automated_check_passed']:
        raise ValueError(f'Archive requires disclosure review; kept at {temporary}: {report["issues"]}')
    temporary.replace(target)
    print(json.dumps(inventory, indent=2))
    print('DOWNLOAD:', target, flush=True)
    return inventory


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['prepare', 'run', 'status', 'package'])
    p.add_argument('--root', type=Path, default=Path('data/cutoff_recovery_20261121'))
    p.add_argument('--only', nargs='+', choices=COMPONENTS, default=list(COMPONENTS))
    p.add_argument('--original-recipe', type=Path, default=ORIGINAL_RECIPE,
                   help='Frozen pre-OS clinical_scores.yaml, compared when present')
    p.add_argument('--min-bin-count', type=int, default=5, help='Suppress reliability bins below this many patients')
    a = p.parse_args()
    root = a.root.resolve()
    if a.stage == 'prepare':
        prepare(root, a.only, a.original_recipe)
    elif a.stage == 'run':
        run(root, a.only, a.original_recipe, a.min_bin_count)
    elif a.stage == 'status':
        print(json.dumps(status(root), indent=2))
    else:
        package(root)


if __name__ == '__main__':
    main()
