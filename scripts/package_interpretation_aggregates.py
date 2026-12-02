"""Export completed interpretation aggregates for local rendering; no patient caches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from audit_paper_download_archives import audit_archive, IDENTIFIERS

SUMMARY = (
    'attribution_variance_sources.csv', 'attribution_variance_windows.csv',
    'attribution_concepts.csv', 'attribution_outcome_similarity.csv',
)
RESTRICTIONS = ('input_restriction_summary.csv', 'input_restriction_auc.csv')
OPTIONAL = (
    'attribution_quality.csv', 'attribution_concept_coverage.csv',
    'attribution_lab_response.csv', 'attribution_top_concepts.csv',
    'attribution_faithfulness.csv', 'attribution_sanity.csv',
    'attribution_numbers.json', 'summary_manifest.json',
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(root, summary_dir=None, zip_name='download_interpretation_aggregates.zip'):
    workspace = root / 'final_interpretation'
    manifest = json.loads((workspace / 'interpretation_manifest.json').read_text())
    for step in ('ig', 'summary', 'restrictions'):
        if manifest.get('steps', {}).get(step, {}).get('status') != 'complete':
            raise ValueError(f'{step} is not recorded complete; refusing final aggregate export')
    summary = Path(summary_dir).resolve() if summary_dir else workspace / 'attributions/summary_365d'
    if summary_dir:
        receipt = json.loads((summary / 'summary_manifest.json').read_text())
        if receipt.get('attribution_run_sha256') != sha(workspace / 'attributions/attribution_run.json'):
            raise ValueError('Derivative summary belongs to a different attribution run')
        if receipt.get('horizon_days') != 365 or receipt.get('split') != 'held_out':
            raise ValueError('Derivative summary must be held-out at 365 days')
    restrictions = workspace / 'input_restrictions'
    files = {f'summary/{name}': summary / name for name in SUMMARY}
    files.update({f'restrictions/{name}': restrictions / name for name in RESTRICTIONS})
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    for name in OPTIONAL:
        if (summary / name).is_file():
            files[f'summary/{name}'] = summary / name
    # Only the explicit aggregate allowlist above is considered.
    for path in files.values():
        if path.suffix == '.csv':
            with path.open(newline='') as handle:
                columns = {c.strip().lower() for c in next(csv.reader(handle), [])}
            if columns & IDENTIFIERS:
                raise ValueError(f'Identifier column in aggregate: {path.name}')
    repo = Path(__file__).resolve().parents[1]
    recipe = (repo / 'opera/configs/attribution_figures.example.yaml').read_text()
    recipe = recipe.replace('${OPERA_PAPER_ATTRIBUTION_SUMMARY_DIR}', 'summary')
    recipe = recipe.replace('${OPERA_PAPER_INPUT_RESTRICTION_DIR}', 'restrictions')
    # Synthetic illustrations are already in the local checkout; no timeline CSVs
    # are exported. Resolve these two paths when rendering locally.
    for name in ('risk', 'logodds'):
        basename = f'synthetic_patient_episodes_{name}.csv'
        recipe = recipe.replace(f'../../paper/figures/{basename}',
                                '${OPERA_SYNTHETIC_ILLUSTRATIONS}/' + basename)
    destination = root / 'exports/interpretation_aggregates'
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / zip_name
    temporary = destination / zip_name.replace('.zip', '.writing.zip')
    provenance = {
        'status': 'aggregates_complete_render_pending',
        'model': manifest['fit']['model'],
        'split': manifest['fit']['split'],
        'checkpoint_sha256': manifest['fit']['checkpoint_sha256'],
        'config_sha256': manifest['fit']['config_sha256'],
        'completed_steps': ['ig', 'summary', 'restrictions'],
        'summary_directory_name': summary.name,
        'server_render_status': manifest.get('steps', {}).get('figures', {}).get('status'),
        'source_sha256': {name: sha(path) for name, path in files.items()},
        'illustrations': 'Synthetic examples from the repository, not real patient timelines',
    }
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, name)
        archive.writestr('attribution_figures.recipe.txt', recipe)
        archive.writestr('export_manifest.json', json.dumps(provenance, indent=2))
    audit = audit_archive(temporary)
    (destination / 'archive_audit.json').write_text(json.dumps(audit, indent=2))
    if not audit['automated_check_passed']:
        temporary.unlink()
        raise ValueError('Archive audit failed; inspect archive_audit.json on the server')
    temporary.replace(target)
    print(f'DOWNLOAD: {target}')
    print('IG, summary and restrictions complete; local rendering is separate.')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/cutoff_recovery_20261121'))
    parser.add_argument('--summary-dir', type=Path, help='Completed derivative summary; original IG stays unchanged')
    parser.add_argument('--zip-name', default='download_interpretation_aggregates.zip',
                        help='Archive name (a derivative summary should not overwrite the main download)')
    args = parser.parse_args()
    package(args.root, args.summary_dir, args.zip_name)
