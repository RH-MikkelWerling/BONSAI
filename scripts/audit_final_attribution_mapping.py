"""Audit concept matches against the selected final model vocabulary; never signs off."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('data/cutoff_recovery_20261121'))
    p.add_argument('--numeric-metadata', type=Path)
    a = p.parse_args()
    workspace = a.root.resolve() / 'final_interpretation'
    fit = json.loads((workspace / 'interpretation_manifest.json').read_text())['fit']
    config_path = Path(fit['config'])
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != fit['config_sha256']:
        raise ValueError('Selected model config hash differs')
    config = yaml.safe_load(config_path.read_text())
    vocabulary = Path(config['paths']['vocabulary'])
    if not vocabulary.is_file():
        raise FileNotFoundError(vocabulary)
    output = a.root.resolve() / 'exports/concept_mapping_audit_20261128'
    command = [sys.executable, '-u', '-m', 'opera.run.audit_vocabulary',
               '--vocabulary', str(vocabulary), '--config', str(workspace / 'attribution.yaml'),
               '--attribution-summary', str(workspace / 'attributions/summary_365d'),
               '--output-dir', str(output)]
    if a.numeric_metadata:
        command += ['--numeric-metadata', str(a.numeric_metadata.resolve())]
    subprocess.run(command, check=True)
    print(f'Audit written: {output}; no settings changed or review asserted.')


if __name__ == '__main__':
    main()
