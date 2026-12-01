"""Aggregate pretraining scale and approximate compute for the paper (CPU only, aggregates only).

Reads, never writes, the corrected encoders and fits:
  - encoders: optimiser steps, epochs, patients and tokens seen (buffers persisted in each
    checkpoint), vocabulary size and wall-clock time from file modification times;
  - fine-tuning: number of completed fits and summed wall-clock hours per top-level folder.
Wall-clock times are approximate (resumed or queued runs are measured start-to-finish) and
each fit used one GPU, so summed fit hours approximate GPU-hours.

Usage: python scripts/report_training_scale.py [--root data/cutoff_recovery_20261121]
       [--national-root data/paper_256_v3_national_20261111] [--output logs/training_scale.json]
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import yaml


def load_checkpoint(path):
    import torch
    return torch.load(path, map_location='cpu', mmap=True, weights_only=False)


def buffer(state, suffix):
    values = [int(v.item()) for k, v in state.items() if k.endswith(suffix) and v.numel() == 1]
    return values[0] if values else None


def vocabulary_size(state):
    sizes = [tuple(v.shape) for k, v in state.items()
             if v.ndim == 2 and ('embedding' in k.lower() or 'embed' in k.lower()) and 'code' in k.lower()]
    return max((s[0] for s in sizes), default=None)


def earliest_mtime(directory):
    times = [p.stat().st_mtime for p in directory.rglob('*') if p.is_file()]
    return min(times) if times else None


def describe_checkpoint(path, start):
    data = load_checkpoint(path)
    state = data.get('state_dict', {})
    epochs = data.get('epoch')
    result = dict(
        checkpoint=path.name,
        epochs_completed=None if epochs is None else int(epochs) + 1,
        optimizer_steps=data.get('global_step'),
        patients_seen=buffer(state, 'training_examples_seen'),
        tokens_seen=buffer(state, 'training_tokens_seen'),
        vocabulary_size=vocabulary_size(state),
        parameters=sum(int(v.numel()) for v in state.values() if hasattr(v, 'numel') and v.dtype.is_floating_point),
        wall_clock_hours=None if start is None else round((path.stat().st_mtime - start) / 3600, 1),
    )
    if result['tokens_seen'] and result['epochs_completed']:
        result['tokens_per_epoch'] = result['tokens_seen'] // result['epochs_completed']
    if result['patients_seen'] and result['epochs_completed']:
        result['patients_per_epoch'] = result['patients_seen'] // result['epochs_completed']
    del data
    return result


def encoder_report(name, version_dir):
    version_dir = Path(version_dir)
    if not version_dir.is_dir():
        return dict(encoder=name, status='missing', path=str(version_dir))
    start = earliest_mtime(version_dir)
    checkpoints = sorted(version_dir.glob('epoch_*.ckpt')) or sorted(version_dir.glob('last.ckpt'))
    sidecar = version_dir / 'checkpoint_metadata.json'
    extra = json.loads(sidecar.read_text()).get('extra') if sidecar.is_file() else None
    return dict(encoder=name, status='found', path=str(version_dir), sidecar_extra=extra,
                checkpoints=[describe_checkpoint(p, start) for p in checkpoints])


def national_version_dir(root):
    config = Path(root) / 'adapted/config.yaml'
    if not config.is_file():
        return None
    checkpoint = Path(yaml.safe_load(config.read_text())['paths'].get('initialization_ckpt') or '')
    return checkpoint.parent if checkpoint.name else None


def finetune_report(base):
    groups = defaultdict(list)
    base = Path(base)
    for marker in base.rglob('training_complete.json'):
        run = marker.parent
        start = earliest_mtime(run)
        if start is None:
            continue
        hours = (marker.stat().st_mtime - start) / 3600
        group = marker.relative_to(base).parts[0]
        groups[group].append(hours)
    return {group: dict(fits=len(h), total_hours=round(sum(h), 1),
                        median_hours=round(statistics.median(h), 2), max_hours=round(max(h), 1))
            for group, h in sorted(groups.items())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('data/cutoff_recovery_20261121'))
    p.add_argument('--national-root', type=Path, default=Path('data/paper_256_v3_national_20261111'))
    p.add_argument('--output', type=Path, default=Path('logs/training_scale.json'))
    a = p.parse_args()
    national = national_version_dir(a.root)
    report = dict(
        note='Aggregates only. Wall-clock hours from file modification times; one GPU per fit.',
        encoders=[encoder_report('cohort', a.root / 'cohort/pretraining/version_0'),
                  encoder_report('adapted', a.root / 'adapted/pretraining/version_0'),
                  encoder_report('national', national) if national else
                  dict(encoder='national', status='initialization_ckpt not found in adapted/config.yaml')],
        finetuning=dict(recovery=finetune_report(a.root),
                        national=finetune_report(a.national_root) if a.national_root.is_dir() else 'missing'),
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f'REPORT: {a.output}')


if __name__ == '__main__':
    main()
