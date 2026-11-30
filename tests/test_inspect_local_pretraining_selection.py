import importlib.util
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location('inspect_local_selection',
    Path(__file__).resolve().parents[1] / 'scripts/inspect_local_pretraining_selection.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_checkpoint_export_contains_scalars_and_digest_not_weights(tmp_path):
    checkpoint = tmp_path / 'best.ckpt'
    torch.save({'epoch': 19, 'global_step': 200, 'state_dict': {'weights': torch.ones(4)}}, checkpoint)
    result = module.checkpoint_scalars(checkpoint)
    assert result['epoch_zero_based'] == 19
    assert result['global_step'] == 200
    assert len(result['sha256']) == 64
    assert 'state_dict' not in result
