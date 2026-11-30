import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

spec = importlib.util.spec_from_file_location('collect_control_followup',
    Path(__file__).resolve().parents[1] / 'scripts/collect_control_followup_20261117.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_followup_packages_aggregates_and_rejects_patient_fields(tmp_path):
    root = tmp_path / 'repo'
    memo = root / 'data/memorization/hidden256_epoch010'
    memo.mkdir(parents=True)
    (memo / 'memorization_summary.csv').write_text('prompt_events,mean\n16,0.1\n')
    (memo / 'memorization_excess.csv').write_text('subject_id,score\n123,0.2\n')
    (memo / 'run.json').write_text(json.dumps({'checkpoint': '/models/epoch010.ckpt', 'count': 2}))
    (memo / 'best.ckpt').write_bytes(b'Never read or export this')
    target = tmp_path / 'followup.zip'
    result = module.collect(root, target)
    with ZipFile(target) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert any(n.endswith('memorization_summary.csv') for n in names)
        assert not any(n.endswith('memorization_excess.csv') or n.endswith('.ckpt') for n in names)
        assert json.loads(archive.read('control_followup_manifest.json')) == result
    assert result['missing']
    assert result['excluded'][0]['reason'] == 'Patient-level CSV columns'
    with pytest.raises(FileExistsError):
        module.collect(root, target)


def test_nested_identifier_lists_are_not_metadata():
    with pytest.raises(ValueError, match='Identifier'):
        module.check_keys({'training': {'subject_ids': [1, 2]}})
