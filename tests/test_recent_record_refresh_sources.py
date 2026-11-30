import json
import pytest
from opera.run.refresh_recent_record_gaps import saved_full_source


def test_heldout_requires_final_model_receipt(tmp_path):
    receipt = tmp_path / 'interpretation_manifest.json'
    receipt.write_text(json.dumps({'fit': {'model': 'R_EA', 'split': 'held_out'}}))
    assert saved_full_source(tmp_path, 'held_out') == tmp_path / 'input_restrictions/full'
    receipt.write_text(json.dumps({'fit': {'model': 'J_EA', 'split': 'held_out'}}))
    with pytest.raises(ValueError, match='R_EA'):
        saved_full_source(tmp_path, 'held_out')


def test_tuning_source_is_preserved(tmp_path):
    (tmp_path / 'completion.json').write_text(json.dumps({'inputs': {'fit': {'predictions': '/saved/tuning'}}}))
    assert saved_full_source(tmp_path, 'tuning') == '/saved/tuning'
