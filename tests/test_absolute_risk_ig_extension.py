import copy
import json
from pathlib import Path
import tempfile
import unittest

from opera.run.absolute_risk_ig_extension import prepare, select_risk_columns, verify_source_identity
from opera.run.interpretation_worker import digest, write_json


class AbsoluteRiskExtensionTests(unittest.TestCase):
    def test_only_missing_risk_columns_are_retained_with_correct_names(self):
        columns = [('logit', 'a', 365), ('logit', 'b', 365),
                   ('risk', 'a', 365), ('risk', 'b', 365)]
        alias = columns
        select_risk_columns(columns, ['a'])
        self.assertIs(alias, columns)
        self.assertEqual(columns, [('risk', 'b', 365)])

    def test_empty_extension_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'No additional'):
            select_risk_columns([('risk', 'a', 365)], ['a'])

    def test_prepare_reuses_baseline_without_touching_source_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / 'source', Path(tmp) / 'extension'
            source.mkdir()
            (source / 'baseline_INTERNAL.pt').write_bytes(b'training reference')
            (source / 'baseline_sha256.txt').write_text(digest(source / 'baseline_INTERNAL.pt'))
            write_json(source / 'attribution_run.json', {'planned_patients': 6446})
            write_json(source / 'attribution_intent.json', {'settings': {
                'outcomes': 'all', 'check_outcomes': 'a,b'}})
            before = digest(source / 'attribution_intent.json')
            binding, _ = prepare(source, out)
            self.assertEqual(binding['existing_risk_outcomes'], ['a', 'b'])
            self.assertEqual((out / 'baseline_INTERNAL.pt').read_bytes(), b'training reference')
            self.assertFalse((out / 'patient_cache_INTERNAL').exists())
            self.assertEqual(prepare(source, out)[0], binding)
            self.assertEqual(digest(source / 'attribution_intent.json'), before)

    def test_source_identity_allows_checks_to_be_disabled_only(self):
        original = dict(torch_version='same', checkpoint_sha256='same', config={},
                        data_sha256={}, vocabulary_sha256='same',
                        implementation_sha256={'engine.py': 'same'},
                        settings={'steps': 8, 'check_outcomes': 'a', 'sanity_patients': 100})
        new = copy.deepcopy(original)
        new['settings'].update(check_outcomes='all', sanity_patients=0)
        verify_source_identity(new, original)
        new['settings']['steps'] = 32
        with self.assertRaisesRegex(ValueError, 'settings'):
            verify_source_identity(new, original)

    def test_model_and_implementation_drift_rejected(self):
        original = dict(torch_version='same', checkpoint_sha256='same', config={},
                        data_sha256={}, vocabulary_sha256='same',
                        implementation_sha256={'engine.py': 'same'}, settings={})
        for key in ('checkpoint_sha256', 'data_sha256', 'config'):
            new = copy.deepcopy(original)
            new[key] = 'changed'
            with self.assertRaises(ValueError):
                verify_source_identity(new, original)
        new = copy.deepcopy(original)
        new['implementation_sha256']['engine.py'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'implementation'):
            verify_source_identity(new, original)


if __name__ == '__main__':
    unittest.main()
