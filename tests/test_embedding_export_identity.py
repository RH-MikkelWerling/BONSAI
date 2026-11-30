"""Verify recovery config aliases without weakening checkpoint/split checks."""
import json
from pathlib import Path
import tempfile
import unittest
from opera.run.finish_figure_inputs import sha, verify_exports


class EmbeddingIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        canonical = self.root/'queue/configs'
        canonical.mkdir(parents=True)
        self.evaluated = canonical/'job_hash.yaml'
        self.evaluated.write_text('model: frozen\n')
        alias = self.root/'adapted_fits/configs/R.yaml'
        alias.parent.mkdir(parents=True)
        alias.write_bytes(self.evaluated.read_bytes())
        checkpoint = self.root/'neural_runs/EA/seed42/selected/best.ckpt'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'selected checkpoint')
        self.fit = dict(config=alias, checkpoint=checkpoint, checkpoint_sha256=sha(checkpoint),
                        row=dict(run_directory='EA/seed42/selected', config_sha256=sha(alias)))
        for split in ('tuning', 'held_out'):
            directory = self.root/'predictions'/self.fit['row']['run_directory']/split
            directory.mkdir(parents=True)
            prediction = directory/'direct_cr_predictions.parquet'
            prediction.write_bytes(b'saved predictions')
            (directory/'patient_embeddings.npz').write_bytes(b'saved embeddings')
            marker = dict(inputs=dict(checkpoint_sha256=sha(checkpoint), config_sha256=sha(alias), split=split),
                          prediction_sha256=sha(prediction), command=['python', '-m', 'opera.run.evaluate_direct_competing_risk',
                          '--config-dir', str(canonical), '--config-name', self.evaluated.stem])
            (directory/'evaluation_complete.json').write_text(json.dumps(marker))
            (directory/'patient_embeddings.metadata.json').write_text(json.dumps(dict(
                checkpoint=str(checkpoint), split=split, config_name=self.evaluated.stem)))

    def tuning_file(self, name):
        return self.root/'predictions'/self.fit['row']['run_directory']/'tuning'/name

    def change_meta(self, **changes):
        path = self.tuning_file('patient_embeddings.metadata.json')
        data = json.loads(path.read_text()); data.update(changes)
        path.write_text(json.dumps(data))

    def test_different_config_filename_with_identical_frozen_bytes_is_valid(self):
        result = verify_exports(self.root, self.fit)
        self.assertEqual(set(result), {'tuning', 'held_out'})
        self.assertTrue(result['tuning']['embedding_sha256'])

    def test_changed_evaluated_config_is_rejected(self):
        self.evaluated.write_text('model: different\n')
        with self.assertRaisesRegex(ValueError, 'config bytes differ'):
            verify_exports(self.root, self.fit)

    def test_wrong_checkpoint_still_rejected(self):
        self.change_meta(checkpoint=str(self.root/'wrong.ckpt'))
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            verify_exports(self.root, self.fit)

    def test_wrong_split_still_rejected(self):
        self.change_meta(split='held_out')
        with self.assertRaisesRegex(ValueError, 'split'):
            verify_exports(self.root, self.fit)

    def test_metadata_must_match_name_actually_evaluated(self):
        self.change_meta(config_name='R')
        with self.assertRaisesRegex(ValueError, 'config_name'):
            verify_exports(self.root, self.fit)

    def test_alias_not_accepted_without_evaluation_command_evidence(self):
        path = self.tuning_file('evaluation_complete.json')
        marker = json.loads(path.read_text()); del marker['command']
        path.write_text(json.dumps(marker))
        with self.assertRaisesRegex(ValueError, 'config_name'):
            verify_exports(self.root, self.fit)


if __name__ == '__main__':
    unittest.main()
