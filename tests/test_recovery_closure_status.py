"""Receipt collection does not need the training/plotting environment."""
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
from scripts.collect_paper_closure_status import collect_recovery


class RecoveryClosureStatusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_missing_release_is_not_complete(self):
        report = collect_recovery(self.root)
        self.assertFalse(report['test_fitted_maps']['ready'])
        self.assertEqual(report['interpretation']['status'], 'absent')
        self.assertFalse(report['downloads'][0]['directory_readable'])

    def test_old_complete_receipt_does_not_certify_new_maps(self):
        story = self.root/'exports/story'
        story.mkdir(parents=True)
        (story/'story_status.json').write_text(json.dumps({'embeddings': {'status': 'complete'}}))
        (self.root/'pipeline_status.json').write_text(json.dumps({'overall': {'status': 'complete'}}))
        report = collect_recovery(self.root)
        self.assertEqual(report['pipeline']['overall']['status'], 'complete')
        self.assertFalse(report['test_fitted_maps']['ready'])

    def test_new_complete_grids_and_partial_numerical_results_are_distinguished(self):
        version = 'held_out_descriptive_v1'
        story = self.root/'exports'/f'story_{version}'
        tables = story/'ready/tables'
        tables.mkdir(parents=True)
        receipt = {'status': 'complete', 'projection_version': version}
        for family in ('joint', 'opera'):
            receipt[family] = {'patients': 6446, 'projection_fit_split': 'held_out'}
            (tables/f'embedding_grids_{family}.csv.gz').touch()
            (tables/f'embedding_grids_{family}_meta.csv').touch()
        (story/'story_status.json').write_text(json.dumps({'embeddings': receipt}))
        progress = self.root/'analyses/core_damage/results.progress'
        progress.mkdir(parents=True)
        (progress/'effect_summaries.csv').write_text('gain\n0.01\n')
        with ZipFile(self.root/'download_cutoff_recovery.zip', 'w') as z:
            z.writestr(f'exports/story_{version}/download_story.zip', b'aggregate')
        report = collect_recovery(self.root)
        self.assertTrue(report['test_fitted_maps']['ready'])
        self.assertFalse(report['analyses']['core_damage']['final_manifest_present'])
        self.assertFalse(report['analyses']['core_damage']['tables']['effect_summaries.csv']['final'])
        self.assertTrue(report['downloads'][0]['contains_test_fitted_maps'])

    def test_partial_archive_and_unreadable_receipt_are_not_available(self):
        (self.root/'download_cutoff_recovery.zip').write_bytes(b'partial archive')
        (self.root/'pipeline_status.json').write_text('{')
        report = collect_recovery(self.root)
        self.assertFalse(report['downloads'][0]['directory_readable'])
        self.assertEqual(report['pipeline'], {})

    def test_ig_progress_counts_cached_patients_and_estimates_remaining_time(self):
        from scripts.collect_paper_closure_status import ig_cache_progress
        directory = self.root/'ig'
        for i, seconds in enumerate([30, 60, 90]):
            path = directory/'patient_cache_INTERNAL'/f'patient-{i:06d}'
            path.mkdir(parents=True)
            (path/'complete.json').write_text(json.dumps({'wall_seconds': seconds,
                                                        'meta': {'subject_id': 'must-not-export'}}))
        report = ig_cache_progress(directory, planned_patients=9)
        self.assertEqual(report['cached_patient_receipts'], 3)
        self.assertEqual(report['remaining_patients'], 6)
        self.assertEqual(report['mean_seconds_per_patient'], 60)
        self.assertAlmostEqual(report['remaining_hours_at_observed_mean'], .1)
        self.assertNotIn('must-not-export', json.dumps(report))
        self.assertFalse(report['checkpoint_identity_verified'])

    def test_saved_ig_plan_overrides_assumed_plan(self):
        from scripts.collect_paper_closure_status import ig_cache_progress
        (self.root/'attribution_run.json').write_text(json.dumps({'planned_patients': 2000}))
        self.assertEqual(ig_cache_progress(self.root, planned_patients=6446)['planned_patients'], 2000)


if __name__ == '__main__':
    unittest.main()
