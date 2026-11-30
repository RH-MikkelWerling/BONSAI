"""Scientific-display checks, runnable with unittest or pytest."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from opera.run.build_paper_embedding_tables import (
    embedding_comparison, fit_projection, project,
)
from opera.run.export_opera_correction_arrows import project_parts


def frame(n=60):
    rng = np.random.default_rng(7)
    return pd.DataFrame(dict(subject_id=[f'p{i:03d}' for i in range(n)],
                             split='held_out', embedding=list(rng.normal(size=(n, 8)))))


class DescriptiveProjectionTests(unittest.TestCase):
    def test_held_out_only_and_original_fitted_coordinates(self):
        data = frame()
        projection, shown = fit_projection(data, method='pca')
        result = project(data, method='pca')
        self.assertEqual(len(result), len(data))
        np.testing.assert_allclose(result[['x', 'y']], projection.fitted_coordinates(result.subject_id))
        np.testing.assert_allclose(projection.scaler.mean_, np.stack(data.embedding).mean(axis=0))
        self.assertEqual(set(shown.subject_id), set(data.subject_id))

    def test_tuning_patients_and_their_values_do_not_shape_test_map(self):
        data = frame()
        tuning = frame(25).assign(subject_id=lambda d: 't' + d.subject_id, split='tuning')
        tuning['embedding'] = [np.full(8, 1e9) for _ in range(len(tuning))]
        expected = project(data, method='pca').set_index('subject_id')
        actual = project(pd.concat([tuning, data]).sample(frac=1, random_state=3), method='pca').set_index('subject_id')
        pd.testing.assert_frame_equal(expected, actual)

    def test_tuning_only_requires_explicit_rehearsal(self):
        data = frame(200).assign(split='tuning')
        with self.assertRaisesRegex(ValueError, 'held-out'):
            project(data, method='pca')
        rehearsal = project(data, method='pca', rehearse=True)
        self.assertTrue(60 < len(rehearsal) < 140)
        with self.assertRaisesRegex(ValueError, 'tuning-only'):
            project(frame(), method='pca', rehearse=True)

    def test_common_patients_are_matched_before_fitting(self):
        data = frame(60)
        metadata = pd.DataFrame(dict(subject_id=data.subject_id, cohort_grouped='CLL_SLL',
                                     age_at_index=60, history_event_count=100))
        with tempfile.TemporaryDirectory() as tmp:
            stages = {}
            for label, subset in [('a', data), ('b', data.iloc[10:])]:
                path = Path(tmp)/f'{label}.npz'
                np.savez(path, subject_ids=subset.subject_id.to_numpy(dtype=str),
                         splits=subset.split.to_numpy(dtype=str), embeddings=np.stack(subset.embedding))
                stages[label] = path
            # No unmatched stage-a patients may enter its PCA/scaler fit.
            result, coordinates = embedding_comparison(stages, metadata, method='pca', patient_ids=data.subject_id.iloc[20:])
        self.assertEqual(result.patient_id.nunique(), 40)
        np.testing.assert_allclose(coordinates['a'][['x', 'y']], coordinates['b'][['x', 'y']])
        expected = project(data.iloc[20:], method='pca')
        np.testing.assert_allclose(coordinates['a'][['x', 'y']], expected[['x', 'y']])

    def test_invalid_vectors_and_too_few_patients_fail(self):
        with self.assertRaisesRegex(ValueError, 'three'):
            fit_projection(frame(2), method='pca')
        data = frame()
        data.at[0, 'embedding'] = np.full(8, np.nan)
        with self.assertRaisesRegex(ValueError, 'finite'):
            fit_projection(data, method='pca')

    def test_umap_uses_its_fitted_embedding_for_display(self):
        try:
            import umap  # noqa: F401
        except ImportError:
            self.skipTest('UMAP not installed')
        data = frame()
        projection, shown = fit_projection(data)
        self.assertEqual(projection.method, 'umap')
        np.testing.assert_array_equal(projection.fitted_coordinates(shown.subject_id), projection.reducer.embedding_)
        # Display must not call the new-point transform for original fitted patients.
        with patch('opera.run.build_paper_embedding_tables.MapProjection.transform', side_effect=AssertionError('fit anchors transformed')):
            result = project(data)
        np.testing.assert_allclose(result[['x', 'y']], projection.coordinates)

    def test_zero_reading_and_corrections_have_zero_projected_shift(self):
        shared = np.arange(12, dtype=float).reshape(4, 3)
        anchors = np.arange(8, dtype=float).reshape(4, 2)
        parts = dict(shared=shared, read=shared[:, None, :].copy(), final=shared[:, None, :].copy())
        class ShiftedTransform:
            def transform(self, values):
                return values[:, :2] + 100  # transforms differ from fitted anchors
        before, after = project_parts(ShiftedTransform(), parts, ['outcome'], shared_coordinates=anchors)
        np.testing.assert_array_equal(before, anchors)
        for start, end in after.values():
            np.testing.assert_array_equal(start, end)
        np.testing.assert_array_equal(after[('outcome', 'total')][1], anchors)


class ProjectionExportVersionTests(unittest.TestCase):
    def test_bundle_includes_new_projection_exports_but_not_legacy_maps(self):
        from opera.run.cutoff_recovery_results import package
        from opera.run.build_paper_embedding_tables import PROJECTION_VERSION
        from zipfile import ZipFile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'analyses').mkdir()
            for folder in ['story', f'story_{PROJECTION_VERSION}',
                           'outcome_grids_joint', f'outcome_grids_joint_{PROJECTION_VERSION}',
                           'model_exports', f'model_exports_{PROJECTION_VERSION}']:
                directory = root/'exports'/folder
                directory.mkdir(parents=True)
                name = ('download_story.zip' if folder.startswith('story') else
                        'download_outcome_grids_joint.zip' if folder.startswith('outcome') else
                        'download_model_exports.zip')
                with ZipFile(directory/name, 'w') as z:
                    z.writestr('aggregate.csv', 'count\n30\n')
            package(root)
            with ZipFile(root/'download_cutoff_recovery.zip') as z:
                names = z.namelist()
            self.assertEqual(len(names), 3)
            self.assertTrue(all(PROJECTION_VERSION in name for name in names))

    def test_model_export_status_records_projection_version(self):
        import json
        from opera.run import cutoff_recovery_model_exports as exporter
        from opera.run.build_paper_embedding_tables import PROJECTION_VERSION
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root/'exports'/f'model_exports_{PROJECTION_VERSION}'
            arrows = directory/'correction_arrows'
            arrows.mkdir(parents=True)
            for name in ['correction_arrows.csv', 'correction_arrow_density.csv']:
                (arrows/name).write_text('count\n30\n')
            (arrows/'correction_arrows.json').write_text('{}')
            (directory/'figures').mkdir()
            (directory/'figures/figure_manifest.json').write_text('{}')
            private = directory/'private'
            private.mkdir()
            with patch.object(exporter, 'final_fit', return_value=dict(checkpoint_sha256='checkpoint')), \
                 patch.object(exporter, 'map_config', return_value=(private, None, {}, None)), \
                 patch.object(exporter.subprocess, 'run', side_effect=AssertionError('cached work recomputed')):
                exporter.run(root)
            status = json.loads((directory/'status.json').read_text())
            self.assertEqual(status['projection_version'], PROJECTION_VERSION)
            self.assertTrue(Path(status['archive']).is_file())


if __name__ == '__main__':
    unittest.main()
