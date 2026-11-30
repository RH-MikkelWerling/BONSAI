import pandas as pd
import pytest

from opera.run.finish_story_inputs import _stage_predictions, index_risk_group


def test_stage_predictions_selects_survival_and_preserves_patient_alignment(tmp_path):
    held = tmp_path / 'held_out'
    held.mkdir()
    pd.DataFrame({'subject_id': [2, 1, 1], 'outcome': ['overall_survival', 'overall_survival', 'other'],
                  'cif_365d': [.2, .1, .9]}).to_parquet(held / 'direct_cr_predictions.parquet')
    predicted, source = _stage_predictions(held / 'patient_embeddings.npz')
    assert predicted.to_dict() == {'2': .2, '1': .1}
    assert source == str(held / 'direct_cr_predictions.parquet')


def test_stage_predictions_rejects_conflicting_duplicates(tmp_path):
    pd.DataFrame({'subject_id': [1, 1], 'outcome': ['overall_survival'] * 2,
                  'cif_365d': [.1, .8]}).to_parquet(tmp_path / 'direct_cr_predictions.parquet')
    with pytest.raises(ValueError, match='Conflicting'):
        _stage_predictions(tmp_path / 'patient_embeddings.npz')


def test_stage_predictions_rejects_nonprobabilities(tmp_path):
    pd.DataFrame({'subject_id': [1], 'outcome': ['overall_survival'],
                  'cif_365d': [float('nan')]}).to_parquet(tmp_path / 'direct_cr_predictions.parquet')
    with pytest.raises(ValueError, match='Invalid'):
        _stage_predictions(tmp_path / 'patient_embeddings.npz')


def test_index_row_prefers_table1_categories():
    metadata = pd.DataFrame({'subject_id': ['1', '2'], 'risk_category': ['High', 'Not recorded'],
                             'IPI': ['low', 'high']})
    result = index_risk_group(metadata)
    assert result['1'] == 'High'
    assert pd.isna(result['2'])


def test_index_row_fallback_uses_disease_specific_recorded_category_and_dlbcl_nccn():
    metadata = pd.DataFrame({'subject_id': ['1', '2'], 'IPI': ['low', 'very high'],
                             'nccn_ipi_group': ['high', 'low'], 'cohort_fine': ['DLBCL', 'CLL']})
    result = index_risk_group(metadata)
    assert result.to_dict() == {'1': 'High', '2': 'High'}


def test_map_grids_accepts_nullable_index_groups_without_dropping_patients():
    import numpy as np
    from opera.visualization.encoder_embedding_comparison import map_grids
    rng = np.random.default_rng(9)
    n = 90
    coords = pd.DataFrame({'patient_id': [str(i) for i in range(n)],
                           'model': ['Joint'] * n, 'disease': ['CLL'] * n,
                           'x': rng.normal(size=n), 'y': rng.normal(size=n),
                           'predicted': np.linspace(.1, .4, n),
                           'ipi_group': pd.array(['Low', 'High', pd.NA] * 30, dtype='string')})
    survival = pd.DataFrame({'patient_id': coords.patient_id,
                             'time_days': np.where(np.arange(n) % 3 == 0, 100., 500.),
                             'event': (np.arange(n) % 3 == 0).astype(int)})
    cells, meta = map_grids(coords, survival, grid=20, min_count=1, min_support=1,
                            bandwidth=.1)
    assert meta.patients.iloc[0] == n
    assert {'count', 'disease', 'ipi', 'mortality', 'predicted'} <= set(cells.layer)
    reference = coords.copy()
    reference['ipi_group'] = reference.ipi_group.astype(object).where(reference.ipi_group.notna(), None)
    expected, expected_meta = map_grids(reference, survival, grid=20, min_count=1,
                                       min_support=1, bandwidth=.1)
    pd.testing.assert_frame_equal(cells, expected)
    pd.testing.assert_frame_equal(meta, expected_meta)
