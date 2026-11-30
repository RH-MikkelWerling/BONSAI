import numpy as np
import pandas as pd
import pytest
from opera.run.export_outcome_embedding_grids import outcome_grids


def inputs():
    rng = np.random.default_rng(8)
    n = 180
    c = pd.DataFrame({'patient_id': [str(i) for i in range(n)], 'model': 'Adapted OPERA',
                      'x': rng.normal(size=n), 'y': rng.normal(size=n), 'disease': 'CLL',
                      'ipi_group': pd.array(['Low', pd.NA, 'High'] * 60, dtype='string')})
    p = pd.DataFrame({'subject_id': c.patient_id, 'cif_365d': np.linspace(.1, .5, n),
                      'time_days': np.where(np.arange(n) % 3 == 0, 100., 600.),
                      'event': np.where(np.arange(n) % 3 == 0, 1, 0)})
    return c, p, {'grid': 30, 'x0': -4., 'x1': 4., 'y0': -4., 'y1': 4.}


def test_shared_frame_preserved_with_outcome_specific_roster_and_no_patient_export():
    c, p, frame = inputs()
    a, am = outcome_grids(c, p, frame, bandwidth=.1)
    b, bm = outcome_grids(c, p.iloc[30:], frame, bandwidth=.1)
    for key, value in frame.items():
        assert am.iloc[0][key] == bm.iloc[0][key] == value
    assert am.patients.iloc[0] == 180 and bm.patients.iloc[0] == 150
    assert set(a.columns) == {'model', 'layer', 'key', 'ix', 'iy', 'value'}
    assert set(a.layer) == {'count', 'predicted', 'mortality'}
    assert a.ix.between(0, 29).all() and a.iy.between(0, 29).all()


def test_duplicate_and_missing_risks_fail():
    c, p, frame = inputs()
    with pytest.raises(ValueError, match='Duplicate'):
        outcome_grids(c, pd.concat([p, p.iloc[:1]]), frame)
    p.loc[0, 'cif_365d'] = np.nan
    with pytest.raises(ValueError, match='Invalid outcome risks'):
        outcome_grids(c, p, frame)


def test_renderer_reuses_encoder_map_function_with_generic_event_labels():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from opera.visualization.encoder_embedding_comparison import figure_encoder_maps_v2
    c, p, frame = inputs()
    cells, meta = outcome_grids(c, p, frame, bandwidth=.1)
    fig = figure_encoder_maps_v2(cells, meta, rows=('predicted', 'mortality'),
        row_titles={'predicted': 'Predicted risk', 'mortality': 'Observed risk'},
        risk_label='Event risk relative to the outcome average')
    texts = [t.get_text() for t in fig.texts]
    assert any('Predicted risk' in t for t in texts)
    assert not any('mortality' in t.lower() for t in texts)
    plt.close(fig)


@pytest.mark.parametrize('family,label,alias,archive_name', [
    ('opera', 'Adapted OPERA', 'R_EA', 'download_outcome_grids.zip'),
    ('joint', 'Adapted joint', 'J_EA', 'download_outcome_grids_joint.zip')])
def test_export_zip_allowlist_and_resume(tmp_path, monkeypatch, family, label, alias, archive_name):
    import json
    from zipfile import ZipFile
    from opera.run import export_outcome_embedding_grids as exporter
    c, p, frame = inputs()
    c['model'] = label
    story = tmp_path / 'story'
    (story / 'server_only').mkdir(parents=True)
    (story / 'ready/tables').mkdir(parents=True)
    c.to_csv(story / f'server_only/{family}_encoder_coordinates.csv', index=False)
    pd.DataFrame([dict(frame, grid=800, model=label)]).to_csv(
        story / f'ready/tables/embedding_grids_{family}_meta.csv', index=False)
    source = tmp_path / 'predictions.parquet'
    p.assign(outcome='overall_survival').to_parquet(source, index=False)
    (story / 'story_status.json').write_text(json.dumps({'embeddings': {'status': 'complete',
        family: {'prediction_sources': {label: str(source)}}}}))
    real = exporter.outcome_grids
    monkeypatch.setattr(exporter, 'outcome_grids', lambda c, p, r: real(c, p, dict(r, grid=30), bandwidth=.1))
    out = tmp_path / 'export'
    exporter.run(story, out, family=family)
    first = (out / 'outcome_grid_meta.csv').read_bytes()
    exporter.run(story, out, family=family)
    assert (out / 'outcome_grid_meta.csv').read_bytes() == first
    assert json.loads((out / 'manifest.json').read_text())['model'] == alias
    with ZipFile(out / archive_name) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {'outcome_000.csv.gz', 'outcome_grid_meta.csv', 'manifest.json'}
        assert not any('INTERNAL' in name for name in z.namelist())
