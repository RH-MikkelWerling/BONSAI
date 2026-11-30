from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from opera.analysis.fixed_budget_risk import (tail_statistics, evaluate_model,
    process_bucket, summarize, run, resolve_prepared)
from opera.evaluation.distributed_analysis import save_prepared


def test_known_risk_and_capture_are_different_quantities():
    p = np.arange(10) / 10
    y = np.array([0] * 5 + [1] * 5)
    result = tail_statistics(p, y, np.ones(10), np.ones(10))
    assert result['high']['event_risk'][0] == 1
    assert result['high']['event_capture'][0] == .2
    assert result['high']['relative_risk'][0] == 2
    assert result['low']['event_risk'][0] == 0
    assert result['low']['selected_share'][0] == pytest.approx(.1)


def test_constant_predictions_are_random_policy_and_order_invariant():
    p = np.full(20, .2)
    y = np.tile([0, 1], 10)
    w = np.linspace(.5, 3, 20)
    counts = np.random.default_rng(7).exponential(size=(12, 20))
    result = tail_statistics(p, y, w, counts)
    for tail in ['low', 'high']:
        np.testing.assert_allclose(result[tail]['relative_risk'], 1)
        np.testing.assert_allclose(result[tail]['event_capture'], .1)
        np.testing.assert_allclose(result[tail]['selected_share'], .1)
    permutation = np.random.default_rng(9).permutation(20)
    other = tail_statistics(p[permutation], y[permutation], w[permutation], counts[:, permutation])
    for tail in result:
        for metric in result[tail]:
            np.testing.assert_allclose(result[tail][metric], other[tail][metric])


def test_rank_budget_is_reselected_in_each_bootstrap_draw():
    p = np.array([.1, .2, .8, .9])
    y = np.array([0, 0, 1, 1])
    result = tail_statistics(p, y, np.ones(4), [[1, 1, 1, 1], [0, 0, 4, 0]], share=.25)
    np.testing.assert_allclose(result['high']['selected_expected_n'], [1, 1])
    np.testing.assert_allclose(result['high']['event_risk'], 1)
    # The second draw has only score .8, which becomes the fractional top/bottom boundary.
    assert result['low']['event_risk'][1] == 1
    assert result['high']['event_capture'][1] == .25


def test_early_censored_patients_remain_in_ranking_population():
    result = tail_statistics([.99, .9, .2, .1], [0, 1, 0, 0], [0, 1, 1, 1], np.ones(4), share=.25)
    assert result['high']['selected_expected_n'][0] == 1
    assert np.isnan(result['high']['event_risk'][0])
    assert result['high']['known_status_fractional'][0] == 0


def test_ipcw_risk_normalization_and_capture():
    result = tail_statistics([.1, .2, .3, .4], [0, 0, 1, 1], [1, 0, 2, 1], np.ones(4), share=.5)
    assert result['high']['event_risk'][0] == 1
    assert result['high']['population_risk'][0] == .75
    assert result['high']['relative_risk'][0] == pytest.approx(4 / 3)
    assert result['high']['event_capture'][0] == 1


def base_cell(cohort='d', outcome='o'):
    parts = []
    for model in ['A', 'B']:
        parts.append(pd.DataFrame(dict(subject_id=[str(i) for i in range(20)], model=model,
            label=np.tile([0, 1], 10), probability=np.linspace(.01, .99, 20), ipcw_weight=1.,
            split='held_out', seed=42, cohort=cohort, outcome=outcome, horizon_days=365)))
    return pd.concat(parts, ignore_index=True)


def context():
    weights = np.random.default_rng(5).exponential(size=(25, 20))
    return dict(combined_audit={'estimand': 'cif_ipcw'},
                performance_support={'min_cases': 1, 'min_controls': 1}, replicates=25,
                bootstrap_method='multiplier', hashes={},
                draws={('held_out', 42, d): ({str(i): i for i in range(20)}, weights) for d in ['d', 'e']})


def test_identical_models_have_exactly_zero_paired_effects(tmp_path):
    path = tmp_path / 'cell.parquet'
    base_cell().to_parquet(path, index=False)
    cells, pairs, coverage, acc = process_bucket([path], context(), ['A', 'B'], 'A', .1)
    assert not coverage
    assert pairs and all(r['estimate'] == 0 and r['lower'] == 0 and r['upper'] == 0 for r in pairs)
    assert all(r['common_roster'] for r in cells)
    summary = summarize(acc)
    assert summary.loc[summary.kind.eq('contrast'), 'estimate'].eq(0).all()


def test_different_rosters_are_not_silently_compared(tmp_path):
    frame = base_cell()
    frame = frame.loc[~(frame.model.eq('B') & frame.subject_id.eq('0'))]
    path = tmp_path / 'cell.parquet'; frame.to_parquet(path)
    cells, pairs, coverage, acc = process_bucket([path], context(), ['A', 'B'], 'A', .1)
    assert cells and not pairs and not acc
    assert any(r['reason'] == 'different_patient_roster' for r in coverage)
    assert not any(r['common_roster'] for r in cells)


def test_placeholder_predictions_cannot_define_tail_membership():
    frame = base_cell().query("model == 'A'").copy()
    frame['prediction_absent_zero_weight'] = False
    frame.loc[frame.index[0], 'prediction_absent_zero_weight'] = True
    with pytest.raises(ValueError, match='missing_real_risk'):
        evaluate_model(frame, context()['draws'][('held_out', 42, 'd')], .1)


def test_equal_cell_and_disease_balanced_aggregation():
    acc = {('model', 'A', 'held_out', 42, 'd', 'high', 'relative_risk'): [.4, 2, np.full(25, .4)],
           ('model', 'A', 'held_out', 42, 'e', 'high', 'relative_risk'): [.9, 1, np.full(25, .9)]}
    summary = summarize(acc).set_index('aggregation')
    assert summary.loc['equal_cell', 'estimate'] == pytest.approx(1.3 / 3)
    assert summary.loc['disease_balanced', 'estimate'] == pytest.approx(.55)


def test_snapshot_to_review_zip_and_resume_without_patient_export(tmp_path):
    frame = pd.concat([base_cell(d, o) for d in ['d', 'e'] for o in ['a', 'b']], ignore_index=True)
    prepared = tmp_path / 'prepared'
    save_prepared(prepared, frame, context(), chunk_rows=35)
    output = tmp_path / 'fixed_budget'
    result = run(prepared, output, models=['A', 'B'], primary='A', buckets=4)
    assert result['status'] == 'complete' and result['exploratory']
    summary = pd.read_csv(output / 'summary.csv')
    assert summary.n_cells.eq(4).all()
    assert summary.n_diseases.eq(2).all()
    assert (output / 'fixed_budget_held_out_seed42.pdf').is_file()
    with ZipFile(output / 'fixed_budget_review.zip') as z:
        assert z.testzip() is None
        assert not any('INTERNAL' in n or n.endswith('.parquet') for n in z.namelist())
        assert b'subject_id' not in z.read('cell_metrics.csv').splitlines()[0]
    previous = (output / 'cell_metrics.csv').read_bytes()
    run(prepared, output, models=['A', 'B'], primary='A', buckets=4)
    assert (output / 'cell_metrics.csv').read_bytes() == previous
    with pytest.raises(ValueError, match='Inputs/settings changed'):
        run(prepared, output, models=['A', 'B'], primary='A', share=.2, buckets=4)
