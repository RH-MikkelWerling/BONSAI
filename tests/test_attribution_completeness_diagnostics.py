import numpy as np
import pandas as pd

from opera.run.attribution_completeness_diagnostics import diagnose


def _patients():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(200):
        diff = 0.005 if i < 60 else 0.5          # 60 pairs with tiny |f - f0|
        abs_gap = 0.001 if i < 60 else 0.002
        rel = abs_gap / max(diff, 1e-3)
        rows.append(dict(subject_id=i, column="attr|logit|overall_survival|365",
                         outcome="overall_survival", prediction=-2 + diff,
                         baseline_prediction=-2.0, attribution_sum=diff + abs_gap,
                         completeness_gap=rel, absolute_gap=abs_gap,
                         completeness_ok=rel <= 0.05, steps=32 if i < 60 else 8,
                         event=int(rng.random() < .2), n_events=10))
    return pd.DataFrame(rows)


def test_failures_attributed_to_small_difference():
    by_outcome, by_difference, by_steps, overview = diagnose(_patients(), min_count=20)
    assert overview["pass_rate"] == 140 / 200
    assert overview["failed_with_abs_difference_below_0.03"] == 1.0
    assert overview["failed_with_absolute_gap_below_0.01"] == 1.0
    row = by_outcome.iloc[0]
    assert row.n_failed == 60 and abs(row.failed_abs_difference_q50 - 0.005) < 1e-12
    small = by_difference[(by_difference.scale == "all") & (by_difference.abs_difference_to == 0.01)]
    assert small.pass_rate.iloc[0] == 0.0
    assert set(by_steps.steps) == {8, 32}


def test_small_cells_suppressed():
    by_outcome, *_ = diagnose(_patients().iloc[:70], min_count=20)
    assert "passed_abs_difference_q50" not in by_outcome or by_outcome.passed_abs_difference_q50.isna().all()
