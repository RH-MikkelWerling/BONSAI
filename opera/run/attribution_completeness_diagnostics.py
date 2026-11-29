"""Why do patient-outcome pairs fail the integrated-gradients completeness check?

Reads ``patient_attributions_INTERNAL.parquet`` from an attribution run and writes
aggregate tables only (cells below ``--min-count`` pairs suppressed):

``completeness_by_outcome.csv``     per explained column: pairs, pass rate, share
                                    refined to more nodes, and quantiles of the
                                    prediction-reference difference, absolute and
                                    relative gap, prediction and event rate, for
                                    passing and failing pairs separately
``completeness_by_difference.csv``  pass rate and gap quantiles by size of
                                    |prediction - reference| (all columns pooled
                                    and per scale), the main suspect for failures
                                    caused by a small denominator
``completeness_by_steps.csv``       pass rate by the number of quadrature nodes used
``completeness_overview.json``      scalars

The relative gap is (sum of attributions - (f - f0)) / max(|f - f0|, 0.001), as in
``explain_direct_competing_risk``. A failure with a tiny absolute gap and a tiny
|f - f0| is a property of the criterion, not of the attributions; a failure with a
large absolute gap after refinement points to an integration problem.

    python -m opera.run.attribution_completeness_diagnostics \
        --input-dir <attributions> --horizon-days 365 --output-dir <out>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from opera.run.explain_direct_competing_risk import parse_column

DIFFERENCE_BINS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, np.inf)
QUANTILES = (0.5, 0.9, 0.99)


def _prepare(patients: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    frame = patients.copy()
    frame["difference"] = frame.prediction - frame.baseline_prediction
    frame["abs_difference"] = frame.difference.abs()
    if "absolute_gap" not in frame:
        frame["absolute_gap"] = (frame.attribution_sum - frame.difference).abs()
    frame["abs_relative_gap"] = frame.completeness_gap.abs()
    if "completeness_ok" in frame:
        frame["passed"] = frame.completeness_ok.astype(bool)
    else:
        frame["passed"] = frame.abs_relative_gap <= tolerance
    frame["scale"] = frame.column.map(lambda c: parse_column(c)[0])
    return frame


def _quantiles(values: pd.Series, name: str) -> dict:
    values = values.dropna()
    return {f"{name}_q{int(q * 100)}": (float(values.quantile(q)) if len(values) else np.nan)
            for q in QUANTILES}


def _describe(part: pd.DataFrame, min_count: int) -> dict:
    row = {"n_pairs": int(len(part)), "pass_rate": float(part.passed.mean())}
    if "steps" in part:
        row["share_refined"] = float((part.steps > part.steps.min()).mean()) if len(part) else np.nan
    for label, subset in (("passed", part[part.passed]), ("failed", part[~part.passed])):
        row[f"n_{label}"] = int(len(subset))
        if len(subset) < min_count:
            continue
        for column in ("abs_difference", "absolute_gap", "abs_relative_gap", "prediction"):
            row.update(_quantiles(subset[column], f"{label}_{column}"))
        if "event" in subset:
            row[f"{label}_event_rate"] = float((subset.event == 1).mean())
        if "n_events" in subset:
            row[f"{label}_median_events_in_record"] = float(subset.n_events.median())
    return row


def diagnose(patients: pd.DataFrame, *, tolerance: float = 0.05, min_count: int = 20):
    frame = _prepare(patients, tolerance)
    by_outcome = pd.DataFrame([
        {"column": column, "outcome": part.outcome.iloc[0], "scale": part.scale.iloc[0],
         **_describe(part, min_count)}
        for column, part in frame.groupby("column", sort=True)])
    frame["difference_bin"] = pd.cut(frame.abs_difference, DIFFERENCE_BINS, right=False)
    rows = []
    for scale, scaled in [("all", frame), *frame.groupby("scale")]:
        for interval, part in scaled.groupby("difference_bin", observed=True):
            if len(part) < min_count:
                continue
            rows.append({"scale": scale, "abs_difference_from": interval.left,
                         "abs_difference_to": interval.right, **_describe(part, min_count)})
    by_difference = pd.DataFrame(rows)
    by_steps = pd.DataFrame()
    if "steps" in frame:
        by_steps = (frame.groupby("steps").passed.agg(n_pairs="size", pass_rate="mean")
                    .reset_index())
        by_steps = by_steps[by_steps.n_pairs >= min_count]
    failed = frame[~frame.passed]
    overview = {
        "n_pairs": int(len(frame)), "n_patients": int(frame.subject_id.nunique()),
        "tolerance": tolerance, "pass_rate": float(frame.passed.mean()),
        "failed_with_abs_difference_below_0.03": float((failed.abs_difference < 0.03).mean())
        if len(failed) else np.nan,
        "failed_with_absolute_gap_below_0.01": float((failed.absolute_gap < 0.01).mean())
        if len(failed) else np.nan,
        "failed_median_absolute_gap": float(failed.absolute_gap.median()) if len(failed) else np.nan,
        "passed_median_absolute_gap": float(frame[frame.passed].absolute_gap.median()),
        "nonfinite_gap_pairs": int((~np.isfinite(frame.completeness_gap.to_numpy(float))).sum()),
    }
    return by_outcome, by_difference, by_steps, overview


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--horizon-days", type=float, default=365.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-count", type=int, default=20)
    args = parser.parse_args()
    run_info = json.loads((args.input_dir / "attribution_run.json").read_text())
    patients = pd.read_parquet(args.input_dir / "patient_attributions_INTERNAL.parquet")
    patients = patients[patients.column.map(lambda c: parse_column(c)[2] == args.horizon_days
                                            and parse_column(c)[0] in {"risk", "logit"})]
    if patients.empty:
        raise ValueError("No explained columns at the requested horizon")
    by_outcome, by_difference, by_steps, overview = diagnose(
        patients, tolerance=float(run_info.get("tolerance", 0.05)), min_count=args.min_count)
    overview.update(split=run_info.get("split"), horizon_days=args.horizon_days,
                    configured_steps=run_info.get("steps"), precision=run_info.get("precision"))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    by_outcome.to_csv(args.output_dir / "completeness_by_outcome.csv", index=False)
    by_difference.to_csv(args.output_dir / "completeness_by_difference.csv", index=False)
    by_steps.to_csv(args.output_dir / "completeness_by_steps.csv", index=False)
    (args.output_dir / "completeness_overview.json").write_text(json.dumps(overview, indent=2) + "\n")
    print(json.dumps(overview, indent=2))


if __name__ == "__main__":
    main()
