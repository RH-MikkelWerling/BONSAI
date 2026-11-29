"""Exploratory IPCW-weighted known-status tabular fit (XP_IPCW); never changes XP.

Runs ``opera.run.train_tabular_baselines`` with exactly the same arguments,
known-status CIF labels, training rows, tuning rows, tuning grid, selection
metric and test rows as the registered tabular fit, and changes one thing: the
training sample weights. Each status-known training row gets
``1 / G(min(T, h)-)``, where ``G`` is the Kaplan-Meier survival of
administrative censoring estimated on the training risk set (known and
censored patients with features) within each fine disease
(``--censoring_group_col``, default ``cohort_fine``), as the cif_ipcw
evaluation does by disease, outcome and split. Competing death is an observed
control, not censoring. Tuning scores stay unweighted (unchanged selection).

Why a wrapper rather than an option in ``train_tabular_baselines``: the paper
tabular queue fingerprints that file (``training_code_sha256``) to verify
registered fits, so it stays byte-identical. Pre-specified in
docs/IPCW_TRAINING_CHECK_20261129.md.

The registered existing ``xgboost_ipcw_cif_bce`` model is not used: it
estimates one censoring curve over all diseases of a pooled fit, takes labels
from the survival regime rather than the known-status contract, and predicts a
different test row set under different file names, so it would not pair with XP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from opera.functional.ipcw import horizon_ipcw_weights, summarize_horizon_weights
from opera.run import train_tabular_baselines as tb

SUPPORTED = {"xgboost", "logistic"}


def known_status_censoring_weights(risk_set, known, membership, group_column, horizon_days):
    """Weights for the status-known rows of ``known`` and aggregate diagnostics.

    ``risk_set``: every training patient with features and follow-up
    (``subject_id``, ``time_days``, ``event``), censored or not;
    ``known``: the status-known training rows the model fits (``subject_id``);
    ``membership``: ``subject_id`` and ``group_column`` (fine disease).
    Returns ``{subject_id (str): weight}`` for exactly the known rows.
    """
    disease = dict(zip(membership.subject_id.astype(str), membership[group_column].astype(str)))
    risk = risk_set[["subject_id", "time_days", "event"]].copy()
    risk["subject_id"] = risk.subject_id.astype(str)
    if risk.subject_id.duplicated().any():
        raise ValueError("Duplicate patients in the IPCW training risk set")
    groups = risk.subject_id.map(disease)
    if groups.isna().any():
        raise ValueError("Training patients without a censoring group")
    weights = horizon_ipcw_weights(risk.time_days.to_numpy(float), risk.event.to_numpy(int),
                                   [horizon_days], groups.to_numpy(object))[:, 0]
    by_subject = dict(zip(risk.subject_id, weights))
    rows = known.subject_id.astype(str)
    values = rows.map(by_subject)
    if values.isna().any() or not (values > 0).all():
        raise ValueError("A status-known training row has no positive censoring weight")
    if set(risk.subject_id[weights > 0]) != set(rows):
        raise ValueError("Status-known training rows and the IPCW risk set disagree")
    summary = summarize_horizon_weights(weights)
    summary.update(group_column=group_column, n_groups=int(groups.nunique()))
    return dict(zip(rows, values.astype(float))), summary


def feature_subject_ids(path):
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(path, columns=["subject_id"])
    else:
        frame = tb.read_table(str(path))[["subject_id"]]
    return frame


def training_weights(args):
    """Weights for exactly the known-status training rows ``train_tabular_baselines`` fits."""
    from opera.evaluation.cohorts import population_subject_ids
    allowed = population_subject_ids(args.population, cohort_fine_col=args.cohort_fine_col,
                                     cohort_fine_value=args.cohort_fine_value)
    common = dict(n_hours_start_include=args.n_hours_start_include,
                  n_hours_end_include=args.n_hours_end_include,
                  competing_outcome_path=args.competing_outcome,
                  registry_start_date=args.registry_start_date, cohort=args.cohort,
                  outcome_name=args.outcome_name, eligibility_path=args.eligibility,
                  allowed_subject_ids=allowed)
    # The same calls train_tabular_baselines makes for its training frame...
    known = tb.outcome_labels(args.outcome, split=args.train_split, require_min_followup=True,
                              known_status_cif=True, **common)
    # ...and the full training risk set with follow-up, for the censoring curve.
    risk = tb.outcome_labels(args.outcome, split=args.train_split, require_min_followup=False,
                             include_survival_fields=True, **common)
    features = feature_subject_ids(args.features)
    known = tb.merge_features_and_labels(features, known)
    risk = tb.merge_features_and_labels(features, risk)
    membership = tb.read_table(str(args.population))
    if args.censoring_group_col not in membership:
        raise ValueError(f"{args.censoring_group_col!r} not in {args.population}")
    return known_status_censoring_weights(risk, known, membership, args.censoring_group_col,
                                          float(args.n_hours_end_include) / 24.0)


def weighted(function, weights):
    """Inject the censoring weights as ``sample_weight``, aligned by patient."""
    def wrapper(*positional, train_df, sample_weight=None, **keywords):
        if sample_weight is not None:
            raise ValueError("Unexpected existing sample weights in an IPCW-weighted fit")
        values = train_df.subject_id.astype(str).map(weights)
        if values.isna().any() or len(weights) != len(train_df):
            raise ValueError("Training rows differ from the IPCW-weighted known-status rows")
        return function(*positional, train_df=train_df, sample_weight=values.to_numpy(float), **keywords)
    return wrapper


def run(args):
    models = set(tb.parse_columns(args.models))
    if not args.known_status_cif or args.n_hours_end_include is None:
        raise ValueError("IPCW-weighted training requires --known_status_cif and a horizon")
    if not models or not models <= SUPPORTED or getattr(args, "feature_profile", None):
        raise ValueError(f"IPCW-weighted training supports plain {sorted(SUPPORTED)} on prepared features")
    if not args.population:
        raise ValueError("IPCW-weighted training requires --population")
    weights, summary = training_weights(args)
    with mock.patch.object(tb, "train_one_model", weighted(tb.train_one_model, weights)), \
            mock.patch.object(tb, "tune_estimator_params", weighted(tb.tune_estimator_params, weights)):
        tb.train_tabular_baselines(args)
    for path in Path(args.output_dir).glob("*_metadata.json"):
        metadata = json.loads(path.read_text())
        if metadata.get("model_name") in models:
            metadata.update(censoring_weights="ipcw", censoring_weight_summary=summary,
                            training_mode="binary_ipcw_known_status",
                            n_train_weighted=float(sum(weights.values())))
            path.write_text(json.dumps(metadata, indent=2))
    Path(args.output_dir, "censoring_weight_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def build_arg_parser():
    parser = tb.build_arg_parser()
    parser.description = __doc__.splitlines()[0]
    parser.add_argument("--censoring_group_col", default="cohort_fine",
                        help="Membership column within which the censoring curve is estimated")
    return parser


def main(argv=None):
    run(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    main()
