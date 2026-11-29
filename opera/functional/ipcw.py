"""IPCW utilities for OPERA horizon-specific finetuning."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from opera.evaluation.metrics import _km_admin_censoring_fn, _km_censoring_fn


def compute_ipcw_train_weights(
    outcomes: Dict[int, dict],
    horizon_hours: float,
    estimand: str = "net_risk",
    eps: float = 1e-6,
) -> Dict[int, float]:
    """Compute normalized IPCW training weights for a fixed prediction horizon.

    Parameters
    ----------
    outcomes
        Output from ``bonsai.functional.outcomes.binarize_outcomes``.
        Under ``net_risk``, competing events before the horizon are treated as
        censoring. Under ``cumulative_incidence``, they are observed controls.
    horizon_hours
        Prediction horizon in hours.
    eps
        Lower bound for censoring-survival probabilities.
    """
    if horizon_hours is None:
        raise ValueError("horizon_hours must be set for IPCW-BCE training.")
    if estimand not in {"net_risk", "cumulative_incidence"}:
        raise ValueError("estimand must be 'net_risk' or 'cumulative_incidence'.")
    if not outcomes:
        return {}

    subject_ids = list(outcomes.keys())
    times = np.array(
        [float(outcomes[sid].get("time_days", np.nan)) for sid in subject_ids],
        dtype=float,
    )
    events = np.array(
        [int(outcomes[sid].get("event", -1)) for sid in subject_ids],
        dtype=int,
    )
    valid = np.isfinite(times) & (events >= 0)
    weights = np.zeros(len(subject_ids), dtype=float)

    if valid.any():
        horizon_days = float(horizon_hours) / 24.0
        G_fn = (
            _km_admin_censoring_fn(times[valid], events[valid])
            if estimand == "cumulative_incidence"
            else _km_censoring_fn(times[valid], events[valid])
        )

        for idx, is_valid in enumerate(valid):
            if not is_valid:
                continue
            time_days = float(times[idx])
            event = int(events[idx])
            if event == 1 and time_days <= horizon_days:
                weights[idx] = 1.0 / max(G_fn(time_days), eps)
            elif event == 2 and time_days <= horizon_days:
                if estimand == "cumulative_incidence":
                    weights[idx] = 1.0 / max(G_fn(time_days), eps)
            elif time_days >= horizon_days:
                weights[idx] = 1.0 / max(G_fn(horizon_days), eps)
            elif event in {0, 2} and time_days < horizon_days:
                weights[idx] = 0.0

    # A single global rescaling preserves the IPCW empirical-risk estimand and
    # gives weights mean one over the complete cohort. Do not self-normalize
    # only observed subjects: zero-weight censored subjects are part of the
    # empirical-risk denominator.
    mean_weight = weights.mean()
    if mean_weight > 0.0:
        weights = weights / mean_weight

    return {
        subject_id: float(weight) for subject_id, weight in zip(subject_ids, weights)
    }


def summarize_ipcw_weights(
    outcomes: Dict[int, dict],
    weights: Dict[int, float],
) -> Dict[str, float]:
    """Return support and stability diagnostics for one IPCW split."""
    subject_ids = list(outcomes)
    values = np.asarray([float(weights.get(sid, 0.0)) for sid in subject_ids])
    labels = np.asarray(
        [int(outcomes[sid].get("label", 0)) for sid in subject_ids],
        dtype=int,
    )
    observed = values > 0.0
    total_weight = float(values.sum())
    squared_weight = float(np.square(values).sum())
    effective_n = total_weight**2 / squared_weight if squared_weight > 0.0 else 0.0
    return {
        "n_total": int(len(values)),
        "n_nonzero": int(observed.sum()),
        "n_zero": int((~observed).sum()),
        "n_cases_nonzero": int(((labels == 1) & observed).sum()),
        "n_controls_nonzero": int(((labels == 0) & observed).sum()),
        "mean_weight": float(values.mean()) if len(values) else float("nan"),
        "max_weight": float(values.max()) if len(values) else float("nan"),
        "p99_weight": (
            float(np.quantile(values, 0.99)) if len(values) else float("nan")
        ),
        "effective_sample_size": float(effective_n),
        "effective_sample_fraction": (
            float(effective_n / len(values)) if len(values) else 0.0
        ),
    }


def attach_ipcw_weights(
    outcomes: Dict[int, dict],
    ipcw_weights: Dict[int, float],
) -> Dict[int, dict]:
    """Attach precomputed IPCW weights to outcome records in place."""
    for subject_id, outcome in outcomes.items():
        outcome["ipcw_weight"] = float(ipcw_weights.get(subject_id, 0.0))
    return outcomes


def horizon_ipcw_weights(times, events, horizons_days, groups=None) -> np.ndarray:
    """Per-(patient, horizon) censoring weights for known-status horizon BCE.

    Returns an ``(n, len(horizons_days))`` array: ``1 / G(min(T, h)-)`` for a
    patient whose status at horizon ``h`` is known, and 0 otherwise. Status is
    known exactly as in ``PiecewiseExponentialCompetingRiskLoss._horizon_targets``
    and ``secondary_analysis.attach_ipcw_weights``: a primary event at or before
    ``h``, a competing event at or before ``h`` (an observed control), or
    follow-up reaching ``h``. ``G`` is the Kaplan-Meier survival of
    administrative censoring (event code 0; events 1 and 2 are not censoring),
    estimated within each ``groups`` value on the rows passed in, evaluated
    just before the time and floored at 1e-6 -- the estimator of the paper's
    ``cif_ipcw`` evaluation (``secondary_analysis._censoring_survival_before``,
    equal to ``metrics._km_admin_censoring_fn``). No further truncation or
    stabilisation is applied, as in evaluation; the loss self-normalises the
    weights within each outcome and horizon. Rows with a missing or negative
    time, or a negative event code, are ignored (weight 0) and do not enter G.
    """
    from opera.evaluation.secondary_analysis import _censoring_survival_before

    times = np.asarray(times, dtype=float).reshape(-1)
    events = np.asarray(events).astype(int).reshape(-1)
    horizons = np.asarray(horizons_days, dtype=float).reshape(-1)
    if times.shape != events.shape:
        raise ValueError("times and events must align")
    if horizons.size == 0 or np.any(horizons <= 0):
        raise ValueError("Horizons must be positive")
    groups = np.zeros(len(times), dtype=int) if groups is None else np.asarray(groups, dtype=object)
    if len(groups) != len(times):
        raise ValueError("groups must align with times")
    weights = np.zeros((len(times), len(horizons)), dtype=float)
    valid = np.isfinite(times) & (times >= 0) & (events >= 0)
    for group in pd.unique(groups[valid]):
        rows = np.flatnonzero(valid & (groups == group))
        t, e = times[rows], events[rows]
        before = _censoring_survival_before(t, e)
        for index, horizon in enumerate(horizons):
            positive = (e == 1) & (t <= horizon)
            competing = (e == 2) & (t <= horizon)
            known = positive | competing | (t >= horizon)
            at = np.where(positive | competing, t, horizon)
            column = np.zeros(len(rows))
            column[known] = 1.0 / before(at[known])
            weights[rows, index] = column
    return weights


def summarize_horizon_weights(weights, known=None) -> Dict[str, float]:
    """Aggregate stability diagnostics for one column of horizon weights."""
    values = np.asarray(weights, dtype=float)
    used = values[values > 0] if known is None else values[np.asarray(known, bool)]
    if not len(used):
        return {"known_fraction": 0.0, "max_weight": float("nan"),
                "mean_known_weight": float("nan"), "ess_fraction": float("nan")}
    return {"known_fraction": float(len(used) / max(1, len(values))),
            "max_weight": float(used.max()), "mean_known_weight": float(used.mean()),
            "ess_fraction": float(used.sum() ** 2 / np.square(used).sum() / len(used))}
