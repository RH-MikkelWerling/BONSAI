"""Exploratory IPCW training (29 November 2026): censoring weights in horizon BCE.

Weights are 1/G(min(T,h)-) for status-known labels and 0 otherwise, G the
Kaplan-Meier survival of administrative censoring (competing death is not
censoring). The option is off by default, and then the loss is unchanged."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from opera.evaluation.metrics import _km_admin_censoring_fn
from opera.functional.ipcw import compute_ipcw_train_weights, horizon_ipcw_weights
from opera.modules.networks.competing_risk import PiecewiseExponentialCompetingRiskLoss

# Toy cohort. Administrative censoring at 20 and 40; KM of censoring:
# G = 1 on [0, 20), 3/4 on [20, 40), 3/8 from 40 (risk sets 4 and 2).
TIMES = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
EVENTS = np.array([1, 0, 2, 0, 1])
HORIZONS = [25.0, 45.0]
EXPECTED = np.array([
    # h=25: event at 10 -> 1/G(10-)=1; censored at 20 -> unknown; others followed past 25 -> 1/G(25-)=4/3
    # h=45: event 1; censored 20 unknown; competing death at 30 -> 1/G(30-)=4/3 (control);
    #       censored at 40 -> unknown; followed to 50 -> 1/G(45-)=8/3
    [1.0, 1.0],
    [0.0, 0.0],
    [4 / 3, 4 / 3],
    [4 / 3, 0.0],
    [4 / 3, 8 / 3],
])


def test_hand_computed_kaplan_meier_weights():
    np.testing.assert_allclose(horizon_ipcw_weights(TIMES, EVENTS, HORIZONS), EXPECTED, rtol=0, atol=1e-12)


def test_unknown_and_invalid_rows_weigh_zero_and_do_not_enter_g():
    times = np.r_[TIMES, -1.0, np.nan]
    events = np.r_[EVENTS, -1, 0]
    weights = horizon_ipcw_weights(times, events, HORIZONS)
    np.testing.assert_allclose(weights[:5], EXPECTED, atol=1e-12)
    assert (weights[5:] == 0).all()
    # Known status at h exactly as the loss defines it.
    loss = PiecewiseExponentialCompetingRiskLoss(["x"], HORIZONS, no_competing_outcomes=(),
                                                 objective="horizon_bce")
    _, known = loss._horizon_targets(torch.tensor(TIMES, dtype=torch.float32), torch.tensor(EVENTS))
    np.testing.assert_array_equal(known.numpy(), EXPECTED > 0)


def test_weights_match_the_evaluation_censoring_estimator_and_existing_helper():
    rng = np.random.default_rng(3)
    times = rng.integers(1, 800, 300).astype(float)
    events = rng.choice([0, 1, 2], 300, p=[.5, .3, .2])
    horizons = [30, 60, 90, 180, 365, 730]
    weights = horizon_ipcw_weights(times, events, horizons)
    g = _km_admin_censoring_fn(times, events)
    for j, h in enumerate(horizons):
        for i in range(len(times)):
            event_known = events[i] in (1, 2) and times[i] <= h
            if event_known or times[i] >= h:
                at = times[i] if event_known else h
                assert weights[i, j] == pytest.approx(1 / max(g(at), 1e-6), rel=1e-12)
            else:
                assert weights[i, j] == 0
        # Same weights as the finetuning helper up to its global mean-one scaling.
        records = {i: dict(time_days=t, event=int(e)) for i, (t, e) in enumerate(zip(times, events))}
        helper = compute_ipcw_train_weights(records, h * 24, estimand="cumulative_incidence")
        helper = np.array([helper[i] for i in range(len(times))])
        np.testing.assert_allclose(helper, weights[:, j] / weights[:, j].mean(), rtol=1e-10)


def test_censoring_curve_is_estimated_within_each_group():
    groups = np.array(["A"] * 5 + ["B"] * 5)
    times = np.r_[TIMES, TIMES]
    events = np.r_[EVENTS, [1, 1, 1, 1, 1]]
    weights = horizon_ipcw_weights(times, events, HORIZONS, groups)
    np.testing.assert_allclose(weights[:5], EXPECTED, atol=1e-12)
    # Group B has no administrative censoring: G = 1, every label known with weight 1.
    np.testing.assert_allclose(weights[5:], np.ones((5, 2)), atol=1e-12)


# ── Loss ──────────────────────────────────────────────────────────────────

BOUNDARIES = [30.0, 60.0, 90.0, 180.0, 365.0, 730.0]
OUTCOMES = ["a_g2plus", "a_g3plus", "b"]


def _loss(aggregation="endpoint_group_macro", **options):
    cross = {"aggregation": aggregation}
    if aggregation == "endpoint_group_macro":
        cross["endpoint_groups"] = {"a": ["a_g2plus", "a_g3plus"], "b": ["b"]}
    return PiecewiseExponentialCompetingRiskLoss(OUTCOMES, BOUNDARIES, no_competing_outcomes=(),
                                                 objective="horizon_bce", cross_outcome_config=cross,
                                                 **options)


def _batch(seed=0, n=64):
    generator = torch.Generator().manual_seed(seed)
    log_hazards = torch.randn(n, len(OUTCOMES), 2, len(BOUNDARIES) + 1, generator=generator) - 1.5
    survival = {}
    for name in OUTCOMES:
        times = torch.randint(1, 900, (n,), generator=generator).float()
        events = torch.randint(0, 3, (n,), generator=generator)
        events[:3] = -1  # missing rows
        survival[name] = {"times": times, "events": events}
    return log_hazards, survival


def _with_weights(survival, sampling=None):
    out = {}
    for name, fields in survival.items():
        weights = horizon_ipcw_weights(fields["times"].numpy(), fields["events"].numpy(), BOUNDARIES)
        out[name] = dict(fields, horizon_weights=torch.tensor(weights, dtype=torch.float32))
        if sampling is not None:
            out[name]["weights"] = sampling
    return out


@pytest.mark.parametrize("aggregation", ["endpoint_group_macro", "macro"])
def test_default_off_is_bit_identical_to_explicit_none(aggregation):
    log_hazards, survival = _batch()
    results = []
    for options in ({}, {"censoring_weights": "none"}):
        x = log_hazards.clone().requires_grad_(True)
        loss, logs = _loss(aggregation, **options)(x, survival)
        loss.backward()
        results.append((loss.detach(), x.grad, logs))
    assert torch.equal(results[0][0], results[1][0]) and torch.equal(results[0][1], results[1][1])
    assert results[0][2].keys() == results[1][2].keys()
    for key in results[0][2]:
        assert torch.equal(results[0][2][key], results[1][2][key]), key


def test_default_sampling_weight_path_keeps_its_per_horizon_diagnostics():
    # Registered IPW-sampling path (per-patient weights, no censoring weights).
    log_hazards, survival = _batch(seed=4)
    sampling = torch.rand(log_hazards.shape[0], generator=torch.Generator().manual_seed(9)) + 0.5
    loss = _loss()
    _, logs = loss(log_hazards, {k: dict(v, weights=sampling) for k, v in survival.items()})
    for k, name in enumerate(OUTCOMES):
        valid = survival[name]["events"] >= 0
        targets, known = loss._horizon_targets(survival[name]["times"][valid], survival[name]["events"][valid])
        cells = loss._horizon_bce_cells(loss._horizon_cif(log_hazards[valid, k].clamp(-12, 6), name), targets)
        for j, suffix in enumerate(["30d", "60d", "90d", "180d", "365d", "730d"]):
            w = sampling[valid][known[:, j]]
            torch.testing.assert_close(logs[f"cr/horizon_bce/loss/{name}/{suffix}"],
                                       (cells[known[:, j], j] * w).sum() / w.sum())


def test_unit_censoring_weights_reproduce_the_unweighted_loss():
    log_hazards, survival = _batch()
    unweighted, _ = _loss()(log_hazards, survival)
    loss = _loss(censoring_weights="ipcw")
    ones = {}
    for name, fields in survival.items():
        _, known = loss._horizon_targets(fields["times"].clamp(min=0), fields["events"])
        ones[name] = dict(fields, horizon_weights=known.float())
    weighted, _ = loss(log_hazards, ones)
    torch.testing.assert_close(weighted, unweighted, rtol=1e-6, atol=1e-7)


def test_weighted_loss_is_the_self_normalised_mean_within_outcome_and_horizon():
    log_hazards, survival = _batch(seed=1)
    loss = _loss(censoring_weights="ipcw")
    weighted = _with_weights(survival)
    total, logs, per_outcome = loss(log_hazards, weighted, return_per_outcome=True)
    expected = {}
    for k, name in enumerate(OUTCOMES):
        times, events = survival[name]["times"], survival[name]["events"]
        valid = events >= 0
        targets, known = loss._horizon_targets(times[valid], events[valid])
        cif = loss._horizon_cif(log_hazards[valid, k].clamp(-12, 6), name)
        cells = loss._horizon_bce_cells(cif, targets)
        w = weighted[name]["horizon_weights"][valid] * known
        expected[name] = ((cells * w).sum(0) / w.sum(0)).mean()
        torch.testing.assert_close(per_outcome[name]["loss"], expected[name])
        torch.testing.assert_close(logs[f"cr/horizon_bce/loss/{name}/30d"],
                                   (cells[:, 0] * w[:, 0]).sum() / w[:, 0].sum())
    torch.testing.assert_close(total, ((expected["a_g2plus"] + expected["a_g3plus"]) / 2 + expected["b"]) / 2)
    unweighted, _ = _loss()(log_hazards, survival)
    assert not torch.isclose(total, unweighted)


def test_censoring_weights_multiply_per_patient_sampling_weights():
    log_hazards, survival = _batch(seed=2)
    sampling = torch.rand(log_hazards.shape[0], generator=torch.Generator().manual_seed(5)) + 0.5
    loss = _loss(censoring_weights="ipcw")
    combined, logs = loss(log_hazards, _with_weights(survival, sampling))
    folded = {name: dict(fields, horizon_weights=fields["horizon_weights"] * sampling[:, None])
              for name, fields in _with_weights(survival).items()}
    reference, reference_logs = loss(log_hazards, folded)
    torch.testing.assert_close(combined, reference)
    for key, value in reference_logs.items():  # per-horizon diagnostics too
        torch.testing.assert_close(logs[key], value)


def test_ipcw_requires_weights_in_training_but_not_in_validation():
    log_hazards, survival = _batch()
    loss = _loss(censoring_weights="ipcw")
    loss.set_curriculum_state(0, training=True)
    with pytest.raises(ValueError, match="per-horizon censoring weights"):
        loss(log_hazards, survival)
    loss.set_curriculum_state(0, training=False)
    validation, _ = loss(log_hazards, survival)
    default, _ = _loss()(log_hazards, survival)
    assert torch.equal(validation, default)  # unweighted validation loss, unchanged


def test_weights_are_rejected_when_off_misaligned_or_zero_for_known_labels():
    log_hazards, survival = _batch()
    with pytest.raises(ValueError, match="not 'ipcw'"):
        _loss()(log_hazards, _with_weights(survival))
    loss = _loss(censoring_weights="ipcw")
    bad = _with_weights(survival)
    bad["b"]["horizon_weights"] = bad["b"]["horizon_weights"][:, :3]
    with pytest.raises(ValueError, match="shaped"):
        loss(log_hazards, bad)
    zero = _with_weights(survival)
    zero["b"]["horizon_weights"] = torch.zeros_like(zero["b"]["horizon_weights"])
    with pytest.raises(ValueError, match="zero for a known"):
        loss(log_hazards, zero)
    with pytest.raises(ValueError, match="horizon BCE"):
        PiecewiseExponentialCompetingRiskLoss(OUTCOMES, BOUNDARIES, no_competing_outcomes=(),
                                              censoring_weights="ipcw")
    with pytest.raises(ValueError, match="'none' or 'ipcw'"):
        _loss(censoring_weights="kaplan")


# ── Data pipeline ─────────────────────────────────────────────────────────

def _dataset(records, subjects):
    from opera.modules.datasets.ContrastiveDataset import ContrastiveDataset
    return ContrastiveDataset([{"subject_id": s} for s in subjects], records, predict_token_id=1,
                              background_length=0)


def test_datamodule_attaches_training_weights_by_fine_disease_and_collates_n_by_h():
    from opera.modules.datamodules.ContrastiveDataModule import contrastive_collate
    from opera.modules.datamodules.MultiCohortContrastiveDataModule import MultiCohortContrastiveDataModule
    subjects = list(range(10))
    times = list(TIMES) + list(TIMES)
    events = list(EVENTS) + [1, 1, 1, 1, 1]
    records = {"x": {s: {"label": int(e == 1), "time_days": t, "event": e, "censor_abspos": 0.0}
                     for s, t, e in zip(subjects, times, events)},
               "y": {0: {"label": 0, "time_days": 100.0, "event": 0, "censor_abspos": 0.0}}}
    dataset = _dataset(records, subjects)
    module = MultiCohortContrastiveDataModule({"C": {"data_dir": "/none"}}, {"x": {}, "y": {}}, 1, 4, 0,
                                              censoring_weights="ipcw", censoring_horizons_days=HORIZONS)
    module._population_by_cohort["C"] = pd.DataFrame(
        {"subject_id": subjects, "cohort_fine": ["A"] * 5 + ["B"] * 5})
    module._attach_censoring_weights([dataset], ["C"])
    np.testing.assert_allclose(dataset.censoring_weights["x"][:5], EXPECTED, atol=1e-6)
    np.testing.assert_allclose(dataset.censoring_weights["x"][5:], np.ones((5, 2)), atol=1e-6)
    # Patients without a record for an outcome weigh 0 at every horizon.
    assert (dataset.censoring_weights["y"][1:] == 0).all() and (dataset.censoring_weights["y"][0] > 0).all()
    assert {row["group"] for row in module.censoring_weight_summary} == {"A", "B"}
    assert not any(key.startswith("n_") for row in module.censoring_weight_summary for key in row)
    samples = []
    for index in range(4):
        sample = {"subject_id": index, "time_x": torch.tensor(times[index]),
                  "event_x": torch.tensor(events[index])}
        sample.update({f"ipcw_{name}": torch.as_tensor(dataset.censoring_weights[name][index])
                       for name in ("x", "y")})
        samples.append(sample)
    batch = contrastive_collate(samples)
    assert tuple(batch["ipcw_x"].shape) == (4, 2)
    torch.testing.assert_close(batch["ipcw_x"], torch.tensor(EXPECTED[:4], dtype=torch.float32))


def test_module_routes_batch_weights_to_the_loss_as_horizon_weights():
    from opera.modules.lightningmodules.OperaContrastiveModule import OperaContrastiveModule
    module = SimpleNamespace(outcome_names=["x"])
    batch = {"time_x": torch.ones(3), "event_x": torch.ones(3), "ipcw_x": torch.ones(3, 2)}
    survival = OperaContrastiveModule._build_outcome_survival(module, batch)
    assert torch.equal(survival["x"]["horizon_weights"], batch["ipcw_x"])
    plain = OperaContrastiveModule._build_outcome_survival(module, {"time_x": torch.ones(3),
                                                                     "event_x": torch.ones(3)})
    assert set(plain["x"]) == {"times", "events"}


def test_default_datamodule_and_dataset_emit_no_weight_keys():
    from opera.modules.datamodules.MultiCohortContrastiveDataModule import MultiCohortContrastiveDataModule
    module = MultiCohortContrastiveDataModule({"C": {"data_dir": "/none"}}, {"x": {}}, 1, 4, 0)
    assert module.censoring_weights == "none" and module.censoring_weight_summary == []
    with pytest.raises(ValueError, match="horizon grid"):
        MultiCohortContrastiveDataModule({"C": {"data_dir": "/none"}}, {"x": {}}, 1, 4, 0,
                                         censoring_weights="ipcw")


def test_config_contract_validates_the_option():
    from opera.functional.direct_cr_contract import validate_direct_cr_config
    config = {"outcomes": {"x": {}}, "competing_risk": {"loss_weight": 1.0, "objective": "piecewise_exponential",
              "interval_boundaries_days": [30, 60], "censoring_weights": "ipcw"},
              "training": {"evaluation_horizons_days": [30, 60]}}
    with pytest.raises(ValueError, match="require horizon_bce"):
        validate_direct_cr_config(config)
    config["competing_risk"]["censoring_weights"] = "other"
    with pytest.raises(ValueError, match="none or ipcw"):
        validate_direct_cr_config(config)


# ── Tabular ───────────────────────────────────────────────────────────────

def test_tabular_weights_cover_exactly_the_known_rows_by_disease():
    from opera.run.train_tabular_ipcw import known_status_censoring_weights
    risk = pd.DataFrame({"subject_id": range(10), "time_days": np.r_[TIMES, TIMES],
                         "event": np.r_[EVENTS, [1, 1, 1, 1, 1]]})
    horizon = 45.0
    known = risk[(risk.time_days >= horizon) | ((risk.event > 0) & (risk.time_days <= horizon))][["subject_id"]]
    membership = pd.DataFrame({"subject_id": range(10), "cohort_fine": ["A"] * 5 + ["B"] * 5})
    weights, summary = known_status_censoring_weights(risk, known, membership, "cohort_fine", horizon)
    assert weights == pytest.approx({"0": 1.0, "2": 4 / 3, "4": 8 / 3, "5": 1.0, "6": 1.0, "7": 1.0,
                                     "8": 1.0, "9": 1.0})
    assert summary["n_groups"] == 2
    with pytest.raises(ValueError, match="disagree|no positive"):
        known_status_censoring_weights(risk, risk[["subject_id"]], membership, "cohort_fine", horizon)


def test_tabular_wrapper_injects_weights_into_tuning_and_fit(tmp_path, monkeypatch):
    from opera.run import train_tabular_baselines as tb
    from opera.run import train_tabular_ipcw as m
    captured = {}

    def fake_fit(model_name, train_df, sample_weight=None, **kw):
        captured["fit"] = sample_weight
        return pd.DataFrame({"subject_id": [], "probability": []}), None

    def fake_tune(model_name, train_df, sample_weight=None, **kw):
        captured["tune"] = sample_weight
        return {}

    def fake_baselines(args):
        frame = pd.DataFrame({"subject_id": ["2", "0", "4"]})
        tb.tune_estimator_params("xgboost", train_df=frame, val_df=None)
        tb.train_one_model(model_name="xgboost", train_df=frame, test_df=frame)
        (tmp_path/"xgboost_metadata.json").write_text('{"model_name": "xgboost"}')

    monkeypatch.setattr(tb, "train_one_model", fake_fit)
    monkeypatch.setattr(tb, "tune_estimator_params", fake_tune)
    monkeypatch.setattr(tb, "train_tabular_baselines", fake_baselines)
    monkeypatch.setattr(m, "training_weights", lambda args: ({"0": 1.0, "2": 4 / 3, "4": 8 / 3}, {"max_weight": 8 / 3}))
    args = m.build_arg_parser().parse_args([
        "--features", "f.parquet", "--outcome", "o.parquet", "--output_dir", str(tmp_path), "--cohort", "pooled",
        "--outcome_name", "x", "--population", "p.csv", "--n_hours_end_include", "1080", "--models", "xgboost",
        "--known_status_cif"])
    m.run(args)
    np.testing.assert_allclose(captured["fit"], [4 / 3, 1.0, 8 / 3])
    np.testing.assert_allclose(captured["tune"], [4 / 3, 1.0, 8 / 3])
    import json
    assert json.loads((tmp_path/"xgboost_metadata.json").read_text())["censoring_weights"] == "ipcw"
    # The registered tabular code is untouched: wrapper restores the originals.
    assert tb.train_one_model is fake_fit and tb.tune_estimator_params is fake_tune
    with pytest.raises(ValueError, match="known_status_cif"):
        args.known_status_cif = False
        m.run(args)


def test_tabular_wrapper_end_to_end_on_the_paper_label_contract(tmp_path):
    """Real outcome_labels/train_tabular_baselines: same rows as the plain fit, IPCW weights by disease."""
    import json
    from opera.run import train_tabular_baselines as tb
    from opera.run import train_tabular_ipcw as m
    rng = np.random.default_rng(0)
    date = pd.Timestamp("2020-01-01")
    n = 120
    split = np.array(["train"] * 60 + ["tuning"] * 30 + ["held_out"] * 30)
    follow = rng.integers(5, 80, n)
    event_day = rng.integers(1, 80, n)
    has_event = rng.random(n) < 0.35
    frame = pd.DataFrame({
        "subject_id": np.arange(n), "split": split, "index_date": date,
        "outcome_date": [date + pd.Timedelta(days=int(d)) if e and d < f else pd.NaT
                         for d, e, f in zip(event_day, has_event, follow)],
        "censor_date": [date + pd.Timedelta(days=int(f)) for f in follow]})
    frame.to_parquet(tmp_path/"outcome.parquet", index=False)
    pd.DataFrame({"subject_id": np.arange(n), "x": rng.normal(size=n) + has_event}).to_parquet(
        tmp_path/"all__sequence_matched.parquet", index=False)
    pd.DataFrame({"subject_id": np.arange(n), "cohort_fine": np.where(np.arange(n) % 2, "A", "B")}).to_csv(
        tmp_path/"population.csv", index=False)
    argv = ["--features", str(tmp_path/"all__sequence_matched.parquet"), "--population", str(tmp_path/"population.csv"),
            "--cohort_fine_col", "cohort_fine", "--cohort_fine_value", "A,B", "--cohort", "pooled",
            "--outcome_name", "event", "--outcome", str(tmp_path/"outcome.parquet"), "--n_hours_start_include", "1",
            "--n_hours_end_include", str(30 * 24), "--models", "logistic", "--known_status_cif",
            "--selection_metric", "log_loss", "--no-tune", "--seed", "42", "--output_stem", "{model_name}"]
    plain_dir, ipcw_dir = tmp_path/"plain", tmp_path/"ipcw"
    tb.train_tabular_baselines(tb.build_arg_parser().parse_args(argv + ["--output_dir", str(plain_dir)]))
    args = m.build_arg_parser().parse_args(argv + ["--output_dir", str(ipcw_dir)])
    weights, summary = m.training_weights(args)
    m.run(args)
    plain = pd.read_csv(plain_dir/"logistic_predictions.csv")
    ipcw = pd.read_csv(ipcw_dir/"logistic_predictions.csv")
    assert plain.subject_id.tolist() == ipcw.subject_id.tolist()  # same test rows
    assert not np.allclose(plain.probability, ipcw.probability)   # weights changed the fit
    metadata = json.loads((ipcw_dir/"logistic_metadata.json").read_text())
    assert metadata["censoring_weights"] == "ipcw" and metadata["n_train"] == len(weights)
    assert metadata["n_train"] == json.loads((plain_dir/"logistic_metadata.json").read_text())["n_train"]
    assert metadata["n_train_weighted"] == pytest.approx(sum(weights.values()))
    # Hand check against the shared estimator on the training risk set, per disease.
    risk = tb.outcome_labels(str(tmp_path/"outcome.parquet"), split="train", n_hours_start_include=1,
                             n_hours_end_include=30 * 24, require_min_followup=False, include_survival_fields=True)
    groups = np.where(risk.subject_id.to_numpy() % 2, "A", "B")
    expected = horizon_ipcw_weights(risk.time_days, risk.event, [30.0], groups)[:, 0]
    expected = {str(s): w for s, w in zip(risk.subject_id, expected) if w > 0}
    assert weights == pytest.approx(expected)
    assert summary["n_groups"] == 2 and max(expected.values()) > 1  # some censoring before 30 days
