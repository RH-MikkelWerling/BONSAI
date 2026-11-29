"""Turn locked analysis outputs into the plot tables the paper figures read.

Every table is a translation of an existing analysis output: contrast codes
from the contrast manifest become figure names (P1 -> "D-S", T2 -> "J-X", ...),
model codes become readout names (J_L -> "J"), and registry identifiers become
clinical display names. Nothing is estimated here except the reshaping, and
held-out results enter only where the analysis already placed them.

A table whose source has not been produced yet is skipped and listed in
``plot_tables_manifest.json`` with the missing input, so a partial analysis
renders the figures it can support and reports the rest.

    python -m opera.run.build_paper_plot_tables --analysis-root <analysis_root> \
        --cell-metadata <cell_metadata.csv> --output-dir <figure_inputs/plot_tables>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from opera.evaluation.secondary_analysis import ALL_HORIZONS, claim_label
import yaml

from opera.run.analyse_locked_predictions import file_hash, read_table
from opera.visualization.outcome_names import outcome_display_name
from opera.visualization.paper_taxonomy import (
    disease_group_name,
    disease_name,
    fine_cohort_groups,
    outcome_endpoint_groups,
    to_display,
)

CONTRAST_CODES = {
    "P1": "D-S", "P2": "O-S", "P3": "J-O", "P4": "J-D", "P5": "J-S", "P6": "interaction",
    "T1": "R-X", "T2": "J-X", "T3": "S-X", "T4": "X-LR",
    "T6": "J-XP", "T7": "XP-X", "T8": "D-XP", "T9": "J-XR", "T10": "XR-X", "P0": "L-RI", "P7": "L-FZ",
    "N10": "EA-L:F10", "N25": "EA-L:F25", "N50": "EA-L:F50",
    **{f"LS{f}": f"L:F{f}-S" for f in (10, 25, 50)},
    **{f"LSE{f}": f"EA:F{f}-S" for f in (10, 25, 50)},
    **{f"FD{f}": f"EA:F{f}-L" for f in (10, 25, 50)},
    **{f"C{i}": f"C{i}" for i in range(1, 7)}, "RS1": "RS1",
    "O1": "OPERA-X", "O2": "OPERA-J", "O3": "OPERA-S",
    "O4": "OPERA-D", "O5": "OPERA-O", "O6": "OPERA-XP", "O7": "OPERA-LR",
    "R1_orig": "Rorig-J", "T1_orig": "Rorig-X", "R_orig": "Rorig-R",
    "E1": "E-L:J", "E2": "E-L:R", "A1": "EA-E:J", "A2": "EA-E:R",
    "E3": "EA-L:J", "E4": "EA-L:R",
    **{f"R{i}": f"R{i}" for i in range(8)},
}
MODEL_CODES = {"S_L": "S", "D_L": "D", "O_L": "O", "J_L": "J", "R_L": "R",
               "OPERA": "OPERA", "X": "X", "LR": "LR"}
ORIGIN_MODELS = {f"{readout}_{origin}": (origin, readout)
                 for origin in ("L", "E", "EA") for readout in ("J", "R")}
ORIGIN_MODELS['J_OA_OWN_L'] = ('L', 'R')
DEFAULT_CHOICES = Path(__file__).resolve().parents[1] / "configs/paper_figure_choices.yaml"


class Missing(Exception):
    """A source table the analysis has not produced yet."""


def _read(path: Path, sources: dict) -> pd.DataFrame:
    if not path.exists():
        raise Missing(str(path))
    try:
        frame = read_table(path)
    except pd.errors.EmptyDataError:
        # The analysis writes an empty file when nothing was estimable (e.g. a
        # tuning preview without every model arm): report it, do not crash.
        raise Missing(f"{path} (empty)") from None
    sources[str(path)] = file_hash(path)
    return frame


# Split the figures describe: held_out for the paper, tuning for a preview.
EVALUATION_SPLIT = "held_out"


def _select(frame: pd.DataFrame, *, split=None, seed=None) -> pd.DataFrame:
    split = split or EVALUATION_SPLIT
    if "split" in frame:
        frame = frame.loc[frame.split == split]
    if "horizon_days" in frame:
        frame = frame.copy()
        frame["horizon_days"] = pd.to_numeric(frame.horizon_days, errors="raise")
    if seed is not None and "seed" in frame:
        frame = frame.loc[pd.to_numeric(frame.seed, errors="coerce").eq(float(seed))]
    if "seed" in frame and frame.seed.nunique() > 1:
        raise ValueError("Several training seeds present; pass --seed")
    return frame


def _cell_groups(metadata: pd.DataFrame) -> pd.DataFrame:
    keys = ["cohort", "outcome", "horizon_days"]
    columns = [c for c in ("cohort_group", "endpoint_group", "n_events_train",
                           "n_patients_train") if c in metadata]
    selected = metadata[keys + columns].drop_duplicates()
    if selected.duplicated(keys).any():
        raise ValueError("Conflicting train-only metadata for the same evaluation cell")
    return selected


def _with_cells(frame: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Attach train-only cell metadata unless the analysis already did."""
    missing = [c for c in ("cohort_group", "endpoint_group", "n_events_train",
                           "n_patients_train") if c not in frame and c in metadata]
    if not missing:
        return frame
    keys = ["cohort", "outcome", "horizon_days"]
    groups = _cell_groups(metadata)[keys + missing]
    return frame.merge(groups, on=keys, how="left", validate="many_to_one")


def paired_cells(contrasts, metadata, *, seed=None):
    data = _select(contrasts, seed=seed)
    data = data.loc[data.contrast.isin(CONTRAST_CODES)].copy()
    data["contrast"] = data.contrast.map(CONTRAST_CODES)
    data = _with_cells(data, metadata)
    columns = ["cohort", "cohort_group", "outcome", "endpoint_group", "horizon_days",
               "contrast", "metric", "gain", "lower", "upper", "n_events_train",
               "n_patients_train", "n_cases", "n_controls", "n_valid_bootstrap",
               "interval_status"]
    return to_display(data[[c for c in columns if c in data]])


def panel_contrasts(summaries, codes, *, seed=None):
    data = _select(summaries, seed=seed)
    data = data.loc[(data.stratum == "all_cells") & data.contrast.isin(codes)].copy()
    data["contrast"] = data.contrast.map(CONTRAST_CODES)
    columns = ["contrast", "metric", "horizon_days", "gain", "lower", "upper", "n_cells"]
    columns += [c for c in ["n_valid_bootstrap", "interval_status", "n_cells_unstable",
                           "bootstrap_cell_policy", "n_bootstrap_replicates",
                           "minimum_finite_cells_per_draw"] if c in data]
    return data[columns]


def support_curve(curves):
    data = pd.concat(curves, ignore_index=True)
    data = data.loc[data.contrast.isin(CONTRAST_CODES)].copy()
    data["contrast"] = data.contrast.map(CONTRAST_CODES)
    return data.rename(columns={"posterior_median": "mean", "posterior_lower_95": "lower",
                                "posterior_upper_95": "upper"})[
        ["contrast", "training_support", "mean", "lower", "upper"]]


FALLBACK_CONTRASTS = ("J-S", "D-S", "O-S", "J-X", "OPERA-X", "S-X", "J-XP")


def descriptive_support_curve(cells, *, contrasts=FALLBACK_CONTRASTS, bandwidth=0.35,
                              n_boot=200, points=60, seed=2026):
    """Fallback when the hierarchical posterior curve is missing (e.g. no PyMC):
    a Gaussian kernel smoother of cell AUC gain over log10 training events,
    each cell pooled over its horizons, with a 95% bootstrap band over cells.
    Descriptive only; ``source`` says so, and the figures' captions must too."""
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = []
    data = cells.loc[(cells.metric == "auc") & (cells.horizon_days == ALL_HORIZONS)
                     & cells.gain.notna() & (cells.n_events_train > 0)]
    for contrast in contrasts:
        part = data.loc[data.contrast == contrast]
        if len(part) < 20:
            continue
        x = np.log10(part.n_events_train.to_numpy(float))
        y = part.gain.to_numpy(float)
        grid = np.linspace(*np.quantile(x, [0.02, 0.98]), points)

        def smooth(xs, ys):
            weights = np.exp(-0.5 * ((grid[:, None] - xs[None, :]) / bandwidth) ** 2)
            return (weights * ys).sum(1) / weights.sum(1)

        centre = smooth(x, y)
        draws = np.array([smooth(x[i], y[i]) for i in
                          (rng.integers(0, len(x), len(x)) for _ in range(n_boot))])
        low, high = np.quantile(draws, [0.025, 0.975], axis=0)
        rows.append(pd.DataFrame({"contrast": contrast, "training_support": 10 ** grid,
                                  "mean": centre, "lower": low, "upper": high,
                                  "source": "descriptive_fallback"}))
    if not rows:
        raise Missing("no cells for a descriptive support curve")
    return pd.concat(rows, ignore_index=True)


def origin_estimates(panel, *, seed=None):
    data = _select(panel, seed=seed)
    if 'group' in data and data['group'].eq('encoder_origin').any():
        data = data.loc[data['group'].eq('encoder_origin')]
    data = data.loc[data.model.isin(ORIGIN_MODELS)].copy()
    data[["origin", "readout"]] = data.model.map(ORIGIN_MODELS).tolist()
    return data[["origin", "readout", "metric", "horizon_days", "estimate", "lower",
                 "upper", "n_cells"]]


def calibration_tables(summary, reliability, metadata, *, seed=None):
    out = []
    for frame in (summary, reliability):
        data = _select(frame, seed=seed)
        data = data.loc[data.model.isin(MODEL_CODES)].copy()
        data["model"] = data.model.map(MODEL_CODES)
        out.append(to_display(_with_cells(data, metadata)))
    return out


def reliability_by_model(reliability, metadata, models, *, seed=None, min_bin_count=1):
    """Per-task probability bins under the analysis' own model ids.

    ``calibration_tables`` maps models through MODEL_CODES (S_L -> S, J_L -> J)
    and drops every id outside it, so R_EA, J_EA and XP never reach
    reliability.csv. This keeps the requested ids unchanged (R_EA, J_EA, XP, X)
    and suppresses bins with fewer than ``min_bin_count`` patients.
    """
    data = _select(reliability, seed=seed)
    models = list(models)
    data = data.loc[data.model.isin(models)].copy()
    missing = sorted(set(models) - set(data.model))
    if missing:
        raise ValueError(f"No reliability bins for models: {missing}")
    data = data.loc[pd.to_numeric(data.n).ge(min_bin_count)]
    return to_display(_with_cells(data, metadata))


# Model codes in estimates.csv -> short figure names.
MODEL_NAMES = {"S_L": "S", "D_L": "D", "O_L": "O", "J_L": "J", "R_L": "R", "OPERA": "OPERA",
               "X": "X", "XR": "XR", "XP": "XP", "LR": "LR", "J_EA": "J_EA",
               "J_E": "J_E", "R_ORIG_L": "Rorig", "R_E": "R_E", "R_EA": "R_EA",
               **{f"J_{o}_F{f}": f"J_{o}_F{f}" for o in ("L", "EA") for f in (10, 25, 50)}}


def model_cells(estimates, metadata, *, seed=None, metric="auc"):
    """One row per cell with each model's held-out estimate (absolute, not a gain)."""
    data = _select(estimates, seed=seed)
    data = data.loc[(data.metric == metric) & data.model.isin(MODEL_NAMES)]
    wide = (data.pivot_table(index=["cohort", "outcome", "horizon_days"], columns="model",
                             values="estimate", aggfunc="first")
            .rename(columns=MODEL_NAMES).reset_index())
    wide.columns.name = None
    # Each cell also pooled over its evaluated horizons (horizon_days ==
    # ALL_HORIZONS), with the one-year training support as for paired cells.
    pooled = (wide.drop(columns="horizon_days").groupby(["cohort", "outcome"]).mean()
              .reset_index().assign(horizon_days=ALL_HORIZONS))
    year = metadata.loc[metadata.horizon_days == 365].assign(horizon_days=ALL_HORIZONS)
    return to_display(pd.concat([_with_cells(wide, metadata), _with_cells(pooled, year)],
                                ignore_index=True))


def strategy_tables(estimates, selection, metadata, *, seed=None, metric="auc"):
    data = _select(estimates, seed=seed)
    data = data.loc[(data.metric == metric)
                    & data.model.isin(["S_L", "J_L", "BEST_TUNING"])]
    wide = (data.pivot_table(index=["cohort", "outcome", "horizon_days"], columns="model",
                             values="estimate", aggfunc="first")
            .rename(columns={"S_L": "specialist", "J_L": "joint",
                             "BEST_TUNING": "best_tuning"})
            .reindex(columns=['specialist', 'joint', 'best_tuning'])
            .dropna(subset=['specialist', 'joint']).reset_index())
    if wide.empty:
        raise Missing('Strategy figure needs paired joint/specialist estimates')
    wide = _with_cells(wide, metadata)
    chosen = _select(selection, seed=seed)
    chosen = chosen.loc[chosen.status.isin(['selected_on_tuning', 'selected_held_out_missing'])].copy()
    if chosen.empty or not chosen.selected_model.notna().any():
        raise Missing('No tuning-selected strategy candidates in this export')
    chosen["selected_model"] = chosen.selected_model.astype('string').str.removesuffix("_L")
    groups = outcome_endpoint_groups()
    chosen["endpoint_group"] = chosen.outcome.map(groups)
    return (to_display(wide),
            to_display(chosen[[c for c in ["cohort", "outcome", "endpoint_group", "selected_model",
                                          "candidate_models", "selection_metric"] if c in chosen]]))


def rescue_cells(contrasts, metadata, *, seed=None):
    keys = ["cohort", "outcome", "horizon_days", "metric"]
    parts = {
        "tuning_joint_vs_specialist": ("tuning", "P5"),
        "joint_vs_specialist": (EVALUATION_SPLIT, "P5"),
        "routed_vs_specialist": (EVALUATION_SPLIT, "router_vs_specialist"),
    }
    wide = None
    for column, (split, code) in parts.items():
        data = _select(contrasts, split=split, seed=seed)
        data = data.loc[data.contrast == code, keys + ["gain"]].rename(
            columns={"gain": column})
        wide = data if wide is None else wide.merge(data, on=keys, how="inner")
    return to_display(_with_cells(wide.dropna(), metadata))


def hierarchy_cells(contrasts, metadata, *, seed=None, designs=("AB", "O")):
    """Per cell: the router decomposition on the evaluation split (own
    corrections, borrowing, both) beside the tuning joint-vs-specialist gain.
    ``designs``: preference order (paper_figure_choices.yaml,
    router_decomposition_design); the first one analysed is used."""
    keys = ["cohort", "outcome", "horizon_days", "metric"]
    present = set(contrasts.contrast)
    design = next((tag for tag in designs if f"router_both_{tag}" in present), None)
    if design is None:
        raise Missing("no router decomposition in the analysis (analyse the "
                         "router-fix fits: inventory and analyse at stage 4)")
    tuning = _select(contrasts, split="tuning", seed=seed)
    wide = tuning.loc[tuning.contrast == "P5", keys + ["gain"]].rename(
        columns={"gain": "tuning_joint_vs_specialist"})
    evaluation = _select(contrasts, split=EVALUATION_SPLIT, seed=seed)
    for column in ("own", "borrow", "both"):
        part = evaluation.loc[evaluation.contrast == f"router_{column}_{design}",
                              keys + ["gain", "lower", "upper"]]
        part = part.rename(columns={"gain": column, "lower": f"{column}_lower",
                                    "upper": f"{column}_upper"})
        wide = wide.merge(part, on=keys, how="inner")
    return to_display(_with_cells(wide.dropna(subset=["own", "borrow", "both"]),
                                  metadata).assign(router_design=design))


# Where the gain comes from (main-text figure, 1 November 2026): analysis
# contrast -> (ladder step, sign). The stage-12 ablations are analysed as what a
# correction adds (full minus ablated); the figure shows removing it, so their
# sign is flipped here (gain and interval bounds alike).
GAIN_SOURCE_STEPS = {
    "OFF_J": ("corrections", 1),     # own diagnosis + outcome corrections vs J
    "OAOWN_OFF": ("reading", 1),     # each outcome reads the record, on top
    "AB_OFF": ("routing", 1),        # learned routing on top of own corrections
    "OAOWN_DIS": ("no_disease", -1),  # remove the diagnosis correction
    "OAOWN_OUT": ("no_outcome", -1),  # remove the outcome correction
    "OAOWN_J": ("total", 1),         # OPERA vs J
}


def _flip(frame, columns):
    """Negate signed estimates and swap their interval bounds."""
    frame = frame.copy()
    for prefix in columns:
        centre = "gain" if prefix == "" else f"{prefix}mean"
        low, high = f"{prefix}lower", f"{prefix}upper"
        if centre in frame:
            frame[centre] = -frame[centre]
        if low in frame and high in frame:
            frame[low], frame[high] = -frame[high], -frame[low]
    return frame


def gain_sources_cells(contrasts, summaries, metadata, *, seed=None, steps=None):
    """Per cell: each step of the gain-source ladder, with the saved paired panel
    and clinical-domain summaries (same columns as paired_cells.csv, with
    ``step`` instead of ``contrast``)."""
    steps = steps or GAIN_SOURCE_STEPS
    data = _select(contrasts, seed=seed)
    data = data.loc[data.contrast.isin(steps)].copy()
    if not {"OFF_J", "OAOWN_OFF"} & set(data.contrast):
        raise Missing("no gain-source contrasts (OFF_J, OAOWN_OFF) in the analysis; "
                      "analyse R_PF_OFF_L and J_OA_OWN_L")
    data = _with_cells(data, metadata)
    effects = _select(summaries, seed=seed)
    effects = effects.loc[effects.contrast.isin(steps)]
    for stratum, prefix, keys in [
            ("all_cells", "panel", ["contrast", "metric", "horizon_days"]),
            ("endpoint_group", "group", ["contrast", "metric", "horizon_days", "endpoint_group"])]:
        selected = effects.loc[effects.stratum == stratum].copy()
        if stratum == "endpoint_group":
            selected["endpoint_group"] = selected.stratum_value
        selected = selected.rename(columns={"gain": f"{prefix}_mean", "lower": f"{prefix}_lower",
                                            "upper": f"{prefix}_upper"})
        columns = [f"{prefix}_{suffix}" for suffix in ("mean", "lower", "upper")]
        data = data.merge(selected[keys + columns], on=keys, how="left", validate="many_to_one")
    parts = []
    for code, (step, sign) in steps.items():
        part = data.loc[data.contrast == code].assign(step=step)
        parts.append(_flip(part, ["", "panel_", "group_"]) if sign < 0 else part)
    data = pd.concat(parts, ignore_index=True)
    columns = ["cohort", "cohort_group", "outcome", "endpoint_group", "horizon_days", "step",
               "metric", "gain", "lower", "upper", "n_events_train", "n_patients_train",
               "n_cases", "n_controls", "panel_mean", "panel_lower", "panel_upper",
               "group_mean", "group_lower", "group_upper"]
    return to_display(data[[c for c in columns if c in data]])


# Display catalogue of the design search (supplementary figure). Model code ->
# (group, readable mechanism label); the figure prints the code beside it in
# small grey. Groups appear in this order. Models absent here are shown under
# "Other" with their code.
DESIGN_GROUPS = (
    "Learned routing (stages 3–8)",
    "Known and learned structure (stage 8)",
    "Capacity",
    "Outcome-specific reading (stage 9)",
    "Reading + own corrections (stages 9, 12)",
    "Shrinkage, cross and family terms (stage 13)",
    "Encoder learning rate (stages 10–11)",
    "Seed repeats",
)
_G = dict(enumerate(DESIGN_GROUPS))
DESIGN_LABELS = {
    "N_A_L": (_G[0], "Global correction only"),
    "RBH_O_L": (_G[0], "Own corrections only, router code (R_O)"),
    "RBH_AB_L": (_G[0], "Own corrections only, router code (R_AB)"),
    "R_PF_OFF_L": (_G[0], "Own diagnosis and outcome corrections"),
    "R_O_L": (_G[0], "Routing, own corrections outside the mix"),
    "R_L": (_G[0], "Learn whom to borrow from (primary router)"),
    "R_ORIG_L": (_G[0], "Original router"),
    "R_PP_L": (_G[0], "Partial-pooling router"),
    "R_PP_FROZEN_L": (_G[0], "Partial pooling, even mix (frozen)"),
    "R_PT5_L": (_G[0], "Task-level routing, bound 5"),
    "R_PT3V_L": (_G[0], "Task-level routing, bound 3, variance-preserving"),
    "R_PF5E_L": (_G[0], "Routing on top of own corrections"),
    "R_PF5_L": (_G[0], "  borrowed corrections raw"),
    "R_PF5B_L": (_G[0], "  borrowed corrections capped"),
    "R_PF10E_L": (_G[0], "  looser routing (bound 10)"),
    "R_PF5EP_L": (_G[0], "  patient-specific routing"),
    "R_PF5EL_L": (_G[0], "  free borrowed share per cell"),
    "R_PF5ED_L": (_G[0], "  disease sources only"),
    "R_PF5EO_L": (_G[0], "  outcome sources only"),
    "R_PF5E_LR10_L": (_G[0], "  routing at 10× learning rate"),
    "R_PF5E_W0_L": (_G[0], "  no router warm-up"),
    "R_PF5E_LIVE_L": (_G[0], "  sources trained by borrowers"),
    "R_PF5E_FROZEN_L": (_G[0], "  routes frozen (even mix)"),
    "R_PH_G_L": (_G[1], "Disease-group corrections"),
    "R_PH_GE_L": (_G[1], "Disease groups and endpoint-group corrections"),
    "R_PH_GE_PF5E_L": (_G[1], "Disease groups and endpoint groups + routing"),
    "R_PL8_L": (_G[1], "Eight learned task groups"),
    "R_PF_OFF_R32_L": (_G[2], "Own corrections, rank 32"),
    "R_PF5E_R32_L": (_G[2], "Routing on own corrections, rank 32"),
    "J_OA_OWN_R32_L": (_G[2], "Reading + own corrections, rank 32"),
    "J_L": (_G[3], "Joint model: one shared summary"),
    "J_OA_L": (_G[3], "Each outcome reads the record"),
    "J_OA_LR_L": (_G[3], "Outcome queries tied through a shared basis"),
    "J_SP_L": (_G[3], "Shared attention maps mixed per outcome"),
    "J_FP_L": (_G[3], "Reading by disease group × outcome"),
    "J_FPF_L": (_G[3], "Reading by diagnosis × outcome"),
    "J_FPF_PH_L": (_G[3], "Diagnosis × outcome reading tied to disease group"),
    "J_OA_OWN_L": (_G[4], "Each outcome reads the record + own corrections"),
    "J_OA_OWN_PH_L": (_G[4], "  with disease-group corrections"),
    "J_OA_LR_OWN_L": (_G[4], "Tied outcome queries + own corrections"),
    "J_FPF_OWN_L": (_G[4], "Diagnosis × outcome reading + own corrections"),
    "J_FPF_PH_OWN_PH_L": (_G[4], "Disease-group-tied reading + disease-group corrections"),
    "J_OA_OWN_NODIS_L": (_G[4], "  without the diagnosis correction"),
    "J_OA_OWN_NOOUT_L": (_G[4], "  without the outcome correction"),
    "J_OA_OWN_SW20_L": (_G[5], "Corrections shrunk by cell support (τ 20)"),
    "J_OA_OWN_SW100_L": (_G[5], "Corrections shrunk by cell support (τ 100)"),
    "J_OA_OWN_X_L": (_G[5], "Diagnosis × outcome correction"),
    "J_OA_OWN_X_SW_L": (_G[5], "Diagnosis × outcome correction, shrunk"),
    "J_OA_OWN_PE_L": (_G[5], "Endpoint-family corrections"),
    "J_OA_OWN_PH_X_L": (_G[5], "Disease group + diagnosis × outcome corrections"),
    "J_OA_OWN_PE_X_SW_L": (_G[5], "Family + cross + shrinkage"),
    "J_OA_OWN_MAX_L": (_G[5], "All of the above at rank 32"),
    "J_ELR10_L": (_G[6], "Joint model, encoder at 1×"),
    "R_AB_ELR10_L": (_G[6], "Primary router, encoder at 1×"),
    "R_AB_ELR3_L": (_G[6], "Primary router, encoder at 0.3×"),
    "J_OA_OWN_ELR10_L": (_G[6], "Reading + own corrections, encoder at 1×"),
    "J_FPF_PH_OWN_PH_ELR10_L": (_G[6], "Disease-group-tied reading + corrections, encoder at 1×"),
    "J_OA_OWN_s43_L": (_G[7], "Selected design, seed 43"),
    "J_OA_OWN_s44_L": (_G[7], "Selected design, seed 44"),
    "J_OA_OWN_s45_L": (_G[7], "Selected design, seed 45"),
    "R_AB_s43_L": (_G[7], "Primary router, seed 43"),
    "J_s43_L": (_G[7], "Joint model, seed 43"),
    "R_PF5E_s43_L": (_G[7], "Routing on own corrections, seed 43"),
    "R_PF_OFF_s43_L": (_G[7], "Own corrections, seed 43"),
}
# Aggregate exports from the selected checkpoint, written straight into the
# plot-table directory by their own steps (not built here).
TASK_STRUCTURE_TABLES = ("outcome_query_similarity.csv", "outcome_correction_similarity.csv",
                         "disease_correction_similarity.csv", "outcome_specialisation.csv",
                         "disease_specialisation.csv", "task_structure_summary.json")
CORRECTION_ARROW_TABLES = ("correction_arrows.csv", "correction_arrow_density.csv",
                           "correction_arrows.json")
SELECTED_DESIGN = "J_OA_OWN_L"
SELECTED_SEEDS = ("J_OA_OWN_s43_L", "J_OA_OWN_s44_L", "J_OA_OWN_s45_L")
DESIGN_REFERENCES = {"OAOWN": "J_OA_OWN", "AB": "R_AB", "J": "J", "OFF_F10": "R_PF_OFF_F10"}


def design_code(model: str) -> str:
    """Short design code shown beside the label (R_L is the primary R_AB)."""
    return "R_AB" if model == "R_L" else model.removesuffix("_L")


def design_search_table(summaries, *, seed=None, metric="auc", horizon=ALL_HORIZONS):
    """Every tuned design against the selected design and the primary router:
    paired panel gains on the tuning split (development; never the test set)."""
    data = _select(summaries, split="tuning", seed=seed)
    data = data.loc[(data.stratum == "all_cells") & data.contrast.str.startswith("DS_")
                    & (data.metric == metric) & (data.horizon_days == horizon)].copy()
    if data.empty:
        raise Missing("no design-search contrasts (DS_*) on the tuning split; "
                      "analyse with design_search enabled")
    parsed = data.contrast.str.removeprefix("DS_").str.rsplit("__", n=1, expand=True)
    data["model"], data["reference"] = parsed[0], parsed[1].map(DESIGN_REFERENCES)
    catalogue = list(DESIGN_LABELS)
    data["group"] = data.model.map(lambda m: DESIGN_LABELS.get(m, ("Other", m))[0])
    data["label"] = data.model.map(lambda m: DESIGN_LABELS.get(m, ("Other", design_code(m)))[1])
    data["code"] = data.model.map(design_code)
    data["order"] = data.model.map(lambda m: catalogue.index(m) if m in catalogue else len(catalogue))
    data["selected"] = data.model.eq(SELECTED_DESIGN)
    data["seed_of_selected"] = data.model.isin(SELECTED_SEEDS)
    columns = ["model", "code", "label", "group", "order", "reference", "metric", "horizon_days",
               "gain", "lower", "upper", "n_cells", "selected", "seed_of_selected"]
    return data[[c for c in columns if c in data]].sort_values(["order", "reference"])


def coverage_table(metadata, contrast_coverage, model_coverage=None, *, horizon=365,
                   seed=None, registry_outcomes=None):
    """Why each disease–outcome cell was or was not compared at ``horizon``.

    Cells absent from the training panel are structurally not applicable. A
    specialist without predictions is a failed fit when it had training events
    and an unsupported one otherwise; a test set without both classes cannot
    be evaluated.
    """
    cells = metadata.loc[metadata.horizon_days == horizon]
    outcomes = sorted(registry_outcomes or cells.outcome.unique())
    grid = pd.MultiIndex.from_product([sorted(fine_cohort_groups()), outcomes],
                                      names=["cohort", "outcome"]).to_frame(index=False)
    grid = grid.merge(cells[["cohort", "outcome", "n_events_train"]],
                      on=["cohort", "outcome"], how="left", indicator=True)
    paired = _select(contrast_coverage, seed=seed)
    paired = paired.loc[(paired.contrast == "P5") & (paired.horizon_days == horizon)]
    paired = paired.set_index(["cohort", "outcome"]).status
    predictions = None
    if model_coverage is not None:
        predictions = _select(model_coverage, seed=seed)
        predictions = predictions.loc[predictions.horizon_days == horizon]

    def status(row):
        if row._merge == "left_only":
            return "not_applicable"
        if pd.notna(row.n_events_train) and row.n_events_train == 0:
            return "no_training_events"
        if predictions is not None:
            mine = predictions.loc[(predictions.cohort == row.cohort)
                                   & (predictions.outcome == row.outcome)]
            if (mine.prediction_status == "single_class").any():
                return "single_class_test"
            specialist = mine.loc[mine.model == "S_L"]
            if specialist.empty or (specialist.prediction_status == "absent").any():
                return "training_support_unknown" if pd.isna(row.n_events_train) else "specialist_unavailable"
        if paired.get((row.cohort, row.outcome)) == 'insufficient_cases_controls':
            return 'insufficient_test_support'
        if paired.get((row.cohort, row.outcome)) == "paired":
            return "evaluated"
        return "training_support_unknown" if pd.isna(row.n_events_train) else "specialist_unavailable"

    grid["status"] = grid.apply(status, axis=1)
    grid["endpoint_group"] = grid.outcome.map(outcome_endpoint_groups())
    return to_display(grid[["cohort", "outcome", "endpoint_group", "status"]])


def atlas_table(pooled_metrics, metadata):
    events = (metadata.groupby(["outcome", "horizon_days"]).n_events_train.sum()
              .reset_index())
    data = pooled_metrics.merge(events, on=["outcome", "horizon_days"], how="left")
    data["endpoint_group"] = data.outcome.map(outcome_endpoint_groups())
    data = data[["outcome", "endpoint_group", "horizon_days", "n_events_train", "cif_auc"]]
    return to_display(data)


def route_table(routes, *, seed=None, model="R_L"):
    data = _select(routes, seed=seed)
    data = data.loc[data.model == model].copy()
    data["source"] = data.source.astype(str).str.split(":").str[-1]
    data["source"] = [disease_name(s) if bank == "disease"
                      else outcome_display_name(s) if bank == "outcome" else s
                      for s, bank in zip(data.source, data.bank)]
    columns = ['cohort', 'outcome', 'bank', 'source', 'mean', 'model', 'seed', 'split',
               'n', 'std', 'q25', 'q75']
    return to_display(data[[c for c in columns if c in data]])


SUBGROUP_FIGURES = {
    "patient_subgroups": {
        "contrasts": {"P5": ("#8974AC", "Joint vs specialist"),
                      "T2": ("#408579", "Joint vs XGBoost"),
                      "O1": ("#2D3A8C", "OPERA vs XGBoost")},
        "covariates": {"history_event_count": "Recorded history before treatment",
                       "age_at_index": "Age", "sex": "Sex",
                       "predominant_region": "Region",
                       "IPI": "Clinical risk score"},
    },
    "national_subgroups": {
        "include_overall": True,
        "contrasts": {"E3": ("#2D3A8C", "Adapted national vs local"),
                      "E1": ("#5C7AEA", "National vs local")},
        "covariates": {"overall": "Overall", "national_vocabulary_coverage":
                       "History covered by national vocabulary",
                       "support_bin": "Target training events",
                       "index_year": "Year of treatment"},
    },
}


# Danish region codes (DST/CPR) as they appear in the national data.
REGION_CODES = {"1081": "Nordjylland", "1082": "Midtjylland", "1083": "Syddanmark",
                "1084": "Hovedstaden", "1085": "Sjælland"}
# Named subgroups in reading order; anything unlisted sorts after, "Not recorded" last.
NAMED_ORDER = ["Female", "Male", "Low", "Low-intermediate", "Intermediate",
               "High-intermediate", "High", "Very high", *REGION_CODES.values()]


def _number(value: float) -> str:
    return f"{int(value):,}" if float(value).is_integer() else f"{value:g}"


def subgroup_label(label: str) -> str:
    """Readable labels for pd.cut intervals: '(49.0, 64.0]' -> '50–64'."""
    text = str(label).strip()
    if text.removesuffix(".0") in REGION_CODES:
        return REGION_CODES[text.removesuffix(".0")]
    if not (text[:1] in "([" and text[-1:] in ")]" and "," in text):
        named = {"missing": "Not recorded", "nan": "Not recorded", "f": "Female",
                 "m": "Male", "female": "Female", "male": "Male"}
        return named.get(text.lower(), text[:1].upper() + text[1:])
    low, high = (float(part) for part in text[1:-1].split(","))
    if low < 0 or (text[0] == "[" and low == 0) or low == float("-inf"):
        return f"≤ {_number(high)}"
    if high == float("inf"):
        return f"> {_number(low)}"
    start = low + 1 if float(low).is_integer() and float(high).is_integer() else low
    return f"{_number(start)}–{_number(high)}"


def _subgroup_sort_key(label) -> tuple:
    """Intervals by their lower bound, named groups in NAMED_ORDER, missing last."""
    text = str(label).strip()
    shown = subgroup_label(text)
    if shown == "Not recorded":
        return (3, 0.0, "")
    if text[:1] in "([" and text[-1:] in ")]" and "," in text:
        return (0, float(text[1:-1].split(",")[0]), "")
    if shown in NAMED_ORDER:
        return (1, float(NAMED_ORDER.index(shown)), "")
    return (2, 0.0, shown)


def subgroup_table(panels, summaries, spec, *, seed=None, horizon=ALL_HORIZONS,
                   metric="brier_gain"):
    """Panel subgroup effects for one figure, with display labels and styles."""
    data = _select(panels, seed=seed)
    if horizon == ALL_HORIZONS and not (data.horizon_days == ALL_HORIZONS).any():
        horizon = 365  # an analysis from before subgroups were pooled over horizons
    data = data.loc[(data.metric == metric) & (data.horizon_days == horizon)
                    & data.contrast.isin(spec["contrasts"])
                    & data.covariate.isin(spec["covariates"])].copy()
    rows = [data[["covariate", "subgroup", "contrast", "gain", "lower", "upper"]]]
    if summaries is not None and spec.get('include_overall'):
        overall = _select(summaries, seed=seed)
        overall = overall.loc[overall.stratum.eq('all_cells') & overall.metric.eq('brier')
                              & overall.horizon_days.eq(horizon)
                              & overall.contrast.isin(spec['contrasts'])]
        rows.append(overall.assign(covariate='overall', subgroup='All supported cells')[
            ['covariate', 'subgroup', 'contrast', 'gain', 'lower', 'upper']])
    if summaries is not None and "support_bin" in spec["covariates"]:
        cells = _select(summaries, seed=seed)
        cells = cells.loc[(cells.stratum == "support_bin") & (cells.metric == "brier")
                          & (cells.horizon_days == horizon)
                          & cells.contrast.isin(spec["contrasts"])]
        rows.append(cells.assign(covariate="support_bin", subgroup=cells.stratum_value)[
            ["covariate", "subgroup", "contrast", "gain", "lower", "upper"]])
    table = pd.concat(rows, ignore_index=True)
    table["sort_key"] = table.subgroup.map(_subgroup_sort_key)
    table["subgroup"] = table.subgroup.map(subgroup_label)
    table = (table.sort_values(["sort_key"], kind="stable")
             .drop(columns="sort_key").reset_index(drop=True))
    order = {name: title for name, title in spec["covariates"].items()
             if name in set(table.covariate)}
    styles = {code: list(style) for code, style in spec["contrasts"].items()}
    return table, styles, order


def subgroup_auc_table(effects, spec, *, seed=None, horizon=ALL_HORIZONS):
    """Equal-cell AUC gains recomputed within prespecified patient groups."""
    panels = effects.rename(columns={"stratum_value": "subgroup"}).copy()
    panels = panels.loc[panels.metric == "auc"].copy()
    return subgroup_table(panels, None, spec, seed=seed, horizon=horizon, metric="auc")[0]


def group_maps():
    diseases = {disease_name(fine): disease_group_name(group)
                for fine, group in fine_cohort_groups().items()}
    outcomes = {outcome_display_name(outcome): group
                for outcome, group in outcome_endpoint_groups().items()}
    return diseases, outcomes


def calibration_examples(choices, metadata=None, *, horizon=365):
    """Reliability-curve examples: a fixed list, or (``calibration_example_rule``)
    per listed clinical domain the cell with the most training events among
    those common enough to calibrate visibly. Train-only counts: the rule never
    sees test results, so it can be fixed now and applied unchanged later."""
    rule = choices.get("calibration_example_rule")
    if rule is None or metadata is None or not {"n_events_train", "n_patients_train"} <= set(metadata):
        items = choices.get("calibration_examples", [])
    else:
        cells = metadata.loc[metadata.horizon_days == horizon].drop_duplicates(
            ["cohort", "outcome"]).copy()
        if "endpoint_group" not in cells:
            cells["endpoint_group"] = cells.outcome.map(outcome_endpoint_groups())
        share = cells.n_events_train / cells.n_patients_train
        eligible = cells.loc[(cells.n_events_train >= rule.get("min_events_train", 200))
                             & (share >= rule.get("min_event_share", 0.10))
                             & (share <= rule.get("max_event_share", 1.0))]
        items = []
        for domain in rule["domains"]:
            part = eligible.loc[eligible.endpoint_group == domain]
            if len(part):
                best = part.sort_values(["n_events_train", "cohort", "outcome"],
                                        ascending=[False, True, True]).iloc[0]
                items.append({"cohort": best.cohort, "outcome": best.outcome})
    return {f"{outcome_display_name(item['outcome'])} ({disease_name(item['cohort'])})":
            [disease_name(item["cohort"]), outcome_display_name(item["outcome"])]
            for item in items}


def region_tables(effects, models, patients=None, *, seed=None):
    """Per-region panel effects, absolute metrics and pre-index data coverage."""
    effects = _select(effects, seed=seed).copy()
    effects["contrast"] = effects.contrast.map(lambda c: CONTRAST_CODES.get(c, c))
    models = _select(models, seed=seed).copy()
    models["model"] = models.model.map(lambda m: MODEL_NAMES.get(m, m))
    coverage = None
    if patients is not None and "predominant_region" in patients:
        columns = [c for c in ("history_event_count", "laboratory_event_count") if c in patients]
        coverage = (patients.dropna(subset=["predominant_region"])
                    .groupby("predominant_region")[columns]
                    .agg(["median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)]))
        coverage.columns = [f"{c}_{s}" for c in columns for s in ("median", "q1", "q3")]
        coverage = coverage.reset_index().rename(columns={"predominant_region": "region"})
        coverage["n_patients"] = (patients.predominant_region.value_counts()
                                  .reindex(coverage.region).to_numpy())
    return effects, models, coverage


# Rows of Table 2 (panel-level comparisons), in reading order.
PANEL_TABLE_ROWS = (
    ("P5", "Joint vs specialist"), ("P1", "Disease-pooled vs specialist"),
    ("P2", "Outcome-pooled vs specialist"), ("T2", "Joint vs per-task XGBoost"),
    ("T3", "Specialist vs per-task XGBoost"), ("T7", "Pooled vs per-task XGBoost"),
    ("T6", "Joint vs XGBoost pooled across diseases"),
    ("T9", "Joint vs XGBoost with registry variables"), ("R1", "Routed vs joint"),
    ("O1", "OPERA vs per-task XGBoost"),
    ("R_orig", "Originally locked router vs primary router (sensitivity)"),
    ("IPW_R", "Routed model, IPW event sampling vs natural (sensitivity)"),
    ("E1", "National vs local encoder (joint)"),
    ("E3", "Adapted national vs local encoder (joint)"),
)
PRACTICAL_MARGIN = 0.01  # AUC and IPA, the locked practical margin
TABLE_MODELS = {"J_L": "Joint", "R_L": "Routed", "S_L": "Specialist", "X": "XGBoost"}


def _interval(low, high, digits=3):
    if pd.isna(low) or pd.isna(high):
        return None
    return f"{low:.{digits}f} to {high:.{digits}f}"


def panel_effects(summaries, contrasts, *, horizon=ALL_HORIZONS, seed=None):
    """Table 2: pooled paired differences per comparison, with share of cells better.

    ``horizon`` = ALL_HORIZONS pools every disease-outcome-horizon cell (the
    main table); a number gives the table at that horizon (supplement).
    """
    summary = _select(summaries, seed=seed)
    summary = summary.loc[summary.horizon_days == horizon]
    rare = summary.loc[(summary.get("stratum", "") == "subtype_size")
                       & summary.get("stratum_value", pd.Series("", index=summary.index))
                       .astype(str).str.startswith("(-1")]
    summary = summary.loc[summary.get("stratum", "all_cells") == "all_cells"]
    cells = _select(contrasts, seed=seed)
    if horizon != ALL_HORIZONS:
        cells = cells.loc[cells.horizon_days == horizon]
    rows = []
    for code, label in PANEL_TABLE_ROWS:
        row = {"comparison": label, "contrast": code}
        for metric in ("auc", "ipa"):
            part = summary.loc[(summary.contrast == code) & (summary.metric == metric)]
            if len(part):
                record = part.iloc[0]
                row[f"{metric}_gain"] = round(float(record.gain), 3)
                row[f"{metric}_interval"] = _interval(record.lower, record.upper)
                row[f"{metric}_p_value"] = (float(record.p_value)
                                            if "p_value" in record and pd.notna(record.p_value)
                                            else None)
                row["cells"] = int(record.n_cells)
                if metric == "auc":
                    row["label"] = claim_label(float(record.gain), float(record.lower),
                                               float(record.upper), PRACTICAL_MARGIN)
        part = rare.loc[(rare.contrast == code) & (rare.metric == "auc")]
        if len(part):
            record = part.iloc[0]
            row["rare_auc_gain"] = round(float(record.gain), 3)
            row["rare_auc_interval"] = _interval(record.lower, record.upper)
        gains = cells.loc[(cells.contrast == code) & (cells.metric == "auc"), "gain"].dropna()
        row["cells_better"] = f"{(gains > 0).mean():.0%}" if len(gains) else None
        if "cells" in row:
            rows.append(row)
    return pd.DataFrame(rows)


def paired_domain_summary(contrasts, metadata, *, horizon=365, seed=None):
    """Supplementary table: median paired gain (IQR) by comparison and clinical domain."""
    data = _with_cells(_select(contrasts, seed=seed), metadata)
    data = data.loc[(data.horizon_days == horizon) & data.metric.isin(["auc", "ipa"])
                    & data.contrast.isin([code for code, _ in PANEL_TABLE_ROWS])]
    labels = dict(PANEL_TABLE_ROWS)
    rows = []
    for (code, group, metric), part in data.groupby(["contrast", "endpoint_group", "metric"]):
        gains = part.gain.dropna()
        if not len(gains):
            continue
        q1, median, q3 = gains.quantile([0.25, 0.5, 0.75])
        rows.append({"contrast": labels[code], "endpoint_group": group, "metric": metric.upper(),
                     "gain": round(float(median), 3), "interval": _interval(q1, q3),
                     "common_cells": len(gains)})
    return pd.DataFrame(rows)


def calibration_domain_summary(calibration, metadata, *, horizon=365, seed=None):
    """Supplementary table: median calibration by model and clinical domain."""
    data = _with_cells(_select(calibration, seed=seed), metadata)
    data = data.loc[(data.horizon_days == horizon) & data.model.isin(TABLE_MODELS)]
    rows = []
    for (model, group), part in data.groupby(["model", "endpoint_group"]):
        estimable = part.dropna(subset=[c for c in ("calibration_slope",) if c in part])
        rows.append({
            "model": TABLE_MODELS[model], "endpoint_group": group, "horizon_days": horizon,
            "calibration_in_the_large": (round(float(estimable.calibration_in_the_large.median()), 3)
                                         if "calibration_in_the_large" in estimable and len(estimable) else None),
            "calibration_slope": (round(float(estimable.calibration_slope.median()), 2)
                                  if "calibration_slope" in estimable and len(estimable) else None),
            "status": f"{len(estimable)} of {len(part)} cells estimable"})
    return pd.DataFrame(rows)


def outcome_support_summary(estimates, metadata, *, seed=None, model="J_L"):
    """Supplementary table: patients, events and cells by clinical domain and horizon."""
    data = _with_cells(_select(estimates, seed=seed), metadata)
    data = data.loc[(data.model == model) & (data.metric == "auc")]
    rows = []
    counts = {"patient_cells": "n", "events": "n_cases", "non_events": "n_controls"}
    for (group, horizon), part in data.groupby(["endpoint_group", "horizon_days"]):
        rows.append({"endpoint_group": group, "horizon_days": int(horizon), "cells": len(part),
                     **{name: int(part[column].sum()) for name, column in counts.items()
                        if column in part}})
    return pd.DataFrame(rows)


def operating_point_summary(points, *, horizon=365, seed=None):
    """Supplementary table: median threshold metrics across cells, by model and rule."""
    data = points.loc[(points.horizon_days == horizon) & (points.status == "estimated")
                      & points.model.isin(TABLE_MODELS)]
    if seed is not None and "seed" in data:
        data = data.loc[data.seed.astype(str) == str(seed)]
    rows = []
    for (model, rule), part in data.groupby(["model", "rule"]):
        rows.append({"model": TABLE_MODELS[model],
                     "rule": rule.replace("tuning_", "").replace("_", " "),
                     **{metric: round(float(part[metric].median()), 2)
                        for metric in ("sensitivity", "specificity", "ppv", "mcc")}})
    return pd.DataFrame(rows)


def build(analysis_root: Path, cell_metadata: Path, output_dir: Path, *, seed=None,
          atlas_metrics: Path | None = None, choices: Path = DEFAULT_CHOICES,
          bayes_variant="support_spline", registry_outcomes=None,
          patient_metadata: Path | None = None):
    analysis = analysis_root / "prediction_analysis"
    bayes = analysis_root / "bayesian"
    output_dir.mkdir(parents=True, exist_ok=True)
    sources: dict[str, str] = {}
    metadata = _read(cell_metadata, sources)
    choice_spec = yaml.safe_load(Path(choices).read_text()) if Path(choices).exists() else {}
    report = {}

    def table(name, build_fn):
        try:
            result = build_fn()
        except Missing as missing:
            stale = output_dir / name
            removed_stale = stale.is_file()
            if removed_stale:
                stale.unlink()
            report[name] = {"status": "missing_input", "input": str(missing),
                            "removed_stale_output": removed_stale}
            siblings = {'calibration_summary.csv': ['reliability.csv'],
                        'strategy_cells.csv': ['selected_strategy.csv']}.get(name, [])
            for sibling in siblings:
                stale = output_dir / sibling
                removed = stale.is_file()
                if removed:
                    stale.unlink()
                report[sibling] = {'status': 'missing_input', 'input': str(missing),
                                   'removed_stale_output': removed}
            return
        if isinstance(result, pd.DataFrame):
            result.to_csv(output_dir / name, index=False)
            report[name] = {"status": "written", "rows": len(result)}
        else:
            (output_dir / name).write_text(json.dumps(result, indent=2, ensure_ascii=False))
            report[name] = {"status": "written", "entries": len(result)}

    contrasts = lambda: _read(analysis / "contrasts.csv", sources)  # noqa: E731

    def cell_contrasts():
        """Per-cell contrasts plus, where the analysis made them, each cell
        pooled over its horizons (horizon_days == ALL_HORIZONS) for the
        cell-level figures; panel tables keep the per-horizon cells only."""
        path = analysis / "contrasts_all_horizons.csv"
        if not path.exists():
            return contrasts()
        per_horizon = contrasts()
        pooled = _read(path, sources)
        if "n_events_train" in per_horizon:  # the analysis annotated its cells
            pooled = _with_cells(pooled, cell_metadata_all)
        return pd.concat([per_horizon, pooled], ignore_index=True)

    # Pooled cells carry the one-year training support (a proxy for ordering
    # and support plots; captions say so).
    cell_metadata_all = pd.concat(
        [metadata, metadata.loc[metadata.horizon_days == 365].assign(horizon_days=ALL_HORIZONS)],
        ignore_index=True)
    summaries = lambda: _read(analysis / "effect_summaries.csv", sources)  # noqa: E731
    def plotted_cells():
        cells = paired_cells(cell_contrasts(), cell_metadata_all, seed=seed)
        effects = _select(summaries(), seed=seed).copy()
        effects = effects.loc[effects.contrast.isin(CONTRAST_CODES)]
        effects["contrast"] = effects.contrast.map(CONTRAST_CODES)
        for stratum, prefix, keys in [
                ("all_cells", "panel", ["contrast", "metric", "horizon_days"]),
                ("endpoint_group", "group", ["contrast", "metric", "horizon_days", "endpoint_group"]),
                ("cohort", "disease", ["contrast", "metric", "horizon_days", "cohort"])]:
            selected = effects.loc[effects.stratum == stratum].copy()
            if stratum == "endpoint_group":
                selected["endpoint_group"] = selected.stratum_value
                selected = to_display(selected)
            if stratum == 'cohort':
                selected['cohort'] = selected.stratum_value
                selected = to_display(selected)
            selected = selected.rename(columns={"gain": f"{prefix}_mean",
                "lower": f"{prefix}_lower", "upper": f"{prefix}_upper"})
            columns = [f"{prefix}_{suffix}" for suffix in ("mean", "lower", "upper")]
            cells = cells.merge(selected[keys + columns], on=keys, how="left", validate="many_to_one")
        return cells

    table("paired_cells.csv", plotted_cells)
    table("training_support.csv", lambda: to_display(
        _cell_groups(metadata).assign(endpoint_group=lambda f: f.outcome.map(outcome_endpoint_groups()))))
    def curve():
        try:
            return support_curve([
                _read(bayes / family / "auc" / bayes_variant / "posterior_curve.csv", sources)
                for family in ("pooling", "tabular")])
        except Missing:
            # No posterior curve yet (no PyMC): the descriptive smoother, labelled.
            return descriptive_support_curve(
                paired_cells(cell_contrasts(), cell_metadata_all, seed=seed))

    table("support_curve.csv", curve)
    if isinstance(report.get("support_curve.csv"), dict) and \
            (output_dir / "support_curve.csv").exists() and \
            "source" in pd.read_csv(output_dir / "support_curve.csv", nrows=1):
        report["support_curve.csv"]["source"] = "descriptive_fallback (no posterior curve)"
    table("external_panel.csv", lambda: panel_contrasts(
        summaries(), ["E1", "E2", "A1", "A2", "E3", "E4"], seed=seed))
    table("gate_effects.csv", lambda: panel_contrasts(
        summaries(), [f"R{i}" for i in range(8)], seed=seed))
    table("origin_estimates.csv", lambda: origin_estimates(
        _read(analysis / "panel_estimates.csv", sources), seed=seed))

    def calibration():
        summary, reliability = calibration_tables(
            _read(analysis / "calibration_summary.csv", sources),
            _read(analysis / "calibration.csv", sources), metadata, seed=seed)
        reliability.to_csv(output_dir / "reliability.csv", index=False)
        report["reliability.csv"] = {"status": "written", "rows": len(reliability)}
        return summary

    table("calibration_summary.csv", calibration)
    table("calibration_examples.json", lambda: calibration_examples(choice_spec, metadata))

    def strategy():
        inclusive = analysis / 'strategy_selection_inclusive.csv'
        selection_path = inclusive if inclusive.exists() and len(pd.read_csv(inclusive)) else analysis / 'strategy_selection.csv'
        cells, selection = strategy_tables(
            _read(analysis / "estimates.csv", sources),
            _read(selection_path, sources), metadata, seed=seed)
        selection.to_csv(output_dir / "selected_strategy.csv", index=False)
        report["selected_strategy.csv"] = {"status": "written", "rows": len(selection)}
        return cells

    table("strategy_cells.csv", strategy)
    # Printed tables (Table 2 and the supplementary tables).
    table("panel_effects.csv", lambda: panel_effects(summaries(), contrasts(), seed=seed))
    table("panel_effects_disease_balanced.csv", lambda: panel_effects(
        _read(analysis / "effect_summaries_disease_balanced.csv", sources),
        contrasts(), seed=seed))
    def paired_means():
        frames = []
        for filename, weighting in [("effect_summaries.csv", "Equal cell"),
                                    ("effect_summaries_disease_balanced.csv", "Disease balanced")]:
            data = _select(_read(analysis / filename, sources), seed=seed)
            data = data.loc[(data.stratum == "all_cells") & data.metric.isin(["auc", "brier", "ipa"])]
            frames.append(data.assign(weighting=weighting))
        combined = pd.concat(frames, ignore_index=True)
        combined["interval"] = [_interval(low, high) for low, high in zip(combined.lower, combined.upper)]
        return combined
    table("paired_mean_comparison.csv", paired_means)
    # Supplement: Table 2 at each horizon.
    table("panel_effects_by_horizon.csv", lambda: pd.concat(
        [panel_effects(summaries(), contrasts(), horizon=h, seed=seed).assign(horizon_days=h)
         for h in sorted(set(summaries().horizon_days) - {ALL_HORIZONS})], ignore_index=True))
    table("paired_domain_summary.csv",
          lambda: paired_domain_summary(contrasts(), metadata, seed=seed))
    table("calibration_domain_summary.csv", lambda: calibration_domain_summary(
        _read(analysis / "calibration_summary.csv", sources), metadata, seed=seed))
    table("outcome_support_summary.csv", lambda: outcome_support_summary(
        _read(analysis / "estimates.csv", sources), metadata, seed=seed))
    table("operating_point_summary.csv", lambda: operating_point_summary(
        _read(analysis / "operating_points.csv", sources), seed=seed))
    table("model_cells.csv", lambda: model_cells(
        _read(analysis / "estimates.csv", sources), metadata, seed=seed))
    table("rescue_cells.csv", lambda: rescue_cells(cell_contrasts(), cell_metadata_all,
                                                    seed=seed))
    design = choice_spec.get("router_decomposition_design")
    table("hierarchy_cells.csv", lambda: hierarchy_cells(
        cell_contrasts(), cell_metadata_all, seed=seed,
        designs=(design, "AB", "O") if design else ("AB", "O")))
    # The new OPERA design (1 November 2026): the gain-source ladder on the
    # evaluation split, and the design search on tuning data only.
    table("gain_sources_cells.csv", lambda: gain_sources_cells(
        cell_contrasts(), summaries(), cell_metadata_all, seed=seed))
    table("design_search.csv", lambda: design_search_table(summaries(), seed=seed))

    def coverage():
        model_coverage = analysis / "model_coverage.csv"
        inventory = _read(model_coverage, sources) if model_coverage.exists() else None
        estimates = analysis / "estimates.csv"
        if (inventory is not None and estimates.is_file()
                and {"n_cases", "n_controls"} <= set(pd.read_csv(estimates, nrows=0))):
            # Older inventories counted early-censored rows as controls. Saved
            # estimates already carry the correct positive-IPCW support counts.
            keys = ["split", "seed", "cohort", "outcome", "horizon_days", "model"]
            counts = _read(estimates, sources)[keys + ["n_cases", "n_controls"]].drop_duplicates()
            inventory = inventory.merge(counts, on=keys, how="left", suffixes=("", "_evaluated"),
                                        validate="one_to_one")
            for column in ("n_cases", "n_controls"):
                inventory[column] = inventory[f"{column}_evaluated"].fillna(inventory[column])
            present = inventory.n_cases + inventory.n_controls
            inventory["prediction_status"] = inventory.prediction_status.mask(
                present > 0, "two_class").mask(
                (present > 0) & ((inventory.n_cases == 0) | (inventory.n_controls == 0)), "single_class")
        return coverage_table(
            metadata, _read(analysis / "contrast_coverage.csv", sources), inventory,
            seed=seed, registry_outcomes=registry_outcomes)

    table("coverage.csv", coverage)
    if atlas_metrics is not None:
        table("atlas.csv", lambda: atlas_table(_read(Path(atlas_metrics), sources),
                                               metadata))
    else:
        stale = output_dir / 'atlas.csv'
        removed = stale.is_file()
        if removed:
            stale.unlink()
        report["atlas.csv"] = {"status": "missing_input",
                               "input": "--atlas-metrics (explicit selected model and split)",
                               "removed_stale_output": removed}
    table("route_summaries.csv", lambda: route_table(
        _read(analysis / "route_weights.csv", sources), seed=seed))
    def subgroups(name, spec):
        def build_fn():
            panels = _read(analysis / "patient_subgroup_panels.csv", sources)
            effect = analysis / "effect_summaries.csv"
            table, styles, order = subgroup_table(
                panels, _read(effect, sources) if effect.exists() else None, spec,
                seed=seed)
            for suffix, payload in (("styles", styles), ("order", order)):
                (output_dir / f"{name}_{suffix}.json").write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False))
            return table
        return build_fn

    for name, spec in SUBGROUP_FIGURES.items():
        table(f"{name}.csv", subgroups(name, spec))

    def subgroup_auc():
        spec = SUBGROUP_FIGURES["patient_subgroups"]
        paths = [analysis / f"stratified_{column}_effects.csv"
                 for column in spec["covariates"]]
        parts = [_read(path, sources) for path in paths if path.is_file()]
        if not parts:
            raise Missing("No stratified patient-group effects; rerun analyse")
        return subgroup_auc_table(pd.concat(parts, ignore_index=True), spec, seed=seed)

    table("patient_subgroups_auc.csv", subgroup_auc)

    def regions():
        effects, models, coverage = region_tables(
            _read(analysis / "stratified_predominant_region_effects.csv", sources),
            _read(analysis / "stratified_predominant_region_models.csv", sources),
            _read(patient_metadata, sources) if patient_metadata else None, seed=seed)
        models.to_csv(output_dir / "region_models.csv", index=False)
        report["region_models.csv"] = {"status": "written", "rows": len(models)}
        if coverage is not None:
            coverage.to_csv(output_dir / "region_coverage.csv", index=False)
            report["region_coverage.csv"] = {"status": "written", "rows": len(coverage)}
        return effects

    table("region_effects.csv", regions)
    diseases, outcomes = group_maps()
    table("disease_groups.json", lambda: diseases)
    table("outcome_groups.json", lambda: outcomes)
    for name in ("patient_coordinates.csv",
                 "calibration_map_outcomes.json", "matched_patient_embeddings.csv",
                 # Written by export_opera_task_structure / export_opera_correction_arrows.
                 *TASK_STRUCTURE_TABLES, *CORRECTION_ARROW_TABLES):
        report.setdefault(name, {"status": "present_upstream" if (output_dir / name).is_file()
                                 else "pending_upstream_builder"})
    manifest = {"analysis_root": str(analysis_root), "seed": seed,
                "bayes_variant": bayes_variant, "tables": report,
                "input_sha256": sources}
    (output_dir / "plot_tables_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument("--cell-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed")
    parser.add_argument("--atlas-metrics", type=Path,
                        help="direct_cr_pooled_metrics.csv of the selected joint run")
    parser.add_argument("--choices", type=Path, default=DEFAULT_CHOICES)
    parser.add_argument("--bayes-variant", default="support_spline")
    parser.add_argument("--patient-metadata", type=Path,
                        help="Pre-index patient metadata (regional data coverage).")
    parser.add_argument("--split", choices=("held_out", "tuning"), default="held_out",
                        help="tuning: a preview of the figures before the test set is opened.")
    args = parser.parse_args()
    global EVALUATION_SPLIT
    EVALUATION_SPLIT = args.split
    manifest = build(args.analysis_root, args.cell_metadata, args.output_dir,
                     seed=args.seed, atlas_metrics=args.atlas_metrics,
                     choices=args.choices, bayes_variant=args.bayes_variant,
                     patient_metadata=args.patient_metadata)
    print(json.dumps({name: item["status"] for name, item in manifest["tables"].items()},
                     indent=2))


if __name__ == "__main__":
    main()
