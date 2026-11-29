"""Supplementary rescue and strategy plates from the cutoff-corrected release (29 Nov).

Same designs and post-processing as ``render_recovered_supplement`` (strategy, rescue), but
fed from the corrected ``paper_registered_00`` aggregates of
``scratch/download_cutoff_recovery.zip``: plot_tables/model_cells.csv (per-cell AUC pooled
over horizons; OPERA = cohort-encoder J_OA_OWN_L), plot_tables/rescue_cells.csv (tuning
joint-vs-specialist harm per cell), strategy_selection.csv (S/D/O policy chosen on tuning)
and plot_tables/selected_strategy.csv (expanded S/D/O/J/OPERA selection). Aggregates only.

The registered rescue_cells.csv carries ``routed_vs_specialist`` for the router (R), not
for OPERA; as in the recovered figure, OPERA's gain is taken from model_cells (OPERA - S).

Usage:
  python -m scripts.render_corrected_supplement \
      scratch/corrected_results_20261129/recipes_supp/plot_tables \
      scratch/corrected_results_20261129/figures_supp
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from opera.visualization import opera_design_figures as od
from opera.visualization import paper_figures as pf
from opera.visualization.style import setup_style
from opera.run.paper_story_figures import thesis_style
from scripts.render_recovered_supplement import _save


def _pooled_cells(tables: Path):
    cells = pd.read_csv(tables / "model_cells.csv")
    return cells.loc[cells.horizon_days.eq(0)].copy()


def strategy(tables: Path, out: Path):
    cells = _pooled_cells(tables)
    sdo = pd.read_csv(tables / "strategy_selection.csv")
    sdo = sdo.loc[sdo.status.eq("selected_on_tuning")].assign(
        outcome=lambda d: d.outcome.map(od._outcome_label),
        selected_model=lambda d: d.selected_model.str.removesuffix("_L"))
    pick = sdo.set_index(["cohort", "outcome"]).selected_model
    if pick.index.duplicated().any():
        raise ValueError("One S/D/O selection per cell expected")
    cells["choice"] = [pick.get((c, o)) for c, o in zip(cells.cohort, cells.outcome)]
    cells["best_tuning"] = [row[row.choice] if isinstance(row.choice, str) else np.nan
                            for _, row in cells.iterrows()]
    cells = cells.rename(columns={"S": "specialist", "J": "joint"})
    inclusive = pd.read_csv(tables / "selected_strategy.csv")
    fig = pf.figure_strategy(cells, inclusive)
    for text in list(fig.texts):  # the footnote repeats the caption
        text.remove()
    fig.legends[0].set_bbox_to_anchor((0.22, 0.0), transform=fig.transFigure)
    _save(fig, out / "supp_strategy")
    paired = cells.dropna(subset=["joint", "specialist"])
    best = cells.dropna(subset=["joint", "best_tuning"])
    return dict(cells_vs_specialist=len(paired),
                joint_better_vs_specialist=float((paired.joint > paired.specialist).mean()),
                cells_vs_best=len(best),
                joint_better_vs_best=float((best.joint > best.best_tuning).mean()),
                inclusive_shares=inclusive.selected_model.value_counts(normalize=True).round(4).to_dict(),
                inclusive_cells=int(inclusive.selected_model.notna().sum()))


def rescue(tables: Path, out: Path):
    harm = pd.read_csv(tables / "rescue_cells.csv")
    harm = harm.loc[harm.metric.eq("auc") & harm.horizon_days.eq(0)]
    harm = harm.set_index(["cohort", "outcome"]).tuning_joint_vs_specialist
    cells = _pooled_cells(tables).join(harm, on=["cohort", "outcome"])
    cells = cells.assign(metric="auc", joint_vs_specialist=cells.J - cells.S,
                         routed_vs_specialist=cells.OPERA - cells.S)
    cells = cells.dropna(subset=["tuning_joint_vs_specialist", "joint_vs_specialist",
                                 "routed_vs_specialist"])
    fig = pf.figure_rescue(cells)
    for text in list(fig.texts):  # its footnote called held-out results tuning-on-tuning
        text.remove()
    _save(fig, out / "supp_rescue")
    worse = cells.tuning_joint_vs_specialist < 0
    return dict(cells=len(cells), worse_on_tuning=int(worse.sum()),
                median_joint_vs_s_worse=float(cells.loc[worse, "joint_vs_specialist"].median()),
                median_opera_vs_s_worse=float(cells.loc[worse, "routed_vs_specialist"].median()),
                median_joint_vs_s_notworse=float(cells.loc[~worse, "joint_vs_specialist"].median()),
                median_opera_vs_s_notworse=float(cells.loc[~worse, "routed_vs_specialist"].median()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tables", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    setup_style()
    thesis_style()
    stats = {"strategy": strategy(a.tables, a.out), "rescue": rescue(a.tables, a.out)}
    (a.out / "rescue_strategy_statistics.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
