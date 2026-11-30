"""Supplementary figure: AUC lost when the last 7-28 days before treatment are hidden, in the
paper's forest style (banded rows, 'All outcomes' first, AUC units, sequential colours).

    ~/.cache/opera_scratch/py312/bin/python scripts/render_recent_record_gaps.py \
        scratch/interpretation_aggregates_20261129/restrictions/input_restriction_summary.csv \
        paper/figures/results_thesis_overlay/supp_recent_record_gaps
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opera.run.paper_story_figures import thesis_style, _save, INK2, ZERO, OPERA, tidy, lighten  # noqa: E402
from opera.visualization import paper_figures as pf  # noqa: E402

GAPS = [("Last 7 days hidden", "7 days"), ("Last 14 days hidden", "14 days"),
        ("Last 21 days hidden", "21 days"), ("Last 28 days hidden", "28 days")]
ORDER = ["All outcomes", "Disease course and later malignancy", "Infection and antimicrobial use",
         "Acute care and other events", "Cardiovascular and thrombotic events", "Renal injury and support",
         "Liver injury and coagulation", "Erythroid findings and transfusion",
         "Neutrophil, white-cell and platelet findings", "Lymphocyte and eosinophil counts",
         "Sodium and potassium", "Calcium and magnesium", "Metabolic and cell-turnover markers"]


def main(src, out):
    thesis_style()
    d = pd.read_csv(src)
    d = d[d.horizon_days == 365]
    order = [g for g in ORDER if g in set(d.group)]
    # light to dark navy: more history hidden, darker
    colours = [lighten(OPERA, f) for f in (0.38, 0.58, 0.8, 1.0)]  # share of the navy kept
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    fig.subplots_adjust(left=0.27, right=0.97, top=0.9, bottom=0.11)
    for i in range(len(order)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#F4F6F8", lw=0, zorder=0)
    for k, ((name, label), col) in enumerate(zip(GAPS, colours)):
        part = d[d.restriction == name].set_index("group")
        for i, g in enumerate(order):
            if g not in part.index:
                continue
            r = part.loc[g]
            y = i + (k - 1.5) * 0.19
            ax.hlines(y, r.lower, r.upper, color=lighten(col, 0.5), lw=1.6, zorder=2, capstyle="round")
            ax.scatter([r.mean_delta], [y], marker="D", s=20 if i == 0 else 15, color=col,
                       edgecolor="white", linewidth=0.6, zorder=3, label=label if i == 0 else None)
    ax.axvline(0, color=ZERO, lw=0.8, zorder=1)
    ax.set_xlim(-0.13, 0.008)
    ax.axhline(0.5, color="#CBD2DA", lw=0.6, zorder=1)
    ax.set_yticks(range(len(order)), [("All outcomes" if g == "All outcomes" else pf.SHORT_GROUP.get(g, g))
                                      for g in order])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlabel("$\\Delta$ one-year AUC when the last days before treatment are hidden (95% CI)")
    tidy(ax, grid="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    leg = ax.legend(title="Hidden before treatment", ncol=4, loc="lower center", bbox_to_anchor=(0.42, 1.0),
                    frameon=False, handletextpad=0.2, columnspacing=1.2, fontsize=7.6, title_fontsize=7.8)
    leg.get_title().set_color(INK2)
    _save(fig, Path(out))


if __name__ == "__main__":
    main(*sys.argv[1:3])
