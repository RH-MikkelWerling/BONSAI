"""Render descriptive held-out ROC operating points (docs/TEST_ROC_OPERATING_POINTS_20261126.md).

Reads the two aggregate exports of ``opera.run.export_test_roc_points`` (the six-arm
encoder panel and the four-model tabular panel) and draws, in the paper's house style:

A  equal-cell mean sensitivity at 75/80/90/95% held-out specificity, tabular common
   panel (points only: the percentile intervals of the pooled absolute sensitivities
   are shifted relative to their point estimates, so only paired differences carry
   intervals);
B  paired difference in sensitivity, adapted OPERA (R_EA) minus each comparator, with
   paired patient-bootstrap 95% intervals, each from the panel in which it was exported.

Aggregates only; no fitting.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from opera.run.paper_story_figures import (thesis_style, _save, estimate, tidy, title, lighten, minus,
                                           OPERA, J_COL, NAT, XP_COL, D_COL, ZERO, LABEL_SIZE)

COHORT = '#737D8C'
LEVELS = [0.75, 0.8, 0.9, 0.95]
ABSOLUTE = [('R_EA', 'Adapted OPERA', OPERA), ('J_EA', 'Adapted joint', J_COL),
            ('XP', 'Pooled XGBoost', XP_COL), ('X', 'XGBoost per task', D_COL)]
CONTRASTS = [('tabular', 'J_EA', 'vs adapted joint', J_COL),
             ('encoders', 'R_E', 'vs Nationwide OPERA', NAT),
             ('encoders', 'J_OA_OWN_L', 'vs DALY-CARE OPERA', COHORT),
             ('tabular', 'X', 'vs XGBoost per task', D_COL),
             ('tabular', 'XP', 'vs pooled XGBoost', XP_COL)]


def load(folder):
    meta = json.loads((folder / 'manifest.json').read_text())
    if meta.get('status') != 'complete':
        raise ValueError(f'Incomplete export: {folder}')
    return pd.read_csv(folder / 'summary.csv'), meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('encoders', type=Path, help='unpacked test_roc_encoders export')
    p.add_argument('tabular', type=Path, help='unpacked test_roc_tabular export')
    p.add_argument('output', type=Path)
    a = p.parse_args()
    panels = {'encoders': load(a.encoders)[0], 'tabular': load(a.tabular)[0]}
    tab = panels['tabular']
    thesis_style()
    fig = plt.figure(figsize=(6.4, 3.3))
    g = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.34, left=0.085, right=0.985, top=0.86, bottom=0.27)

    ax = fig.add_subplot(g[0])
    x = np.arange(len(LEVELS))
    for model, label, colour in ABSOLUTE:
        rows = tab[(tab.kind == 'sensitivity') & (tab.model_a == model)].set_index('specificity').reindex(LEVELS)
        ax.plot(x, rows.estimate, color=lighten(colour, 0.5), lw=1.1, zorder=2)
        ax.scatter(x, rows.estimate, marker='D', s=22, color=colour, edgecolor='white', linewidth=0.9, zorder=3)
    ax.set_xticks(x, [f'{v:.0%}' for v in LEVELS])
    ax.set_xlabel('Held-out specificity', fontsize=LABEL_SIZE)
    ax.set_ylabel('Mean sensitivity', fontsize=LABEL_SIZE)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0%}'))
    tidy(ax)
    title(ax, 'A', 'Sensitivity at fixed specificity')
    ax.legend(handles=[Line2D([], [], marker='D', ls='', color=c, markersize=4.5, label=l) for _, l, c in ABSOLUTE],
              loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=7.0,
              handletextpad=0.2, columnspacing=0.9)

    bx = fig.add_subplot(g[1])
    width = 0.15
    for k, (panel, model, label, colour) in enumerate(CONTRASTS):
        s = panels[panel]
        rows = s[(s.kind == 'difference') & (s.model_a == 'R_EA') & (s.model_b == model)].set_index('specificity')
        rows = rows.reindex(LEVELS)
        for i, r in enumerate(rows.itertuples()):
            estimate(bx, i + (k - 2) * width, r.estimate, r.lower, r.upper, colour, size=16)
    bx.axhline(0, color=ZERO, lw=0.8, zorder=1)
    bx.set_xticks(x, [f'{v:.0%}' for v in LEVELS])
    bx.set_xlabel('Held-out specificity', fontsize=LABEL_SIZE)
    bx.set_ylabel('Δ sensitivity (95% CI)', fontsize=LABEL_SIZE)
    bx.yaxis.set_major_formatter(FuncFormatter(lambda v, _: '0' if abs(v) < 1e-12 else minus(f'{v * 100:+.0f}') + ' pp'))
    tidy(bx)
    title(bx, 'B', 'Adapted OPERA minus comparator')
    bx.legend(handles=[Line2D([], [], marker='D', ls='', color=c, markersize=4.5, label=l) for *_, l, c in CONTRASTS],
              loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=7.0,
              handletextpad=0.2, columnspacing=0.9)
    _save(fig, a.output / 'supp_test_roc_points')


if __name__ == '__main__':
    main()
