"""Supplementary figure: how adapted OPERA's predictions respond to each value bin of a laboratory
test, for selected test-outcome pairs (aggregates only), in the paper's figure style.

For each bin, the mean attribution of the latest result within 90 days before treatment, among
patients whose latest result fell in that bin, with patient-bootstrap 95% intervals. Shown on the
log-odds scale as an odds ratio (as Figure 8C) where it was exported, otherwise as percentage
points of predicted risk. Shaded bins are those of the corresponding Figure 8C finding (lower or
upper third of the test's bins).

    python scripts/render_lab_response_curves.py <curves.csv> <out_dir>
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator

from opera.run.paper_story_figures import (INK2, OPERA, SIENNA, ZERO, _save, estimate, lighten,
                                           thesis_style, tidy, title)

OUTCOME = {"overall_survival": "death", "serious_infection_composite": "serious infection",
           "neutropenia_g3plus": "neutropenia (G3+)", "sepsis": "sepsis",
           "infection_diagnosis_or_antimicrobial_use_composite": "infection or antimicrobials",
           "iv_antimicrobial_use_proxy": "IV antimicrobials", "anemia_g2plus": "anaemia (G2+)",
           "any_transfusion": "transfusion", "thrombocytopenia_g2plus": "thrombocytopenia (G2+)",
           "platelet_transfusion": "platelet transfusion", "LDH_increased": "raised LDH",
           "treatment_failure": "treatment failure", "creatinine_increased_g2plus": "raised creatinine (G2+)",
           "aki_first_documented": "acute kidney injury", "lymphocytosis_g3plus": "lymphocytosis (G3+)",
           "hyponatremia_g2plus": "hyponatraemia (G2+)", "hyperkalemia_g2plus": "hyperkalaemia (G2+)",
           "bilirubin_increased_g2plus": "raised bilirubin (G2+)", "ALT_increased_g2plus": "raised ALT (G2+)",
           "eosinophilia": "eosinophilia"}
# The Figure 8C finding of each test: lower or upper third of its bins.
THIRD = {"LDH": "upper", "Albumin": "lower", "Neutrophils": "lower", "CRP": "upper",
         "Haemoglobin": "lower", "Platelets": "lower", "Creatinine": "upper", "Lymphocytes": "upper",
         "Sodium": "lower", "Potassium": "upper", "Bilirubin": "upper", "ALT": "upper",
         "Ferritin": "upper", "Eosinophils": "upper"}
# Panel order: the prespecified curves first, then the test's other outcomes.
ORDER = [("LDH", "overall_survival"), ("Albumin", "overall_survival"),
         ("CRP", "serious_infection_composite"), ("Neutrophils", "neutropenia_g3plus"),
         ("Neutrophils", "serious_infection_composite"), ("Neutrophils", "sepsis"),
         ("Haemoglobin", "anemia_g2plus"), ("Haemoglobin", "any_transfusion"),
         ("Platelets", "thrombocytopenia_g2plus"), ("Creatinine", "aki_first_documented"),
         ("Lymphocytes", "lymphocytosis_g3plus"), ("Sodium", "hyponatremia_g2plus"),
         ("Potassium", "hyperkalemia_g2plus"), ("Bilirubin", "bilirubin_increased_g2plus"),
         ("ALT", "ALT_increased_g2plus"), ("Ferritin", "overall_survival")]
COLUMNS = 4


def main(table, out):
    thesis_style()
    d = pd.read_csv(table)
    scale = "logit" if d.scale.eq("logit").any() else "risk"
    d = d[d.scale.eq(scale)]
    panels = [(t, o) for t, o in ORDER if ((d.test == t) & (d.outcome == o)).any()]
    rows = math.ceil(len(panels) / COLUMNS)
    fig, axes = plt.subplots(rows, COLUMNS, figsize=(6.9, 1.85 * rows + 0.25), squeeze=False,
                             constrained_layout=True)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for i, (ax, (test, outcome)) in enumerate(zip(axes.flat, panels)):
        g = d[(d.test == test) & (d.outcome == outcome)].dropna(subset=["mean_pp"]).sort_values("bin")
        used = g.bin_position.le(0.33) if THIRD[test] == "lower" else g.bin_position.ge(0.67)
        for b in g.bin[used]:
            ax.axvspan(b - 0.5, b + 0.5, color=lighten(SIENNA, 0.13), lw=0, zorder=0)
        ax.axhline(0, color=ZERO, lw=0.7, zorder=1)
        ax.plot(g.bin, g.mean_pp, color=lighten(OPERA, 0.5), lw=1.1, zorder=2)
        for r in g.itertuples():
            estimate(ax, r.bin, r.mean_pp, r.lower_pp, r.upper_pp, OPERA, size=22)
        title(ax, chr(65 + i), test, sub=f"→ {OUTCOME.get(outcome, outcome)}", keep_sub=True)
        ax.title.set_fontsize(8.4)
        tidy(ax)
        ax.set_xticks(g.bin, [str(int(b)) for b in g.bin])
        ax.tick_params(labelsize=6.4)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if scale == "logit":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{np.exp(v):.2f}"))
        if i % COLUMNS == 0:
            ax.set_ylabel("Odds ratio (model)" if scale == "logit" else "Predicted risk (pp)",
                          fontsize=7, color=INK2)
        if i >= len(panels) - COLUMNS:
            ax.set_xlabel("Value bin, low to high", fontsize=7, color=INK2)
    _save(fig, Path(out) / "supp_lab_response")


if __name__ == "__main__":
    main(*sys.argv[1:3])
