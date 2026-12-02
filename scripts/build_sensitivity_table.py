"""Prespecified sensitivity table: primary vs disease-balanced weighting, and range over horizons.

Held-out, seed 42, AUC, from the cutoff-corrected extended comparison (paper_registered_01),
which carries every headline contrast with both weightings. Aggregates only.

    ~/.cache/opera_scratch/py312/bin/python scripts/build_sensitivity_table.py
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SCOPE = "paper_registered_01"
HORIZONS = ["30", "60", "90", "180", "365", "730"]
ROWS = [  # (contrast, tested, reference)
    ("P1", "Diseases pooled", "Specialists"),
    ("P2", "Outcomes pooled", "Specialists"),
    ("P5", "Joint model", "Specialists"),
    ("P4", "Joint model", "Diseases pooled"),
    ("E1", "Joint (Nationwide)", "Joint (DALY-CARE)"),
    ("A1", "Joint (Adapted)", "Joint (Nationwide)"),
    ("EXT_ARCH_L", "OPERA (DALY-CARE)", "Joint (DALY-CARE)"),
    ("EXT_ARCH_EA", "OPERA (Adapted)", "Joint (Adapted)"),
    ("T2", "Joint (DALY-CARE)", "XGBoost specialists"),
    ("T7", "Pooled XGBoost", "XGBoost specialists"),
    ("EXT_R_EA_VS_X", "OPERA (Adapted)", "XGBoost specialists"),
    ("EXT_R_EA_VS_XP", "OPERA (Adapted)", "Pooled XGBoost"),
    ("EXT_R_EA_VS_J_L", "OPERA (Adapted)", "Joint (DALY-CARE)"),
]


def fmt(v):
    return f"{0. if abs(v) < .0005 else v:.3f}".replace("-", "$-$")


def ci(r):
    return f"{fmt(r.gain)} ({fmt(r.lower)} to {fmt(r.upper)})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=REPO / "scratch/download_cutoff_recovery.zip")
    parser.add_argument("--out", type=Path, default=REPO / "paper/tables/generated/sensitivity_rows.tex")
    args = parser.parse_args()
    zf = zipfile.ZipFile(args.archive)

    def load(name):
        e = pd.read_csv(zf.open(f"{SCOPE}/{name}"), low_memory=False)
        e = e[(e.split == "held_out") & (e.seed == 42) & (e.metric == "auc") & (e.stratum == "all_cells")]
        return e.assign(h=e.horizon_days.astype(str)).set_index(["contrast", "h"])

    primary, balanced = load("effect_summaries.csv"), load("effect_summaries_disease_balanced.csv")
    lines, record = [], []
    for code, tested, reference in ROWS:
        p, b = primary.loc[(code, "0")], balanced.loc[(code, "0")]
        by_h = [primary.loc[(code, h)] for h in HORIZONS]
        lo, hi = min(r.gain for r in by_h), max(r.gain for r in by_h)
        excl = sum((r.lower > 0) or (r.upper < 0) for r in by_h)
        same_sign = all(r.gain > 0 for r in by_h) or all(r.gain < 0 for r in by_h)
        cells = [tested.replace("OPERA", r"\opera{}"), reference.replace("OPERA", r"\opera{}"),
                 ci(p), ci(b), f"{fmt(lo)} to {fmt(hi)}", f"{excl}/6"]
        lines.append(" & ".join(cells) + r" \\")
        record.append(dict(contrast=code, primary=[p.gain, p.lower, p.upper],
                           disease_balanced=[b.gain, b.lower, b.upper], horizon_min=lo,
                           horizon_max=hi, horizons_excluding_zero=excl, same_sign=same_sign))
    args.out.write_text("\n".join(lines) + "\n" + r"\bottomrule" + "\n")  # rule inside the file: \\input is not expandable in a tabular
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        archive=str(args.archive.relative_to(REPO)), scope=SCOPE, split="held_out", seed=42,
        rows=record), indent=2, default=float))
    print(f"wrote {len(lines)} rows to {args.out}")


if __name__ == "__main__":
    main()
