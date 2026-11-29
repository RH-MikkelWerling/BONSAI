"""Headline Holm family (lock section 6b) assembled across the cutoff-corrected scopes.

The eight members are fixed: P1, P2, P5, T2, O1, router_borrow_AB, E1, O2, primary
equal-cell pooled-horizon AUC, held-out, seed 42, Holm alpha 0.05. O1 = gain(OPERA, X)
and O2 = gain(OPERA, J_L), with OPERA the fit selected by section 4b (adapted national,
R_EA). The corrected release splits the members over two analyses, so each is bound to
its stored comparison below; p-values are marginal and two-sided, so the reverse
comparison (E1) has the same p-value. P-values get the Monte Carlo floor 2/(B+1).
Missing members keep their slot with p = 1, have no adjusted p-value, and make the family
provisional. A sensitivity reading with the cohort-encoder OPERA (J_OA_OWN_L) as OPERA is
written alongside.

    ~/.cache/opera_scratch/py312/bin/python scripts/assemble_headline_holm.py
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REG, CORE, EXT = "paper_registered_00", "core_damage", "paper_registered_01"
FAMILY = ["P1", "P2", "P5", "T2", "O1", "router_borrow_AB", "E1", "O2"]
READINGS = {
    "primary_R_EA": {  # member: (scope, stored contrast, sign) or None if not in the release
        "P1": (REG, "P1", 1), "P2": (REG, "P2", 1), "P5": (REG, "P5", 1), "T2": (REG, "T2", 1),
        "O1": (CORE, "CORRECTED_R_EA_VS_X", 1), "router_borrow_AB": (REG, "router_borrow_AB", 1),
        "E1": (CORE, "CORRECTED_J_L_VS_J_E", -1), "O2": (EXT, "EXT_R_EA_VS_J_L", 1),
    },
    "sensitivity_cohort_OPERA": {
        "P1": (REG, "P1", 1), "P2": (REG, "P2", 1), "P5": (REG, "P5", 1), "T2": (REG, "T2", 1),
        "O1": (REG, "O1", 1), "router_borrow_AB": (REG, "router_borrow_AB", 1),
        "E1": (CORE, "CORRECTED_J_L_VS_J_E", -1), "O2": (REG, "O2", 1),
    },
}


def holm(p, alpha=0.05):
    order = sorted(range(len(p)), key=lambda i: p[i])
    adjusted, running = [None] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=REPO / "scratch/download_cutoff_recovery.zip")
    parser.add_argument("--out", type=Path, default=REPO / "paper/tables/generated/headline_holm_corrected.csv")
    args = parser.parse_args()
    zf = zipfile.ZipFile(args.archive)
    effects = {}
    for scope in (REG, CORE, EXT):
        with zf.open(f"{scope}/effect_summaries.csv") as handle:
            e = pd.read_csv(handle, low_memory=False)
        effects[scope] = e[(e.split == "held_out") & (e.seed == 42) & (e.metric == "auc")
                           & (e.stratum == "all_cells") & (e.horizon_days.astype(str) == "0")].set_index("contrast")
    rows = []
    for reading, members in READINGS.items():
        part = []
        for member in FAMILY:
            source = members[member]
            if source is None:
                part.append(dict(reading=reading, member=member, status="missing", p_for_holm=1.0))
                continue
            scope, code, sign = source
            r = effects[scope].loc[code]
            gain, lower, upper = (r.gain, r.lower, r.upper) if sign > 0 else (-r.gain, -r.upper, -r.lower)
            floor = 2 / (int(r.n_valid_bootstrap) + 1)
            part.append(dict(reading=reading, member=member, status="available", scope=scope, stored_contrast=code,
                             sign_flipped=sign < 0, gain=gain, lower=lower, upper=upper, n_cells=int(r.n_cells),
                             p_raw=r.p_value, monte_carlo_floor=floor, p_for_holm=max(r.p_value, floor)))
        adjusted = holm([m["p_for_holm"] for m in part])
        for m, a in zip(part, adjusted):
            m["p_holm"] = a if m["status"] == "available" else None
            m["reject_holm"] = bool(m["status"] == "available" and a <= 0.05)
            m["family_status"] = "provisional_missing_planned_members" if any(
                x["status"] == "missing" for x in part) else "complete"
        rows += part
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(table[["reading", "member", "stored_contrast", "gain", "lower", "upper", "p_for_holm", "p_holm",
                 "reject_holm"]].round(4).to_string())


if __name__ == "__main__":
    main()
