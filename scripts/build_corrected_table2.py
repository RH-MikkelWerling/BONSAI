"""Table 2 rows from the cutoff-corrected results (held-out, seed 42).

The corrected results are split over two analyses of download_cutoff_recovery.zip:
`paper_registered_00` (cohort-encoder models, the pooling ladder, specialisation
and comparators) and `core_damage` (national and Adapted encoders, named
CORRECTED_*/ADAPTATION_*/ARCHITECTURE_*), plus `paper_registered_01` (extended
comparison: adapted corrections-only and routing fits). Each Table 2 row is bound here to its
corrected comparison; where only the reverse comparison exists, its sign and
interval are flipped. Rows whose models have not been refitted after the cutoff
correction are printed as pending, never filled from uncorrected results. The two
tabular-only rows (pooled XGBoost and per-task XGBoost against logistic regression)
are unaffected by the correction and are carried over from the earlier bundle.

Writes paper/tables/generated/panel_comparisons_rows.tex and panel_routing_rows.tex
(previous files backed up next to the provenance) and corrected_table2.json.

    ~/.cache/opera_scratch/py312/bin/python scripts/build_corrected_table2.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REG, CORE, EXT = "paper_registered_00", "core_damage", "paper_registered_01"
ADD = "paper_addons_20261129"  # server add-on package (scratch/download_paper_addons_20261129.zip)

# (scope, contrast, flip): flip=True means the stored contrast is reference − tested.
ROWS = [
    (None, "A. Sharing supervision (DALY-CARE encoder)", "", None),
    ((REG, "P1", False), "Diseases pooled", "Specialists", None),
    ((REG, "P2", False), "Outcomes pooled", "Specialists", None),
    ((REG, "P5", False), "Joint model", "Specialists", None),
    ((REG, "P3", False), "Joint model", "Outcomes pooled", None),
    ((REG, "P4", False), "Joint model", "Diseases pooled", None),
    (None, "B. Task-specific components (DALY-CARE encoder)", "", None),
    ((REG, "OFF_J", False), "Corrections only", "Joint model", None),
    ((REG, "OAOWN_OFF", False), "OPERA", "Corrections only", None),
    ((REG, "OAOWN_J", False), "OPERA", "Joint model", None),
    (None, "C. Task-specific components (Adapted encoder)", "", None),
    ((EXT, "OFF_J_EA", False), "Corrections only", "Joint model", None),
    ((EXT, "OAOWN_OFF_EA", False), "OPERA", "Corrections only", None),
    ((CORE, "ARCHITECTURE_ADAPTED", False), "OPERA", "Joint model", None),
    (None, "D. National pretraining and adaptation", "", None),
    ((CORE, "CORRECTED_J_L_VS_J_E", True), "Joint (Nationwide)", "Joint (DALY-CARE)", None),
    ((CORE, "ADAPTATION_J", False), "Joint (Adapted)", "Joint (Nationwide)", None),
    ((CORE, "CORRECTED_J_OA_OWN_L_VS_R_E", True), "OPERA (Nationwide)", "OPERA (DALY-CARE)", None),
    ((CORE, "ADAPTATION_OPERA", False), "OPERA (Adapted)", "OPERA (Nationwide)", None),
    (None, "E. Comparison with specialist, pooled and tabular models", "", None),
    ((REG, "T3", False), "Neural specialists", "XGBoost specialists", None),
    ((ADD, "CORRECTED_R_EA_VS_S_L", False), "OPERA (Adapted)", "Neural specialists", None),
    ("carried:T7", "Pooled XGBoost", "XGBoost specialists", None),
    ((REG, "O1", False), "OPERA (DALY-CARE)", "XGBoost specialists", None),
    ((CORE, "CORRECTED_R_EA_VS_X", False), "OPERA (Adapted)", "XGBoost specialists", None),
    ((CORE, "CORRECTED_J_EA_VS_X", False), "Joint (Adapted)", "XGBoost specialists", None),
    ((CORE, "CORRECTED_J_EA_VS_XP", False), "Joint (Adapted)", "Pooled XGBoost", None),
    ((CORE, "CORRECTED_R_EA_VS_XP", False), "OPERA (Adapted)", "Pooled XGBoost", None),
    ((REG, "T9", False), "Joint (DALY-CARE)", "XGBoost + registry", None),
    ("carried:T4", "XGBoost specialists", "Logistic regression", None),
    ((REG, "O7", False), "OPERA (DALY-CARE)", "Logistic regression", None),
    ((ADD, "CORRECTED_R_EA_VS_LR", False), "OPERA (Adapted)", "Logistic regression", None),
]
ROUTING_ROWS = [
    (None, "Learned routing, Adapted encoder.", "", None),
    ((EXT, "AB_OFF_EA", False), "Learned routing", "Corrections only", None),
    ((EXT, "OAOWN_AB_EA", False), "OPERA", "Learned routing", None),
    ((EXT, "EXT_R_AB_EA_VS_XP", False), "Learned routing", "Pooled XGBoost", None),
]


def read_scope(zf, scope, contrasts):
    """Pooled (horizon 0) all-cell AUC/IPA rows and per-cell gains for cells-better."""
    with zf.open(f"{scope}/effect_summaries.csv") as handle:
        effects = pd.read_csv(handle, low_memory=False)
    effects = effects[(effects.split == "held_out") & (effects.seed == 42)
                      & (effects.stratum == "all_cells") & (effects.horizon_days.astype(str) == "0")
                      & effects.metric.isin(["auc", "ipa"]) & effects.contrast.isin(contrasts)]
    if effects.duplicated(["contrast", "metric"]).any():
        raise ValueError(f"Ambiguous headline rows in {scope}")
    gains = []
    with zf.open(f"{scope}/contrasts_all_horizons.csv") as handle:
        for chunk in pd.read_csv(handle, chunksize=1_000_000, low_memory=False):
            chunk = chunk[(chunk.split == "held_out") & (chunk.metric == "auc")
                          & chunk.contrast.isin(contrasts)]
            gains.append(chunk[["contrast", "gain"]])
    return effects, pd.concat(gains)


def fmt(value):
    return f"{0. if abs(value) < .0005 else value:.3f}".replace("-", "$-$")


def cell(point, low, high):
    return (r"\shortstack[c]{\textbf{" + fmt(point) + r"}\\[-1.8pt]"
            + r"{\fontsize{7}{7.6}\selectfont (" + fmt(low) + " to " + fmt(high) + r")}}")


def parse_ci(text):
    """'0.064 (95\\% CI 0.059 to 0.069)' -> (0.064, 0.059, 0.069)."""
    point, rest = text.split(" (", 1)
    low, high = rest.split("CI ")[1].rstrip(")").split(" to ")
    clean = lambda s: float(s.replace("$-$", "-"))  # noqa: E731
    return clean(point), clean(low), clean(high)


def render(rows, values):
    lines, first = [], True
    for index, (source, candidate, reference, note) in enumerate(rows):
        if source is None:
            if first:
                first = False
                continue
            lines += [r"\specialrule{0.4pt}{2pt}{1pt}",
                      r"\noalign{\vskip1.5pt\hbox{\textbf{" + candidate + r"}}\vskip1.5pt}",
                      r"\specialrule{0.25pt}{0pt}{2pt}"]
            continue
        candidate = candidate.replace("OPERA", r"\opera{}")
        reference = reference.replace("OPERA", r"\opera{}")
        if source == "pending":
            lines.append(" & ".join([r"\rule[-5.2pt]{0pt}{13.6pt}" + candidate, reference, "--",
                                     r"\multicolumn{2}{c}{\placeholder{pending in the corrected results}}", "--"])
                         + r" \\")
            continue
        v = values[(id(rows), index)]
        lines.append(" & ".join([r"\rule[-5.2pt]{0pt}{13.6pt}" + candidate, reference, v["cells"],
                                 cell(*v["auc"]), cell(*v["ipa"]) if v.get("ipa") else "--",
                                 v["better"].replace("%", r"\%")]) + r" \\")
    return "\n".join(lines) + "\n" + r"\bottomrule" + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=REPO / "scratch/download_cutoff_recovery.zip")
    parser.add_argument("--legacy-numbers", type=Path, default=REPO / "paper/tables/generated/paper_numbers.json")
    parser.add_argument("--output-dir", type=Path, default=REPO / "paper/tables/generated")
    parser.add_argument("--addons", type=Path, default=REPO / "scratch/download_paper_addons_20261129.zip")
    args = parser.parse_args()
    zf = zipfile.ZipFile(args.archive)
    archives = {REG: zf, CORE: zf, EXT: zf}
    if args.addons.exists():
        archives[ADD] = zipfile.ZipFile(args.addons)
    wanted = {}
    for source, *_ in ROWS + ROUTING_ROWS:
        if isinstance(source, tuple):
            wanted.setdefault(source[0], set()).add(source[1])
    legacy = json.loads(args.legacy_numbers.read_text())["numbers"]
    values, provenance = {}, []
    scopes = {}
    for scope, codes in wanted.items():
        try:
            scopes[scope] = read_scope(archives[scope], scope, codes)
        except KeyError:  # add-on package absent or without contrasts yet: rows stay pending
            scopes[scope] = None
    # Rows whose comparison is not (yet) available are rendered as pending, never filled otherwise.
    for rows in (ROWS, ROUTING_ROWS):
        for i, (source, candidate, reference, note) in enumerate(rows):
            if isinstance(source, tuple) and (scopes.get(source[0]) is None
                                              or source[1] not in set(scopes[source[0]][0].contrast)):
                rows[i] = ("pending", candidate, reference, f"{source[1]} not yet available")
    for rows, index, (source, candidate, reference, note) in [
            (rows, i, r) for rows in (ROWS, ROUTING_ROWS) for i, r in enumerate(rows)]:
        if source is None or source == "pending":
            if source == "pending":
                provenance.append(dict(row=f"{candidate} vs {reference}", status="pending", note=note))
            continue
        key = (id(rows), index)  # labels repeat across sections (e.g. OPERA vs joint in B and C)
        if isinstance(source, str) and source.startswith("carried:"):
            code = source.split(":")[1]
            better, total = legacy[f"{code}_better"].replace(",", "").split(" of ")
            values[key] = dict(cells=legacy[f"{code}_cells"], auc=parse_ci(legacy[f"{code}_auc"]),
                               ipa=parse_ci(legacy[f"{code}_ipa"]),
                               better=f"{100 * int(better) / int(total):.0f}%")
            provenance.append(dict(row=f"{candidate} vs {reference}", status="carried_over_tabular_only",
                                   code=code, source=str(args.legacy_numbers.relative_to(REPO))))
            continue
        scope, code, flip = source
        effects, gains = scopes[scope]
        entry = {}
        for metric in ("auc", "ipa"):
            row = effects[(effects.contrast == code) & (effects.metric == metric)]
            if row.empty:
                continue
            r = row.iloc[0]
            point, low, high = (r.gain, r.lower, r.upper)
            if flip:
                point, low, high = -point, -high, -low
            entry[metric] = (point, low, high)
            if metric == "auc":
                entry["cells"] = f"{int(r.n_cells):,}"
        g = gains[gains.contrast == code].gain.dropna()
        share = ((g < 0) if flip else (g > 0)).mean()
        entry["better"] = f"{100 * share:.0f}%"
        values[key] = entry
        provenance.append(dict(row=f"{candidate} vs {reference}", status="corrected", scope=scope,
                               contrast=code, sign_flipped=flip, auc=entry["auc"], cells=entry["cells"],
                               higher_auc=entry["better"]))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = args.output_dir / f"legacy_backup_{stamp}"
    backup.mkdir()
    for name in ("panel_comparisons_rows.tex", "panel_routing_rows.tex"):
        if (args.output_dir / name).exists():
            shutil.copy(args.output_dir / name, backup / name)
    (args.output_dir / "panel_comparisons_rows.tex").write_text(render(ROWS, values))
    (args.output_dir / "panel_routing_rows.tex").write_text(render(ROUTING_ROWS, values))
    (args.output_dir / "corrected_table2.json").write_text(json.dumps(dict(
        split="held_out", seed=42, archive=str(args.archive.relative_to(REPO)),
        archive_size=args.archive.stat().st_size, legacy_backup=str(backup.relative_to(REPO)),
        rows=provenance), indent=2, default=float))
    print(f"wrote corrected Table 2 ({sum(p['status'] == 'corrected' for p in provenance)} corrected, "
          f"{sum(p['status'] == 'pending' for p in provenance)} pending, "
          f"{sum(p['status'].startswith('carried') for p in provenance)} carried); backup in {backup}")


if __name__ == "__main__":
    main()
