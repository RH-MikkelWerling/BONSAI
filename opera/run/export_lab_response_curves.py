"""Per-bin laboratory response curves for more test-outcome pairs (aggregates only).

Reads the existing integrated-gradient attributions of the final interpretation (no model,
no new explanations) and, for each laboratory test and outcome below, reports the mean
attribution of the latest result within 90 days before treatment, by the result's value bin,
among patients whose latest result fell in that bin, with patient-bootstrap intervals. The
same calculation, completeness filter, bootstrap settings and suppression (fewer than 20
patients) as the prespecified curves of ``summarise_attributions``, on both scales that were
explained: absolute risk (percentage points) and log-odds.

    python -m opera.run.export_lab_response_curves --root data/cutoff_recovery_20261121
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import yaml

from opera.interpretability.attribution_summaries import (concept_effects, lab_response, label_tokens,
                                                          long_tokens)
from opera.run.explain_direct_competing_risk import column_name, parse_column
from opera.run.summarise_attributions import on_scale, read_tokens

# Primary blood or plasma code of each test, and the outcomes it is read against.
CURVES = {
    ("NPU02902", "Neutrophils"): ["neutropenia_g3plus", "serious_infection_composite", "sepsis",
                                  "infection_diagnosis_or_antimicrobial_use_composite",
                                  "iv_antimicrobial_use_proxy"],
    ("NPU02319", "Haemoglobin"): ["anemia_g2plus", "any_transfusion", "overall_survival"],
    ("NPU03568", "Platelets"): ["thrombocytopenia_g2plus", "platelet_transfusion"],
    ("NPU19658", "LDH"): ["overall_survival", "LDH_increased", "treatment_failure"],
    ("NPU19673", "Albumin"): ["overall_survival", "serious_infection_composite"],
    ("NPU19748", "CRP"): ["serious_infection_composite", "sepsis", "overall_survival"],
    ("NPU18016", "Creatinine"): ["creatinine_increased_g2plus", "aki_first_documented"],
    ("NPU02636", "Lymphocytes"): ["lymphocytosis_g3plus"],
    ("NPU03429", "Sodium"): ["hyponatremia_g2plus"],
    ("NPU03230", "Potassium"): ["hyperkalemia_g2plus"],
    ("NPU01370", "Bilirubin"): ["bilirubin_increased_g2plus"],
    ("NPU19651", "ALT"): ["ALT_increased_g2plus"],
    ("NPU19763", "Ferritin"): ["overall_survival"],
    ("NPU01933", "Eosinophils"): ["eosinophilia"],
}
FINDINGS_CONFIG = Path("opera/configs/attribution_analysis.codesets_20261202.yaml")


def extreme_bin_findings():
    """The 2 Dec findings (complete codes, Charlson) with each laboratory finding moved from the
    lower or upper third to the single lowest or highest bin of each code."""
    findings = yaml.safe_load(FINDINGS_CONFIG.read_text())["concepts"]
    out = []
    for f in findings:
        f = dict(f)
        if f.get("group") == "Laboratory":
            f["bin_position"] = [1.0, 1.0] if f["bin_position"][0] > 0.5 else [0.0, 0.0]
        out.append(f)
    return out


IDENTIFIERS = {"patient_id", "subject_id", "person_id", "pid", "cpr", "pnr"}


def run(root: Path, horizon: int = 365) -> Path:
    workspace = root / "final_interpretation"
    input_dir = workspace / "attributions"
    config = yaml.safe_load(Path("opera/configs/attribution_analysis.reviewed_20261128.yaml").read_text())
    settings = config["summary"]
    draws, seed = int(settings["bootstrap_draws"]), int(settings["seed"])
    min_count, within = int(settings["min_count"]), float(settings["lab_within_days"])
    edges = tuple(settings["time_windows_days"])
    run_info = json.loads((input_dir / "attribution_run.json").read_text())
    counts = json.loads((input_dir / "lab_bin_counts.json").read_text())
    columns = [c for c in run_info["columns"]
               if parse_column(c)[0] in {"risk", "logit"} and parse_column(c)[2] == horizon]
    wanted = {o for outcomes in CURVES.values() for o in outcomes}
    # (1) the listed curves on both explained scales; (2) every primary test against every outcome
    # on log-odds; (3) extreme-bin findings for every outcome on log-odds (as Figure 8C).
    logit = [c for c in columns if parse_column(c)[0] == "logit"]
    risk = [c for c in columns if parse_column(c)[0] == "risk" and parse_column(c)[1] in wanted]
    missing = sorted(wanted - {parse_column(c)[1] for c in logit + risk})
    print(f"{len(logit)} log-odds and {len(risk)} risk columns; listed outcomes not explained: "
          f"{missing or 'none'}", flush=True)
    needed = logit + risk
    tokens = read_tokens(input_dir, needed)
    patients = pd.read_parquet(input_dir / "patient_attributions_INTERNAL.parquet")
    patients = patients.loc[patients.column.isin(needed)]
    tolerance = run_info.get("tolerance", 0.05)
    passed = (patients.completeness_ok.astype(bool) if "completeness_ok" in patients
              else patients.completeness_gap.abs() <= tolerance)
    valid = patients.loc[passed, ["subject_id", "column"]]
    findings = extreme_bin_findings()
    rows, grid, effects = [], [], []
    for column in needed:
        outcome = parse_column(column)[1]
        accepted = valid.loc[valid.column == column, "subject_id"]
        frame = label_tokens(long_tokens(tokens.loc[tokens.subject_id.isin(accepted)], column,
                                         outcome=outcome), edges=edges)
        listed = [dict(npu=npu, label=label, outcome=outcome)
                  for (npu, label), outcomes in CURVES.items() if outcome in outcomes]
        if listed:
            rows.append(lab_response(frame, listed, counts, within_days=within, draws=draws, seed=seed,
                                     min_count=min_count).pipe(on_scale, column))
        if column in logit:
            every = [dict(npu=npu, label=label, outcome=outcome) for (npu, label) in CURVES]
            grid.append(lab_response(frame, every, counts, within_days=within, draws=draws, seed=seed,
                                     min_count=min_count).pipe(on_scale, column))
            specs = [{**f, "outcome": outcome, "expected": (f.get("expected") or {}).get(outcome)}
                     for f in findings]
            effects.append(concept_effects(frame, specs, counts, draws=draws, seed=seed,
                                           min_count=min_count).pipe(on_scale, column))
        print(f"done {column}", flush=True)
    tables = {"attribution_lab_response_curves_20261202.csv": pd.concat(rows, ignore_index=True),
              "attribution_lab_response_all_outcomes_20261202.csv": pd.concat(grid, ignore_index=True),
              "attribution_concepts_extreme_bin_20261202.csv": pd.concat(effects, ignore_index=True)}
    out = root / "exports/interpretation_aggregates"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if {c.lower() for c in table.columns} & IDENTIFIERS:
            raise ValueError(f"Identifier column in aggregate output: {name}")
        table.to_csv(out / name, index=False)
    target = out / "download_lab_response_curves_20261202.zip"
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for name in tables:
            archive.write(out / name, name)
        archive.writestr("manifest.json", json.dumps(dict(
            source="final_interpretation/attributions (existing IG; no new explanations)",
            horizon_days=horizon, completeness="exclude (prespecified)", draws=draws,
            seed=seed, min_count=min_count, within_days=within,
            curves={f"{npu} {label}": outcomes for (npu, label), outcomes in CURVES.items()},
            not_explained=missing,
            findings=f"{FINDINGS_CONFIG} with laboratory findings as the extreme bin of each code"), indent=2))
    sys.path.insert(0, str(Path("scripts").resolve()))
    from audit_paper_download_archives import audit_archive
    audit = audit_archive(target)
    if audit["issues"]:
        raise ValueError(f"Archive audit failed: {audit['issues']}")
    print(f"DOWNLOAD: {target}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/cutoff_recovery_20261121"))
    parser.add_argument("--horizon-days", type=int, default=365)
    args = parser.parse_args()
    run(args.root, args.horizon_days)


if __name__ == "__main__":
    main()
