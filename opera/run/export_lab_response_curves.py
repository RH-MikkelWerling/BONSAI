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

from opera.interpretability.attribution_summaries import lab_response, label_tokens, long_tokens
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
    pairs = [(kind, o) for o in sorted(wanted) for kind in ("risk", "logit")
             if column_name(kind, o, horizon) in columns]
    missing = sorted(wanted - {o for _, o in pairs})
    print(f"curves for {len(wanted) - len(missing)} outcomes; not explained: {missing or 'none'}", flush=True)
    needed = [column_name(kind, o, horizon) for kind, o in pairs]
    tokens = read_tokens(input_dir, needed)
    patients = pd.read_parquet(input_dir / "patient_attributions_INTERNAL.parquet")
    patients = patients.loc[patients.column.isin(needed)]
    tolerance = run_info.get("tolerance", 0.05)
    passed = (patients.completeness_ok.astype(bool) if "completeness_ok" in patients
              else patients.completeness_gap.abs() <= tolerance)
    valid = patients.loc[passed, ["subject_id", "column"]]
    rows = []
    for column in needed:
        outcome = parse_column(column)[1]
        accepted = valid.loc[valid.column == column, "subject_id"]
        frame = label_tokens(long_tokens(tokens.loc[tokens.subject_id.isin(accepted)], column,
                                         outcome=outcome), edges=edges)
        tests = [dict(npu=npu, label=label, outcome=outcome)
                 for (npu, label), outcomes in CURVES.items() if outcome in outcomes]
        rows.append(lab_response(frame, tests, counts, within_days=within, draws=draws, seed=seed,
                                 min_count=min_count).pipe(on_scale, column))
        print(f"done {column}", flush=True)
    table = pd.concat(rows, ignore_index=True)
    if {c.lower() for c in table.columns} & IDENTIFIERS:
        raise ValueError("Identifier column in aggregate output")
    out = root / "exports/interpretation_aggregates"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "attribution_lab_response_curves_20261202.csv"
    table.to_csv(csv_path, index=False)
    target = out / "download_lab_response_curves_20261202.zip"
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        archive.write(csv_path, csv_path.name)
        archive.writestr("manifest.json", json.dumps(dict(
            source="final_interpretation/attributions (existing IG; no new explanations)",
            horizon_days=horizon, completeness="exclude (prespecified)", draws=draws,
            seed=seed, min_count=min_count, within_days=within,
            curves={f"{npu} {label}": outcomes for (npu, label), outcomes in CURVES.items()},
            not_explained=missing), indent=2))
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
