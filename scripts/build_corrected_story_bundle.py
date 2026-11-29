"""Merged held-out bundle for the story main figures from the cutoff-corrected results.

The corrected results are split over two analyses in download_cutoff_recovery.zip:
`paper_registered_00` (cohort-encoder models, pooling ladder, comparators) and
`core_damage` (national and adapted encoders, CORRECTED_*/ADAPTATION_*/ARCHITECTURE_*).
`opera.run.paper_story_figures` reads one bundle with the earlier contrast names, so
this writes one: held-out, seed 42, AUC only (aggregates; no patient-level data).

Each earlier name is bound to its corrected comparison below. Where only the reverse
comparison exists, gain and interval are negated and swapped. Names with no corrected
paired comparison are left out, never assembled from
marginal results. T7 (pooled vs per-task XGBoost) involves only tabular models, which
the cutoff correction did not touch, and is carried from the 20 Nov bundle.

    ~/.cache/opera_scratch/py312/bin/python scripts/build_corrected_story_bundle.py
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REG, CORE, EXT = "paper_registered_00", "core_damage", "paper_registered_01"
# earlier name: (scope, corrected contrast, flip)
ALIASES = {
    "E1": (CORE, "CORRECTED_J_L_VS_J_E", True),        # national − cohort encoder, joint model
    "A1": (CORE, "ADAPTATION_J", False),               # adapted − national, joint model
    "EXT_ARCH_L": (CORE, "ARCHITECTURE_COHORT", False),  # OPERA − joint, cohort encoder
    "EXT_ARCH_EA": (CORE, "ARCHITECTURE_ADAPTED", False),  # OPERA − joint, adapted encoder
    "EXT_J_OA_OWN_L_VS_XP": (CORE, "CORRECTED_J_OA_OWN_L_VS_XP", False),
    "EXT_R_EA_VS_XP": (CORE, "CORRECTED_R_EA_VS_XP", False),
    "EXT_R_EA_VS_X": (CORE, "CORRECTED_R_EA_VS_X", False),
    # Extended comparison (paper_registered_01). R_E and J_E were not affected by the cutoff
    # damage, so their contrasts there agree with the earlier release; E3 involves J_EA and J_L.
    "EXT_ARCH_E": (EXT, "EXT_ARCH_E", False),          # OPERA − joint, national encoder
    "EXT_R_E_VS_XP": (EXT, "EXT_R_E_VS_XP", False),
    "E3": (EXT, "E3", False),                          # adapted − cohort encoder, joint model
}
REG_CONTRASTS = ["P1", "P2", "P3", "P4", "P5", "T3", "T9", "O1", "O7", "OAOWN_J", "OFF_J", "OAOWN_OFF"]
MODELS = {REG: ["S_L", "D_L", "J_L", "X", "J_OA_OWN_L"], CORE: ["J_E", "J_EA", "R_E", "R_EA", "XP"]}
KEEP = ["split", "seed", "contrast", "metric", "horizon_days", "stratum", "stratum_value", "gain",
        "lower", "upper", "n_cells", "n_diseases", "p_value"]


def held_out(frame):
    return frame[(frame.split == "held_out") & (frame.seed == 42) & (frame.metric == "auc")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=REPO / "scratch/download_cutoff_recovery.zip")
    parser.add_argument("--legacy", type=Path,
                        default=REPO / "scratch/download_bundle_20261120_augmented/tables/effect_summaries.csv.gz")
    parser.add_argument("--out", type=Path, default=REPO / "scratch/corrected_results_20261129/story_bundle")
    parser.add_argument("--addons", type=Path, default=REPO / "scratch/download_paper_addons_20261129.zip",
                        help="server add-on package: reliability bins with explicit model ids")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(args.archive)

    effects = {}
    for scope in (REG, CORE, EXT):
        with zf.open(f"{scope}/effect_summaries.csv") as handle:
            effects[scope] = held_out(pd.read_csv(handle, low_memory=False))[KEEP]
    parts = [effects[REG][effects[REG].contrast.isin(REG_CONTRASTS)]]
    for name, (scope, code, flip) in ALIASES.items():
        rows = effects[scope][effects[scope].contrast == code].copy()
        assert len(rows), code
        if flip:
            rows["gain"], rows["lower"], rows["upper"] = -rows.gain, -rows.upper, -rows.lower
        rows["contrast"] = name
        parts.append(rows)
    legacy = held_out(pd.read_csv(args.legacy, low_memory=False))
    parts.append(legacy[legacy.contrast == "T7"][KEEP])
    merged = pd.concat(parts, ignore_index=True)
    merged.to_csv(args.out / "effect_summaries.csv.gz", index=False)

    estimates = []
    for scope, models in MODELS.items():
        with zf.open(f"{scope}/estimates.csv") as handle:
            for chunk in pd.read_csv(handle, chunksize=1_000_000, low_memory=False):
                chunk = held_out(chunk)
                estimates.append(chunk[chunk.model.isin(models)])
    estimates = pd.concat(estimates, ignore_index=True)
    estimates.to_csv(args.out / "estimates.csv.gz", index=False)

    # Calibration (core_damage covers R_EA, J_EA, XP, X) and the definitional task -> outcome-group map.
    # Reliability bins with explicit model ids (R_EA, J_EA, XP, X) come from the add-on package
    # (core_damage results/calibration.csv); without it the reliability panels show as pending.
    with zf.open(f"{CORE}/calibration_summary.csv") as handle:
        cal = pd.read_csv(handle, low_memory=False)
    cal[(cal.split == "held_out") & (cal.seed == 42)].to_csv(args.out / "calibration_summary.csv.gz", index=False)
    # The corrected plot tables label outcomes by display name, so the (definitional) outcome ->
    # group assignment comes from the paper's display-group config, keyed like the result tables.
    import yaml
    config = yaml.safe_load((REPO / "opera/configs/outcome_display_groups_paper_v1.yaml").read_text())
    group_of = {outcome: group for group, outcomes in config.items() for outcome in outcomes}
    cells = cal[["cohort", "outcome"]].drop_duplicates()
    cells["endpoint_group"] = cells.outcome.map(group_of)
    missing = sorted(cells.outcome[cells.endpoint_group.isna()].unique())
    assert not missing, missing
    cells.to_csv(args.out / "contrasts.csv.gz", index=False)
    reliability = None
    if args.addons.exists():
        reliability = "paper_addons_20261129/reliability/calibration.csv.gz"
        with zipfile.ZipFile(args.addons) as addons:
            (args.out / "calibration.csv.gz").write_bytes(addons.read(reliability))

    (args.out / "provenance.json").write_text(json.dumps(dict(
        archive=str(args.archive.relative_to(REPO)), archive_size=args.archive.stat().st_size,
        split="held_out", seed=42, metric="auc", aliases={k: list(v) for k, v in ALIASES.items()},
        registered_contrasts=REG_CONTRASTS, estimate_models=MODELS,
        carried=dict(T7=str(args.legacy.relative_to(REPO))),
        calibration=f"{CORE}/calibration_summary.csv", task_groups="opera/configs/outcome_display_groups_paper_v1.yaml",
        reliability=(f"{args.addons.relative_to(REPO)}:{reliability}" if reliability else None),
        not_available=[] if reliability else ["calibration.csv.gz (reliability bins)"]), indent=2))
    print(f"wrote {len(merged):,} effect rows and {len(estimates):,} estimate rows to {args.out}")


if __name__ == "__main__":
    main()
