"""
Multi-cohort DataModule for OPERA contrastive learning.

Combines subjects from multiple disease cohorts (DLBCL, CLL, MDS, etc.)
into a single contrastive training pool.  Outcome definitions are shared
across cohorts where they exist (e.g. mortality is defined for all),
and cohort-specific where they don't (e.g. treatment_failure may only
be defined for DLBCL).

This is the correct DataModule to use when you want cross-disease
contrastive learning — which is the point of OPERA.  The DAPT-prior
pair weighting (via frozen DAPT embeddings) handles the soft
disease-similarity modulation: patients from different cohorts can
still be contrasted, but their pair weight is proportional to how
similar their full clinical histories are.

Data layout expected on disk
─────────────────────────────
BONSAI_PROCESSED_DATA/
  dlbcl/
    subject_data_train.pt
    subject_data_tuning.pt
    outcomes/
      mortality.parquet          must have: subject_id, split, index_date,
      treatment_failure.parquet     outcome_date, censor_date
  cll/
    subject_data_train.pt
    ...
  mds/
    ...

Config
──────
See opera/configs/contrastive_multicohort.yaml for the expected structure.
"""

from typing import Dict, Literal, Optional
import os
import time
import numpy as np
import pandas as pd
import lightning as L
import torch
from torch.utils.data import DataLoader, ConcatDataset
from opera.modules.datamodules.OutcomeFinetuneDataModule import (
    load_subject_pool,
    resolve_subject_data_paths,
)

from opera.compat.bonsai import filter_subject_data, binarize_outcomes
from opera.functional.outcomes import (
    attach_prediction_censor_abspos,
    filter_outcome_eligibility,
    filter_registry_eligible_outcomes,
    resolve_registry_start_date,
)

from opera.modules.datasets.ContrastiveDataset import ContrastiveDataset
from opera.modules.datamodules.ContrastiveDataModule import contrastive_collate
from opera.modules.datamodules.ContrastiveDataModule import _km_event_time_probabilities
from opera.functional.stratified_sampling import (
    ImportanceWeightedHorizonSampler,
    MinorityEventBatchSampler,
    build_event_aware_batch_sampler,
    build_stratified_sampler,
    log_bucket_stats,
)
from opera.functional.outcome_label_cache import cache_contract, load_or_build_labels


def keep_training_patient(subject_id, fraction: float, seed: int = 0) -> bool:
    """Whether a training patient is in the ``fraction`` subset.

    A hash of (seed, patient) gives each patient a fixed uniform draw, so the
    selection is the same for every outcome, reproducible across runs and
    nested: the 10% subset lies inside the 25% subset, which lies inside 50%.
    Within each disease the expected share is ``fraction``.
    """
    import hashlib

    digest = hashlib.sha256(f"{seed}:{subject_id}".encode()).digest()
    return int.from_bytes(digest[:8], "little") / 2**64 < fraction


def _eligibility_path(data_dir: str, outcome_config: dict):
    raw = outcome_config.get("eligibility_path") or outcome_config.get(
        "eligibility_file"
    )
    if raw in (None, "", "null"):
        return None
    path = os.path.expandvars(str(raw))
    return path if os.path.isabs(path) else os.path.join(data_dir, "outcomes", path)


def _outcome_path(data_dir: str, outcome_config: dict) -> str:
    """Resolve a global/absolute outcome parquet or legacy cohort-local file."""
    raw = (
        outcome_config.get("outcome_path")
        or outcome_config.get("outcome_file")
        or outcome_config.get("filename")
    )
    if raw is None:
        raise ValueError("Outcome config requires outcome_path or outcome_file.")
    path = os.path.expandvars(str(raw))
    return path if os.path.isabs(path) else os.path.join(data_dir, "outcomes", path)


def _competing_path(data_dir: str, outcome_config: dict) -> Optional[str]:
    raw = outcome_config.get("competing_outcome_path") or outcome_config.get(
        "competing_outcome_file"
    )
    if raw in (None, "", "null"):
        return None
    path = os.path.expandvars(str(raw))
    return path if os.path.isabs(path) else os.path.join(data_dir, "outcomes", path)


class NoPatientsInSplit(ValueError):
    """A configured cohort has no patients at all in a split.

    A disease with no patients in the tuning year (NMZL) cannot have its own
    model selected; the paper worker records such fits as not estimable
    instead of failed.
    """


def _read_population(cohort_cfg: dict, data_dir: str) -> pd.DataFrame:
    path = cohort_cfg.get(
        "population_file", os.path.join(data_dir, "population_full.csv")
    )
    path = os.path.expandvars(str(path))
    population = (
        pd.read_parquet(path)
        if path.lower().endswith((".parquet", ".pq"))
        else pd.read_csv(path)
    )
    col, value = cohort_cfg.get("cohort_fine_col"), cohort_cfg.get("cohort_fine_value")
    if bool(col) != bool(value):
        raise ValueError(
            "cohort_fine_col and cohort_fine_value must be provided together."
        )
    if col:
        if col not in population:
            raise ValueError(f"Membership column {col!r} is absent from {path}.")
        population = population[population[col].astype(str) == str(value)].copy()
    if population.empty:
        raise ValueError(
            f"No membership rows remain for configured cohort {cohort_cfg!r}."
        )
    return population


def _filter_membership(
    frame: pd.DataFrame, cohort_cfg: dict, data_dir: str
) -> pd.DataFrame:
    return frame[
        frame["subject_id"].isin(_read_population(cohort_cfg, data_dir)["subject_id"])
    ].copy()


def compute_pooled_sorted_event_times(
    cohort_configs: Dict[str, dict],
    outcome_configs: Dict[str, dict],
    split: str = "train",
) -> Dict[str, torch.Tensor]:
    """
    Aggregate observed event times from all cohorts for each outcome.

    Legacy helper returning unweighted pooled event-time locations. New OPERA
    runs should prefer ``compute_pooled_event_time_probability_grids`` so the
    contrastive loss receives Kaplan-Meier event-time masses.
    """
    pooled: Dict[str, list] = {name: [] for name in outcome_configs}

    for cohort_name, cohort_cfg in cohort_configs.items():
        data_dir = cohort_cfg["data_dir"]
        for name, ocfg in outcome_configs.items():
            if name in set(cohort_cfg.get("exclude_outcomes", [])):
                continue
            if not (
                ocfg.get("outcome_path")
                or ocfg.get("outcome_file")
                or ocfg.get("filename")
            ):
                continue
            path = _outcome_path(data_dir, ocfg)
            if not os.path.exists(path):
                continue
            try:
                df = pd.read_parquet(path)
                df = _filter_membership(df, cohort_cfg, data_dir)
                df = filter_outcome_eligibility(
                    df,
                    _eligibility_path(data_dir, ocfg),
                    cohort=cohort_name,
                    outcome_name=name,
                    eligibility_scope="ascertainment",
                )
                split_df = df[df["split"] == split].copy()
                if {"event", "time_days"}.issubset(split_df.columns):
                    pooled[name].extend(
                        split_df.loc[split_df["event"] == 1, "time_days"]
                        .dropna()
                        .astype(float)
                        .tolist()
                    )
                    continue
                df = attach_prediction_censor_abspos(df)
                df = filter_registry_eligible_outcomes(
                    df,
                    resolve_registry_start_date(cohort_cfg, ocfg),
                    cohort=cohort_cfg.get("name"),
                    outcome_name=name,
                )
                split_df = df[df["split"] == split].copy()
                competing_df = None
                competing_path = _competing_path(data_dir, ocfg)
                if competing_path:
                    if os.path.exists(competing_path):
                        competing_df = pd.read_parquet(competing_path)
                outcomes = binarize_outcomes(
                    split_df,
                    n_hours_start_include=ocfg["n_hours_start_include"],
                    n_hours_end_include=ocfg.get("n_hours_end_include"),
                    competing_event_df=competing_df,
                )
                pooled[name].extend(
                    record["time_days"]
                    for record in outcomes.values()
                    if record.get("event") == 1
                )
            except (KeyError, OSError, ValueError):
                continue

    return {
        name: torch.tensor(sorted(times), dtype=torch.float32)
        for name, times in pooled.items()
    }


def compute_pooled_event_time_probability_grids(
    cohort_configs: Dict[str, dict],
    outcome_configs: Dict[str, dict],
    split: str = "train",
    require_all_configured_cells: bool = False,
) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Aggregate KM-adjusted event-time locations and primary-event masses."""
    pooled: Dict[str, list] = {name: [] for name in outcome_configs}

    for cohort_name, cohort_cfg in cohort_configs.items():
        data_dir = cohort_cfg["data_dir"]
        for name, ocfg in outcome_configs.items():
            if name in set(cohort_cfg.get("exclude_outcomes", [])):
                continue
            if not (
                ocfg.get("outcome_path")
                or ocfg.get("outcome_file")
                or ocfg.get("filename")
            ):
                if require_all_configured_cells:
                    raise ValueError(
                        f"Configured outcome {name!r} has no outcome_file for "
                        f"cohort {cohort_name!r}."
                    )
                continue
            path = _outcome_path(data_dir, ocfg)
            if not os.path.exists(path):
                if require_all_configured_cells:
                    raise FileNotFoundError(
                        f"Configured outcome {name!r} is missing for cohort "
                        f"{cohort_name!r}: {path}"
                    )
                continue
            try:
                df = pd.read_parquet(path)
                df = _filter_membership(df, cohort_cfg, data_dir)
                df = filter_outcome_eligibility(
                    df,
                    _eligibility_path(data_dir, ocfg),
                    cohort=cohort_name,
                    outcome_name=name,
                    eligibility_scope="ascertainment",
                )
                df = attach_prediction_censor_abspos(df)
                df = filter_registry_eligible_outcomes(
                    df,
                    resolve_registry_start_date(cohort_cfg, ocfg),
                    cohort=cohort_cfg.get("name"),
                    outcome_name=name,
                )
                split_df = df[df["split"] == split].copy()
                competing_df = None
                competing_path = _competing_path(data_dir, ocfg)
                if competing_path:
                    if os.path.exists(competing_path):
                        competing_df = pd.read_parquet(competing_path)
                    elif require_all_configured_cells:
                        raise FileNotFoundError(
                            f"Configured competing outcome for {name!r} is missing "
                            f"for cohort {cohort_name!r}: {competing_path}"
                        )
                outcomes = binarize_outcomes(
                    split_df,
                    n_hours_start_include=ocfg["n_hours_start_include"],
                    n_hours_end_include=ocfg.get("n_hours_end_include"),
                    competing_event_df=competing_df,
                )
                pooled[name].extend(outcomes.values())
            except (KeyError, OSError, ValueError) as exc:
                raise RuntimeError(
                    f"Failed to construct pooled event-time grid for "
                    f"outcome {name!r} in cohort {cohort_name!r}: {exc}"
                ) from exc

    time_grids: Dict[str, torch.Tensor] = {}
    prob_grids: Dict[str, torch.Tensor] = {}
    for name, records in pooled.items():
        times, probs = _km_event_time_probabilities(list(records))
        time_grids[name] = times
        prob_grids[name] = probs
    return time_grids, prob_grids


def compute_pooled_class_counts(
    cohort_configs: Dict[str, dict],
    outcome_configs: Dict[str, dict],
    split: str = "train",
    require_min_followup: bool = True,
    require_all_configured_cells: bool = False,
) -> Dict[str, Dict[str, int]]:
    """Count pooled positive/negative labels per outcome after eligibility.

    These counts feed prevalence-aware joint fine-tuning. They intentionally
    use the same outcome loading, eligibility, registry, competing-event, and
    binarization path as contrastive training so task weighting is based on
    the exact labels the model sees.
    """
    counts: Dict[str, Dict[str, int]] = {
        name: {"positive": 0, "negative": 0} for name in outcome_configs
    }

    for cohort_name, cohort_cfg in cohort_configs.items():
        data_dir = cohort_cfg["data_dir"]
        outcomes_dir = os.path.join(data_dir, "outcomes")
        for name, ocfg in outcome_configs.items():
            filename = ocfg.get("outcome_file") or ocfg.get("filename")
            if filename is None:
                if require_all_configured_cells:
                    raise ValueError(
                        f"Configured outcome {name!r} has no outcome_file for "
                        f"cohort {cohort_name!r}."
                    )
                continue
            path = os.path.join(outcomes_dir, filename)
            if not os.path.exists(path):
                if require_all_configured_cells:
                    raise FileNotFoundError(
                        f"Configured outcome {name!r} is missing for cohort "
                        f"{cohort_name!r}: {path}"
                    )
                continue
            try:
                df = pd.read_parquet(path)
                df = filter_outcome_eligibility(
                    df,
                    _eligibility_path(data_dir, ocfg),
                    cohort=cohort_name,
                    outcome_name=name,
                )
                df = attach_prediction_censor_abspos(df)
                df = filter_registry_eligible_outcomes(
                    df,
                    resolve_registry_start_date(cohort_cfg, ocfg),
                    cohort=cohort_name,
                    outcome_name=name,
                )
                split_df = df[df["split"] == split].copy()
                if split_df.empty:
                    if require_all_configured_cells:
                        raise ValueError(
                            f"Configured outcome {name!r} has no eligible rows for "
                            f"cohort {cohort_name!r}, split {split!r}."
                        )
                    continue
                competing_df = None
                competing_file = ocfg.get("competing_outcome_file")
                if competing_file:
                    competing_path = os.path.join(outcomes_dir, competing_file)
                    if os.path.exists(competing_path):
                        competing_df = pd.read_parquet(competing_path)
                    elif require_all_configured_cells:
                        raise FileNotFoundError(
                            f"Configured competing outcome for {name!r} is missing "
                            f"for cohort {cohort_name!r}: {competing_path}"
                        )
                records = binarize_outcomes(
                    split_df,
                    n_hours_start_include=ocfg["n_hours_start_include"],
                    n_hours_end_include=ocfg.get("n_hours_end_include"),
                    require_min_followup=require_min_followup,
                    competing_event_df=competing_df,
                )
            except (KeyError, OSError, ValueError) as exc:
                raise RuntimeError(
                    f"Failed to count labels for outcome {name!r} in cohort "
                    f"{cohort_name!r}: {exc}"
                ) from exc

            for record in records.values():
                label = int(record["label"])
                if label == 1:
                    counts[name]["positive"] += 1
                elif label == 0:
                    counts[name]["negative"] += 1

    return counts


class MultiCohortContrastiveDataModule(L.LightningDataModule):
    """
    Parameters
    ----------
    cohort_configs : dict
        Mapping from cohort_name -> dict with keys:
            - data_dir : str        path to cohort's processed data folder
            - population_file : str  path to population CSV (optional,
                                    defaults to data_dir/population_full.csv)

    outcome_configs : dict
        Mapping from outcome_name -> dict with keys:
            - outcome_file : str parquet filename within each cohort's
                                 outcomes/ subdirectory (e.g. "mortality.parquet")
                                 Legacy configs may use "filename".
            - n_hours_start_include : int
            - n_hours_end_include   : int | null

        An outcome that does not exist for a given cohort simply contributes
        no pairs for that cohort's patients on that outcome dimension.

    predict_token_id : int
    batch_size, num_workers : int
    """

    def __init__(
        self,
        cohort_configs: Dict[str, dict],
        outcome_configs: Dict[str, dict],
        predict_token_id: int,
        batch_size: int,
        num_workers: int,
        require_min_followup_train: bool = False,
        require_min_followup_val: bool = False,
        require_all_configured_cells: bool = False,
        eligibility_scope: str = "ascertainment",
        max_len: int = 8192,
        batch_sampling: Optional[Dict[str, object]] = None,
        logical_batch_size: Optional[int] = None,
        logical_val_batch_size: Optional[int] = None,
        numeric_value_control: str = "observed",
        fine_names: Optional[list[str]] = None,
        fine_column: str = "cohort_fine",
        outcome_label_cache_dir: Optional[str] = None,
        train_patient_fraction: float = 1.0,
        train_fraction_seed: int = 0,
        censoring_weights: str = "none",
        censoring_horizons_days: Optional[list] = None,
        censoring_group_column: str = "cohort_fine",
    ):
        super().__init__()
        # Exploratory IPCW training (docs/IPCW_TRAINING_CHECK_20261129.md).
        self.censoring_weights = str(censoring_weights or "none").lower()
        if self.censoring_weights not in {"none", "ipcw"}:
            raise ValueError("censoring_weights must be 'none' or 'ipcw'")
        if self.censoring_weights == "ipcw" and not censoring_horizons_days:
            raise ValueError("IPCW training needs the horizon grid")
        self.censoring_horizons_days = [float(h) for h in (censoring_horizons_days or [])]
        self.censoring_group_column = censoring_group_column
        self.censoring_weight_summary = []
        if not 0 < float(train_patient_fraction) <= 1:
            raise ValueError("train_patient_fraction must be in (0, 1]")
        # Data-efficiency runs keep a fixed share of training patients; tuning
        # and held-out patients are never subsampled.
        self.train_patient_fraction = float(train_patient_fraction)
        self.train_fraction_seed = int(train_fraction_seed)
        self.cohort_configs = cohort_configs
        # Sorting makes the mapping deterministic across Hydra/YAML ordering and
        # checkpoint reconstruction. These names are the configured
        # cohort_grouped disease groups in the production registry.
        self.cohort_names = sorted(str(name) for name in cohort_configs)
        self.cohort_to_index = {
            name: index for index, name in enumerate(self.cohort_names)
        }
        self.fine_names = tuple(sorted(fine_names or ()))
        self.fine_to_index = {name: i for i, name in enumerate(self.fine_names)}
        self.fine_column = fine_column
        self._physical_subject_pools: dict[tuple[str, ...], list[dict]] = {}
        self._population_by_cohort: dict[str, pd.DataFrame] = {}
        self.outcome_configs = outcome_configs
        self.predict_token_id = predict_token_id
        self.batch_size = batch_size
        self.logical_batch_size = int(logical_batch_size or batch_size)
        self.logical_val_batch_size = int(logical_val_batch_size or batch_size)
        if self.logical_batch_size < self.batch_size:
            raise ValueError("logical_batch_size must be at least batch_size.")
        if self.logical_val_batch_size < self.batch_size:
            raise ValueError("logical_val_batch_size must be at least batch_size.")
        self.num_workers = num_workers
        self.require_min_followup_train = require_min_followup_train
        self.require_min_followup_val = require_min_followup_val
        self.require_all_configured_cells = require_all_configured_cells
        if eligibility_scope not in {"final", "ascertainment"}:
            raise ValueError(
                "eligibility_scope must be either 'final' or 'ascertainment'."
            )
        self.eligibility_scope = eligibility_scope
        self.max_len = max_len
        self.batch_sampling = dict(batch_sampling or {})
        self.outcome_names = sorted(outcome_configs.keys())
        self.numeric_value_control = numeric_value_control
        self.outcome_label_cache_dir = outcome_label_cache_dir
        self.train_batch_sampler = None

    # ── Internal helpers ──────────────────────────────────────────────

    def _population_for_cohort(self, cohort_name: str, cohort_cfg: dict, data_dir: str) -> pd.DataFrame:
        if cohort_name not in self._population_by_cohort:
            self._population_by_cohort[cohort_name] = _read_population(cohort_cfg, data_dir)
        return self._population_by_cohort[cohort_name]

    def _load_outcomes_for_cohort(
        self,
        cohort_name: str,
        cohort_cfg: dict,
        data_dir: str,
        split_key: str,
    ) -> Dict[str, Dict[int, dict]]:
        """
        Load all outcome parquets for a single cohort + split.
        Returns an outcome_dict with survival fields where available.
        """
        outcome_dicts: Dict[str, Dict[int, dict]] = {}

        for name, ocfg in self.outcome_configs.items():
            if name in set(cohort_cfg.get("exclude_outcomes", [])):
                outcome_dicts[name] = {}
                continue
            path = _outcome_path(data_dir, ocfg)
            if not os.path.exists(path):
                if self.require_all_configured_cells:
                    raise FileNotFoundError(
                        f"Configured outcome {name!r} is missing for cohort "
                        f"{cohort_name!r}: {path}"
                    )
                # Outcome not available for this cohort — skip silently
                outcome_dicts[name] = {}
                continue

            def build_records() -> Dict[int, dict]:
                df = pd.read_parquet(path)
                population = self._population_for_cohort(cohort_name, cohort_cfg, data_dir)
                df = df[df["subject_id"].isin(population["subject_id"])].copy()
                if self.require_all_configured_cells and not (df["split"] == split_key).any():
                    fine = cohort_cfg.get("cohort_fine_value")
                    raise NoPatientsInSplit(
                        f"Cohort {cohort_name!r}{f' ({fine})' if fine else ''} has no "
                        f"patients in split {split_key!r}."
                    )
                df = filter_outcome_eligibility(
                    df, _eligibility_path(data_dir, ocfg),
                    cohort=cohort_name, outcome_name=name,
                    eligibility_scope=self.eligibility_scope,
                )
                df = attach_prediction_censor_abspos(df)
                df = filter_registry_eligible_outcomes(
                    df, resolve_registry_start_date(cohort_cfg, ocfg),
                    cohort=cohort_name, outcome_name=name,
                )
                split_df = df[df["split"] == split_key].copy()
                if split_df.empty:
                    if self.require_all_configured_cells:
                        raise ValueError(
                            f"Configured outcome {name!r} has no eligible rows for "
                            f"cohort {cohort_name!r}, split {split_key!r}."
                        )
                    return {}
                # Competing deaths remain event=2 rather than administrative censoring.
                competing_df = None
                competing_path = _competing_path(data_dir, ocfg)
                if competing_path:
                    if os.path.exists(competing_path):
                        competing_df = pd.read_parquet(competing_path)
                    elif self.require_all_configured_cells:
                        raise FileNotFoundError(
                            f"Configured competing outcome for {name!r} is missing "
                            f"for cohort {cohort_name!r}: {competing_path}"
                        )
                return binarize_outcomes(
                    split_df,
                    n_hours_start_include=ocfg["n_hours_start_include"],
                    n_hours_end_include=ocfg.get("n_hours_end_include"),
                    require_min_followup=(
                        self.require_min_followup_train
                        if split_key == "train" else self.require_min_followup_val
                    ),
                    competing_event_df=competing_df,
                )

            if self.outcome_label_cache_dir is None:
                outcome_dicts[name] = build_records()
                continue
            population_path = cohort_cfg.get(
                "population_file", os.path.join(data_dir, "population_full.csv")
            )
            contract = cache_contract(
                cohort_name=cohort_name, outcome_name=name, split=split_key,
                cohort_config=cohort_cfg, outcome_config=ocfg,
                eligibility_scope=self.eligibility_scope,
                require_min_followup=(
                    self.require_min_followup_train
                    if split_key == "train" else self.require_min_followup_val
                ),
                source_paths={
                    "outcome": path, "population": population_path,
                    "eligibility": _eligibility_path(data_dir, ocfg),
                    "competing": _competing_path(data_dir, ocfg),
                },
            )
            outcome_dicts[name] = load_or_build_labels(
                self.outcome_label_cache_dir, contract, build_records,
            )

        return outcome_dicts

    def _build_dataset_for_cohort(
        self,
        cohort_name: str,
        cohort_cfg: dict,
        split: Literal["train", "tuning", "held_out"],
    ) -> Optional[ContrastiveDataset]:
        """Load subjects + outcomes for one cohort, return dataset or None."""
        if split not in ("train", "tuning", "held_out"):
            raise ValueError(
                "_build_dataset_for_cohort only accepts split='train', "
                f"'tuning', or 'held_out'; got {split!r}."
            )
        data_dir = cohort_cfg["data_dir"]
        subject_paths = resolve_subject_data_paths(
            data_dir, cohort_cfg.get("subject_data_paths")
        )
        if not subject_paths:
            if self.require_all_configured_cells:
                raise FileNotFoundError(
                    f"Configured cohort {cohort_name!r} has no physical "
                    f"subject-data files under {data_dir}."
                )
            print(f"  [{cohort_name}] Missing physical subject data, skipping.")
            return None

        population = self._population_for_cohort(cohort_name, cohort_cfg, data_dir)
        fine_index_by_subject = None
        if self.fine_names:
            if self.fine_column not in population:
                raise ValueError(
                    f"Fine disease column {self.fine_column!r} is absent from "
                    f"membership for {cohort_name!r}."
                )
            identities = population[["subject_id", self.fine_column]].drop_duplicates()
            if identities["subject_id"].duplicated().any():
                raise ValueError("A subject has conflicting fine disease identities")
            unknown = set(identities[self.fine_column].dropna().astype(str)) - set(self.fine_names)
            if unknown:
                raise ValueError(f"Unconfigured fine disease identities: {sorted(unknown)}")
            fine_index_by_subject = {
                row.subject_id: self.fine_to_index.get(str(getattr(row, self.fine_column)), -1)
                for row in identities.itertuples(index=False)
            }

        pool_key = tuple(subject_paths)
        if pool_key not in self._physical_subject_pools:
            self._physical_subject_pools[pool_key] = load_subject_pool(subject_paths)
        subjects = self._physical_subject_pools[pool_key]
        subjects = filter_subject_data(subjects, population["subject_id"])

        split_key = split
        outcome_dicts = self._load_outcomes_for_cohort(
            cohort_name,
            cohort_cfg,
            data_dir,
            split_key,
        )

        # Keep only subjects with at least one outcome
        valid_sids: set = set()
        for od in outcome_dicts.values():
            valid_sids.update(od.keys())

        subjects = [s for s in subjects if s["subject_id"] in valid_sids]
        if split == "train" and self.train_patient_fraction < 1:
            before = len(subjects)
            subjects = [s for s in subjects
                        if keep_training_patient(s["subject_id"], self.train_patient_fraction,
                                                 self.train_fraction_seed)]
            print(f"  [{cohort_name}] training fraction {self.train_patient_fraction:g}: "
                  f"{len(subjects)} of {before} patients")
        if not subjects:
            print(
                f"  [{cohort_name}] No subjects with outcomes for split={split}, skipping."
            )
            return None

        background_length = int((subjects[0]["segment"] == 0).sum())

        n_outcomes_present = sum(1 for od in outcome_dicts.values() if len(od) > 0)
        print(
            f"  [{cohort_name}] split={split}: "
            f"{len(subjects)} subjects, "
            f"{n_outcomes_present}/{len(self.outcome_names)} outcomes present"
        )

        return ContrastiveDataset(
            subjects,
            outcome_dicts=outcome_dicts,
            predict_token_id=self.predict_token_id,
            background_length=background_length,
            max_len=self.max_len,
            numeric_value_control=self.numeric_value_control,
            cohort_index=self.cohort_to_index[cohort_name],
            fine_index_by_subject=fine_index_by_subject,
        )

    # ── Lightning interface ───────────────────────────────────────────

    def setup(self, stage: Literal["fit", "test", "predict"]):
        if stage != "fit":
            raise NotImplementedError(f"Stage {stage} not supported.")
        if hasattr(self, "train_dataset"):
            return

        setup_started = time.perf_counter()
        print("Loading multi-cohort contrastive datasets...")
        train_datasets, val_datasets = [], []
        train_cohort_names: list[str] = []

        for cohort_name, cohort_cfg in self.cohort_configs.items():
            train_ds = self._build_dataset_for_cohort(cohort_name, cohort_cfg, "train")
            val_ds = self._build_dataset_for_cohort(cohort_name, cohort_cfg, "tuning")
            if train_ds:
                train_datasets.append(train_ds)
                train_cohort_names.append(cohort_name)
            if val_ds:
                val_datasets.append(val_ds)

        if not train_datasets:
            raise RuntimeError("No training data loaded across any cohort.")

        self.train_dataset = ConcatDataset(train_datasets)
        self.val_dataset = ConcatDataset(val_datasets) if val_datasets else None

        # Diagnostic-only: which cohort each pooled training index came from.
        # Never influences sampling probability — see EventAwareSurvivalBatchSampler
        # and OPERA_EXPERIMENTS.md for why cohort-aware oversampling was deliberately
        # deferred pending real coverage numbers from this diagnostic.
        self.train_cohort_labels = np.repeat(
            train_cohort_names, [len(ds) for ds in train_datasets]
        )

        total_train = sum(len(d) for d in train_datasets)
        total_val = sum(len(d) for d in val_datasets) if val_datasets else 0
        print(
            f"Multi-cohort contrastive dataset ready: "
            f"{total_train} train / {total_val} val subjects "
            f"across {len(train_datasets)} cohorts"
        )

        print(
            log_bucket_stats(
                self.train_dataset,
                self.outcome_names,
                batch_size=self.batch_size,
            )
        )
        if self.censoring_weights == "ipcw":
            self._attach_censoring_weights(train_datasets, train_cohort_names)
        self._setup_train_sampling()
        print(f"Multi-cohort data setup seconds: {time.perf_counter() - setup_started:.1f}")

    def _attach_censoring_weights(self, datasets, cohort_names) -> None:
        """Per-(patient, horizon) IPCW weights on the training datasets only.

        Kaplan-Meier censoring is estimated on training patients only, by
        disease (``censoring_group_column`` of the membership file, the fine
        disease used as the evaluation cell; the cohort if absent) and outcome,
        mirroring the cif_ipcw evaluation, which estimates it by disease,
        outcome and split. Tuning and held-out datasets get no weights, so the
        validation loss and checkpoint selection are unchanged.
        """
        from opera.functional.ipcw import horizon_ipcw_weights, summarize_horizon_weights

        self.censoring_weight_summary = []
        for child, cohort_name in zip(datasets, cohort_names):
            population = self._population_by_cohort.get(cohort_name)
            column = self.censoring_group_column
            fine = {}
            if population is not None and column in population:
                fine = dict(zip(population.subject_id, population[column]))
            groups = np.asarray([
                str(fine[s["subject_id"]]) if pd.notna(fine.get(s["subject_id"])) else str(cohort_name)
                for s in child.subjects
            ], dtype=object)
            weights = {}
            for name in child.outcome_names:
                times, events = child.survival_arrays(name)
                weights[name] = horizon_ipcw_weights(
                    times, events, self.censoring_horizons_days, groups
                ).astype(np.float32)
                for group in sorted(set(groups)):
                    rows = groups == group
                    for index, horizon in enumerate(self.censoring_horizons_days):
                        self.censoring_weight_summary.append({
                            "cohort": cohort_name, "group": group, "outcome": name,
                            "horizon_days": horizon,
                            **summarize_horizon_weights(weights[name][rows, index]),
                        })
            child.censoring_weights = weights
        print(f"IPCW training weights attached for {len(datasets)} training cohorts "
              f"at horizons {self.censoring_horizons_days}")

    def _setup_train_sampling(self) -> None:
        sampler_type = str(self.batch_sampling.get("type", "event_aware")).lower()
        if sampler_type == "ipw_event_horizon_bce":
            self.train_batch_sampler = None
            self.train_sampler = ImportanceWeightedHorizonSampler(
                self.train_dataset,
                self.outcome_names,
                batch_size=self.logical_batch_size,
                horizons_days=self.batch_sampling["horizons_days"],
                event_fraction=float(self.batch_sampling.get("event_fraction", 0.5)),
                min_unique_events=int(self.batch_sampling.get("min_unique_events", 10)),
                min_unique_controls=int(self.batch_sampling.get("min_unique_controls", 20)),
                seed=int(self.batch_sampling.get("seed", 42)),
            )
            offset = 0
            for child in self.train_dataset.datasets:
                end = offset + len(child)
                child.sampling_weights = self.train_sampler.importance_weights[offset:end]
                offset = end
            if offset != len(self.train_sampler.importance_weights):
                raise ValueError("Importance weights do not align with training patients")
            print(self.train_sampler.summary())
            return
        if sampler_type == "minority_event_horizon_bce":
            self.train_sampler = None
            self.train_batch_sampler = MinorityEventBatchSampler(
                self.train_dataset,
                self.outcome_names,
                batch_size=self.logical_batch_size,
                horizon_days=float(self.batch_sampling.get("horizon_days", 365)),
                min_unique_events=int(self.batch_sampling.get("min_unique_events", 50)),
                min_unique_controls=int(self.batch_sampling.get("min_unique_controls", 50)),
                event_slots_per_batch=int(self.batch_sampling.get("event_slots_per_batch", 4)),
                max_draws_per_patient=int(self.batch_sampling.get("max_draws_per_patient", 2)),
                seed=int(self.batch_sampling.get("seed", 0)),
            )
            print(self.train_batch_sampler.summary())
            return
        if sampler_type in {"weighted", "stratified", "legacy"}:
            self.train_batch_sampler = None
            self.train_sampler = build_stratified_sampler(
                self.train_dataset,
                self.outcome_names,
                n_quantiles=int(self.batch_sampling.get("n_quantiles", 4)),
            )
            return
        if sampler_type in {"none", "random"}:
            self.train_batch_sampler = None
            self.train_sampler = None
            return
        if sampler_type not in {"event_aware", "survival_event_aware"}:
            raise ValueError(f"Unknown contrastive batch sampler: {sampler_type!r}")

        self.train_sampler = None
        min_valid = self.batch_sampling.get("min_valid_per_batch")
        batches_per_epoch = self.batch_sampling.get("batches_per_epoch")
        logical_batch_size = int(
            getattr(self, "logical_batch_size", self.batch_size)
        )
        self.train_batch_sampler = build_event_aware_batch_sampler(
            self.train_dataset,
            self.outcome_names,
            batch_size=logical_batch_size,
            n_quantiles=int(self.batch_sampling.get("n_quantiles", 4)),
            min_events_per_batch=int(
                self.batch_sampling.get("min_events_per_batch", 4)
            ),
            min_valid_per_batch=None if min_valid is None else int(min_valid),
            min_unique_events_for_focus=int(
                self.batch_sampling.get("min_unique_events_for_focus", 1)
            ),
            min_unique_valid_for_focus=int(
                self.batch_sampling.get("min_unique_valid_for_focus", 4)
            ),
            batches_per_epoch=(
                None if batches_per_epoch is None else int(batches_per_epoch)
            ),
            seed=int(self.batch_sampling.get("seed", 0)),
            cohort_labels=self.train_cohort_labels,
        )
        print(self.train_batch_sampler.summary())

    def train_dataloader(self):
        from functools import partial
        from opera.modules.datamodules.ContrastiveDataModule import logical_contrastive_collate

        collate = contrastive_collate
        loader_batch_size = self.batch_size
        logical_batch_size = int(
            getattr(self, "logical_batch_size", self.batch_size)
        )
        if logical_batch_size > self.batch_size:
            loader_batch_size = logical_batch_size
            collate = partial(
                logical_contrastive_collate, physical_batch_size=self.batch_size
            )
        if self.train_batch_sampler is not None:
            return DataLoader(
                self.train_dataset,
                num_workers=self.num_workers,
                pin_memory=True,
                persistent_workers=self.num_workers > 0,
                batch_sampler=self.train_batch_sampler,
                collate_fn=collate,
            )
        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_size=loader_batch_size,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            # A fine-disease specialist can have fewer eligible training
            # patients than the pooled model's logical batch size. Dropping
            # that only batch would silently produce zero training steps.
            # Preserve the original drop-last policy whenever a full logical
            # batch is available, so existing pooled/CLL runs are unchanged.
            drop_last=len(self.train_dataset) >= loader_batch_size,
            sampler=self.train_sampler,
            shuffle=self.train_sampler is None,
            collate_fn=collate,
        )

    def val_dataloader(self):
        if self.val_dataset is None:
            return None
        from functools import partial
        from opera.modules.datamodules.ContrastiveDataModule import logical_contrastive_collate
        collate = contrastive_collate
        if self.logical_val_batch_size > self.batch_size:
            collate = partial(logical_contrastive_collate, physical_batch_size=self.batch_size)
        return DataLoader(
            self.val_dataset,
            num_workers=self.num_workers,
            batch_size=self.logical_val_batch_size,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            drop_last=False,
            shuffle=False,
            collate_fn=collate,
        )
