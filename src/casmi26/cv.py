"""Zero-leakage molecule/scaffold-grouped CV construction and synthetic-domain leakage audits.

Key design invariants discovered during Enveda CASMI 2026:
1. All splits group by stereochemistry-stripped tautomer `InChIKey[:14]` (`metric_ik14`) so
   tautomers and stereoisomers never leak across train and validation folds.
2. Whole Bemis-Murcko scaffolds held out for hard novel-structure tiers (`Tier2_Enveda180`,
   `Tier3_TrueNovel`) are isolated via a `fold = -2` scaffold buffer so training folds never see
   scaffold-mates of novel test molecules.
3. Crosstabbing `ingest_lib x instrument_type` reveals that virtually all training `timsTOF`
   spectra come from synthetic `enveda-180` (`0 / 182,941` COCONUT overlap); mapping `enveda-180`
   onto the test-time `QTOF` conditioning token poisoned fine-tuned forward simulators (`-0.003` LB).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PUBLIC_REFERENCE_LIBRARIES: frozenset[str] = frozenset(
    {
        "pluskal_ms2",
        "gnps",
        "riken",
        "massbank",
        "mona",
        "spectraverse",
        "msdial",
        "drug_plus",
        "masaryk",
    }
)

REAL_NP_QTOF_LIBRARIES: frozenset[str] = frozenset({"riken", "msdial", "enveda-np-examples"})


@dataclass(frozen=True)
class CVLeakageReport:
    """Result of verifying zero molecule- and scaffold-level leakage across CV folds."""

    passed: bool
    n_train_molecules: int
    n_val_molecules: int
    n_scaffold_buffer: int
    train_val_ik14_overlap: int
    train_heldout_scaffold_overlap: int
    cross_fold_ik14_overlap: int
    cross_fold_scaffold_overlap: int
    e180_in_clean_train: int


def assign_scaffold_grouped_folds(
    catalog: pd.DataFrame,
    val_ik14s: set[str],
    heldout_scaffolds: set[str],
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign deterministic scaffold-grouped folds (`0..n_folds-1`), `-1` (val), `-2` (scaffold buffer).

    Parameters
    ----------
    catalog:
        DataFrame with columns `metric_ik14` and `murcko_scaffold`.
    val_ik14s:
        Held-out validation `metric_ik14` set (assigned `fold = -1`).
    heldout_scaffolds:
        Bemis-Murcko scaffolds held out for novel-scaffold validation tiers; any non-val molecule
        sharing one of these scaffolds receives `fold = -2` (excluded from training).
    n_folds:
        Number of training CV folds.
    seed:
        Deterministic RNG seed for scaffold shuffling.
    """
    required = {"metric_ik14", "murcko_scaffold"}
    missing = required - set(catalog.columns)
    if missing:
        raise ValueError(f"Catalog missing required columns: {sorted(missing)}")
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2.")

    df = catalog.copy()
    non_val_mask = (~df["metric_ik14"].isin(val_ik14s)) & (~df["murcko_scaffold"].isin(heldout_scaffolds))
    train_scaffolds = sorted(df.loc[non_val_mask, "murcko_scaffold"].astype(str).unique().tolist())

    rng = np.random.default_rng(seed)
    rng.shuffle(train_scaffolds)
    scaf_to_fold = {scaf: idx % n_folds for idx, scaf in enumerate(train_scaffolds)}

    folds: list[int] = []
    for ik14, scaf in zip(df["metric_ik14"].astype(str), df["murcko_scaffold"].astype(str), strict=True):
        if ik14 in val_ik14s:
            folds.append(-1)
        elif scaf in heldout_scaffolds:
            folds.append(-2)
        else:
            folds.append(scaf_to_fold[scaf])

    df["fold"] = np.asarray(folds, dtype=np.int32)
    return df


def verify_zero_leakage(
    folded_catalog: pd.DataFrame,
    heldout_scaffolds: set[str] | None = None,
    forbid_library_col: str | None = None,
) -> CVLeakageReport:
    """Assert zero `metric_ik14` and `murcko_scaffold` leakage across train, val, and CV folds."""
    df = folded_catalog
    train_df = df[df["fold"] >= 0]
    val_df = df[df["fold"] == -1]
    buf_df = df[df["fold"] == -2]

    train_iks = set(train_df["metric_ik14"].astype(str))
    val_iks = set(val_df["metric_ik14"].astype(str))
    train_val_overlap = len(train_iks & val_iks)

    scaf_check = set(heldout_scaffolds) if heldout_scaffolds is not None else set()
    train_scafs = set(train_df["murcko_scaffold"].astype(str))
    train_scaf_overlap = len(train_scafs & scaf_check)

    # Check zero molecule or scaffold sharing between distinct training folds (0..K-1)
    ik_folds = train_df.groupby("metric_ik14")["fold"].nunique()
    scaf_folds = train_df.groupby("murcko_scaffold")["fold"].nunique()
    cross_fold_ik = int((ik_folds > 1).sum())
    cross_fold_scaf = int((scaf_folds > 1).sum())

    e180_in_train = 0
    if forbid_library_col is not None and forbid_library_col in train_df.columns:
        e180_in_train = int(train_df[forbid_library_col].astype(bool).sum())

    passed = (
        train_val_overlap == 0
        and train_scaf_overlap == 0
        and cross_fold_ik == 0
        and cross_fold_scaf == 0
        and e180_in_train == 0
    )
    return CVLeakageReport(
        passed=passed,
        n_train_molecules=len(train_df),
        n_val_molecules=len(val_df),
        n_scaffold_buffer=len(buf_df),
        train_val_ik14_overlap=train_val_overlap,
        train_heldout_scaffold_overlap=train_scaf_overlap,
        cross_fold_ik14_overlap=cross_fold_ik,
        cross_fold_scaffold_overlap=cross_fold_scaf,
        e180_in_clean_train=e180_in_train,
    )


def audit_source_instrument_leakage(
    spectra_meta: pd.DataFrame,
    source_col: str = "ingest_lib",
    instrument_col: str = "instrument_type",
    target_instrument: str = "timsTOF",
    synthetic_sources: set[str] | frozenset[str] = frozenset({"enveda-180"}),
) -> dict[str, object]:
    """Crosstab `source x instrument` to flag synthetic-domain collapse on the test instrument.

    In CASMI 2026, `>99%` of training `timsTOF` spectra originated from synthetic `enveda-180`,
    leaving only `enveda-np-examples` (`250` molecules) as real natural-product timsTOF spectra.
    """
    required = {source_col, instrument_col}
    missing = required - set(spectra_meta.columns)
    if missing:
        raise ValueError(f"spectra_meta missing required columns: {sorted(missing)}")

    xtab = pd.crosstab(spectra_meta[source_col], spectra_meta[instrument_col])
    target_rows = spectra_meta[spectra_meta[instrument_col] == target_instrument]
    n_target = len(target_rows)
    if n_target == 0:
        synth_share = 0.0
        real_sources: list[str] = []
    else:
        is_synth = target_rows[source_col].isin(synthetic_sources)
        synth_share = float(is_synth.mean())
        real_sources = sorted(target_rows.loc[~is_synth, source_col].astype(str).unique().tolist())

    return {
        "target_instrument": target_instrument,
        "n_target_instrument_rows": n_target,
        "synthetic_share_on_target_instrument": round(synth_share, 6),
        "poisoning_risk": synth_share >= 0.80,
        "real_sources_on_target_instrument": real_sources,
        "crosstab": xtab.to_dict(),
    }
