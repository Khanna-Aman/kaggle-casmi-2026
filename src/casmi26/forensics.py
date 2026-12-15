"""Post-close Public-vs-Private shake-up forensics across all 77 CASMI 2026 submissions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


@dataclass(frozen=True)
class LedgerSummary:
    """Verified aggregate statistics computed directly from `submissions_ledger.csv`."""

    n_total: int
    n_scored: int
    n_bronze_zone: int
    spearman_all: float
    spearman_all_p: float
    spearman_pub_ge_500: float
    spearman_pub_ge_500_p: float
    spearman_pub_ge_515: float
    spearman_pub_ge_515_p: float
    best_public_id: int
    best_public_score: float
    best_private_id: int
    best_private_score: float
    best_private_public_score: float
    official_private_score: float
    official_private_rank: int
    bronze_cutoff: float
    silver_cutoff: float
    gold_cutoff: float
    rank_1_score: float
    n_teams_private: int


def load_ledger(ledger_path: Path) -> pd.DataFrame:
    """Load the verified CASMI 2026 submission ledger."""
    df = pd.read_csv(ledger_path)
    required = {
        "submission_id",
        "date_utc",
        "wave",
        "track",
        "selected",
        "public_mrr25",
        "private_mrr25",
        "medal_zone",
        "short_label",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Ledger missing required columns: {sorted(missing)}")
    return df


def load_cutoffs(cutoffs_path: Path) -> dict[str, object]:
    """Load Final Private LB medal cutoffs and rank bands."""
    return dict(json.loads(cutoffs_path.read_text(encoding="utf-8")))


def lookup_private_rank_band(
    private_score: float,
    cutoffs: dict[str, object],
) -> dict[str, object]:
    """Map a Private MRR@25 score onto its observed rank band on the finalized 7,424-team board."""
    bands = cutoffs.get("private_score_rank_bands", [])
    if isinstance(bands, list):
        for band in bands:
            if isinstance(band, dict) and abs(float(band["score"]) - float(private_score)) < 1e-6:
                return dict(band)
    return {"score": round(float(private_score), 3), "rank_min": None, "rank_max": None, "medal": "none"}


def _spearman_pair(df: pd.DataFrame) -> tuple[float, float]:
    res = spearmanr(df["public_mrr25"].to_numpy(dtype=float), df["private_mrr25"].to_numpy(dtype=float))
    return float(res.statistic), float(res.pvalue)


def analyze_submission_ledger(
    ledger_path: Path,
    cutoffs_path: Path,
) -> tuple[LedgerSummary, pd.DataFrame]:
    """Compute correlation, wave attribution, and unselected-medal forensics from the CSV ledger."""
    df = load_ledger(ledger_path)
    cutoffs = load_cutoffs(cutoffs_path)

    scored = df.dropna(subset=["public_mrr25", "private_mrr25"]).copy()
    scored["public_mrr25"] = scored["public_mrr25"].astype(float)
    scored["private_mrr25"] = scored["private_mrr25"].astype(float)
    scored["shift"] = scored["private_mrr25"] - scored["public_mrr25"]

    rho_all, p_all = _spearman_pair(scored)
    rho_500, p_500 = _spearman_pair(scored[scored["public_mrr25"] >= 0.500])
    rho_515, p_515 = _spearman_pair(scored[scored["public_mrr25"] >= 0.515])

    best_pub_row = scored.sort_values(["public_mrr25", "private_mrr25"], ascending=[False, False]).iloc[0]
    best_priv_row = scored.sort_values(["private_mrr25", "public_mrr25"], ascending=[False, False]).iloc[0]

    priv_cuts = cutoffs["private_cutoffs"]
    assert isinstance(priv_cuts, dict)
    official = cutoffs["official_result"]
    assert isinstance(official, dict)

    bronze_cut = float(priv_cuts["bronze"]["score"])
    n_bronze = int((scored["private_mrr25"] >= bronze_cut - 1e-9).sum())

    summary = LedgerSummary(
        n_total=len(df),
        n_scored=len(scored),
        n_bronze_zone=n_bronze,
        spearman_all=round(rho_all, 4),
        spearman_all_p=float(p_all),
        spearman_pub_ge_500=round(rho_500, 4),
        spearman_pub_ge_500_p=float(p_500),
        spearman_pub_ge_515=round(rho_515, 4),
        spearman_pub_ge_515_p=float(p_515),
        best_public_id=int(best_pub_row["submission_id"]),
        best_public_score=float(best_pub_row["public_mrr25"]),
        best_private_id=int(best_priv_row["submission_id"]),
        best_private_score=float(best_priv_row["private_mrr25"]),
        best_private_public_score=float(best_priv_row["public_mrr25"]),
        official_private_score=float(official["private_score"]),
        official_private_rank=int(official["private_rank"]),
        bronze_cutoff=bronze_cut,
        silver_cutoff=float(priv_cuts["silver"]["score"]),
        gold_cutoff=float(priv_cuts["gold"]["score"]),
        rank_1_score=float(priv_cuts["rank_1"]["score"]),
        n_teams_private=int(cutoffs["n_teams_private"]),  # type: ignore[call-overload]
    )

    wave_table = (
        scored.groupby("wave", sort=False)
        .agg(
            n_subs=("submission_id", "count"),
            pub_max=("public_mrr25", "max"),
            priv_max=("private_mrr25", "max"),
            priv_mean=("private_mrr25", "mean"),
            mean_shift=("shift", "mean"),
            bronze_hits=("private_mrr25", lambda s: int(np.sum(s >= bronze_cut - 1e-9))),
        )
        .reset_index()
    )
    return summary, wave_table


def format_summary_report(summary: LedgerSummary, wave_table: pd.DataFrame) -> str:
    """Format a compact CLI forensics report."""
    lines = [
        "=== Enveda CASMI 2026 Post-Close Shake-Up Forensics ===",
        f"Teams (Private LB): {summary.n_teams_private:,} | Submissions: {summary.n_total} ({summary.n_scored} scored)",
        (
            f"Cutoffs: #1={summary.rank_1_score:.3f} | Gold={summary.gold_cutoff:.3f} | "
            f"Silver={summary.silver_cutoff:.3f} | Bronze={summary.bronze_cutoff:.3f}"
        ),
        (
            f"Official Final: #{summary.official_private_rank:,} / {summary.n_teams_private:,} "
            f"(Private {summary.official_private_score:.3f}, Public {summary.best_public_score:.3f})"
        ),
        (
            f"Best Unselected: #{summary.best_private_id} "
            f"(Public {summary.best_private_public_score:.3f} -> Private {summary.best_private_score:.3f}, "
            f"Bronze-zone; {summary.n_bronze_zone} total Bronze-zone subs)"
        ),
        (
            f"Public vs Private Spearman rho: all={summary.spearman_all:+.4f} | "
            f"pub>=0.500={summary.spearman_pub_ge_500:+.4f} (p={summary.spearman_pub_ge_500_p:.4f}) | "
            f"pub>=0.515={summary.spearman_pub_ge_515:+.4f} (p={summary.spearman_pub_ge_515_p:.4f})"
        ),
        "",
        "Wave summary (chronological):",
    ]
    for row in wave_table.itertuples(index=False):
        lines.append(
            f"  {row.wave:<30s} n={row.n_subs:2d}  pub_max={row.pub_max:.3f}  "
            f"priv_max={row.priv_max:.3f}  shift={row.mean_shift:+.3f}  bronze={row.bronze_hits}"
        )
    return "\n".join(lines)
