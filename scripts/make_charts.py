"""Generate light and dark publication-grade charts from the verified CASMI 2026 ledger.

Inputs:
  - data/submissions_ledger.csv
  - data/private_lb_cutoffs.json

Outputs (in --out-dir, default docs/assets):
  - shakeup-{light,dark}.png
  - cv_vindication-{light,dark}.png
  - wave_attribution-{light,dark}.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "surface": "#ffffff",
        "panel": "#f8fafc",
        "ink": "#191919",
        "ink2": "#5c6470",
        "grid": "#e5e7eb",
        "axis": "#cbd5e1",
        "muted": "#94a3b8",
        "bronze": "#d97706",
        "silver": "#64748b",
        "c2": "#ea580c",
        "selected": "#2563eb",
        "clean": "#0d9488",
        "flood": "#dc2626",
        "accent": "#7c3aed",
    },
    "dark": {
        "surface": "#0d1117",
        "panel": "#161b22",
        "ink": "#f0f6fc",
        "ink2": "#9ca3af",
        "grid": "#262c36",
        "axis": "#484f58",
        "muted": "#6e7681",
        "bronze": "#f59e0b",
        "silver": "#94a3b8",
        "c2": "#fb923c",
        "selected": "#58a6ff",
        "clean": "#2dd4bf",
        "flood": "#f87171",
        "accent": "#c084fc",
    },
}


def _configure_style(c: dict[str, str]) -> None:
    plt.rcParams.update(
        {
            "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 9.5,
            "axes.edgecolor": c["axis"],
            "axes.linewidth": 0.8,
        }
    )


def draw_shakeup(df: pd.DataFrame, cutoffs: dict[str, object], theme: str, out_dir: Path) -> Path:
    """Plot Public vs Private MRR@25 across all 66 competitive submissions (`pub >= 0.500`)."""
    c = THEMES[theme]
    _configure_style(c)

    scored = df.dropna(subset=["public_mrr25", "private_mrr25"]).copy()
    scored["public_mrr25"] = scored["public_mrr25"].astype(float)
    scored["private_mrr25"] = scored["private_mrr25"].astype(float)
    comp = scored[scored["public_mrr25"] >= 0.500].copy()

    rho_res = spearmanr(comp["public_mrr25"].to_numpy(), comp["private_mrr25"].to_numpy())
    rho = float(rho_res.statistic)

    priv_cuts = cutoffs["private_cutoffs"]
    assert isinstance(priv_cuts, dict)
    bronze_cut = float(priv_cuts["bronze"]["score"])
    silver_cut = float(priv_cuts["silver"]["score"])

    fig, ax = plt.subplots(figsize=(9.0, 5.7), dpi=200)
    fig.patch.set_facecolor(c["surface"])
    ax.set_facecolor(c["surface"])

    ax.axhspan(bronze_cut, 0.384, color=c["bronze"], alpha=0.09, zorder=0)
    ax.axhline(bronze_cut, color=c["bronze"], lw=1.2, ls="--", zorder=1)
    ax.axhline(silver_cut, color=c["silver"], lw=1.0, ls=":", zorder=1)
    ax.text(
        0.5003,
        bronze_cut + 0.0005,
        "Bronze cutoff: 0.374 (#742 / 7,424)",
        color=c["bronze"],
        fontsize=8.4,
        fontweight="bold",
    )
    ax.text(0.5003, silver_cut + 0.00045, "Silver cutoff: 0.382 (#371)", color=c["silver"], fontsize=8.2)

    rng = np.random.default_rng(7)
    comp["x_plot"] = comp["public_mrr25"]
    comp["y_plot"] = comp["private_mrr25"]

    is_sel = comp["selected"] == 1
    is_c2 = (comp["track"] == "np_clean_c2_consensus") & (~is_sel)
    is_clean = (comp["track"] == "clean_room") & (~is_sel)
    is_flood = (comp["track"] == "r2_5_external_recall") & (~is_sel)
    is_other = (~is_sel) & (~is_c2) & (~is_clean) & (~is_flood)

    other_df = comp[is_other].copy()
    other_df["x_plot"] = other_df["x_plot"] + rng.uniform(-0.0003, 0.0003, size=len(other_df))
    other_df["y_plot"] = other_df["y_plot"] + rng.uniform(-0.00018, 0.00018, size=len(other_df))

    # Slight deterministic horizontal offset for exact (0.523, 0.375) pair (thu-s3 + fri-s1) so both dots are visible
    c2_df = comp[is_c2].copy()
    dup_mask = c2_df.duplicated(subset=["public_mrr25", "private_mrr25"], keep="first")
    c2_df.loc[dup_mask, "x_plot"] = c2_df.loc[dup_mask, "x_plot"] + 0.00045

    ax.scatter(
        other_df["x_plot"],
        other_df["y_plot"],
        s=32,
        color=c["muted"],
        alpha=0.60,
        lw=0.4,
        edgecolor=c["surface"],
        zorder=2,
        label="Other iterative runs",
    )
    ax.scatter(
        comp.loc[is_flood, "x_plot"],
        comp.loc[is_flood, "y_plot"],
        s=54,
        marker="X",
        color=c["flood"],
        alpha=0.92,
        lw=0.4,
        edgecolor=c["surface"],
        zorder=3,
        label="R2-5 external recall (Sun W1)",
    )
    ax.scatter(
        comp.loc[is_clean, "x_plot"],
        comp.loc[is_clean, "y_plot"],
        s=78,
        marker="*",
        color=c["clean"],
        lw=0.5,
        edgecolor=c["surface"],
        zorder=4,
        label="100% clean-room (0 public fork)",
    )
    ax.scatter(
        c2_df["x_plot"],
        c2_df["y_plot"],
        s=70,
        marker="o",
        color=c["c2"],
        lw=0.85,
        edgecolor=c["surface"],
        zorder=5,
        label="NP-clean MIST/DreaMS + C2 consensus",
    )
    ax.scatter(
        comp.loc[is_sel, "x_plot"],
        comp.loc[is_sel, "y_plot"],
        s=100,
        marker="D",
        color=c["selected"],
        lw=1.3,
        edgecolor=c["surface"],
        zorder=6,
        label="Auto-selected 0.532 twins (official)",
    )

    label_box = dict(boxstyle="round,pad=0.22", facecolor=c["surface"], edgecolor="none", alpha=0.88)

    ax.annotate(
        "Best Private (unselected)\nthu-s2 (C2 k=0.72): 0.528 -> 0.376\n#582 / 7,424 (top 7.8%, Bronze)",
        xy=(0.528, 0.376),
        xytext=(0.5112, 0.3792),
        color=c["ink"],
        fontsize=8.4,
        fontweight="bold",
        va="center",
        bbox=label_box,
        arrowprops=dict(arrowstyle="->", color=c["c2"], lw=1.1, shrinkA=3, shrinkB=6),
    )
    ax.annotate(
        "thu-s3 & fri-s1 (C2 k=0.62)\n0.523 -> 0.375 (Bronze)",
        xy=(0.5228, 0.3750),
        xytext=(0.5015, 0.3712),
        color=c["ink"],
        fontsize=8.2,
        va="center",
        bbox=label_box,
        arrowprops=dict(
            arrowstyle="->",
            color=c["c2"],
            lw=1.0,
            shrinkA=3,
            shrinkB=6,
            connectionstyle="arc3,rad=-0.10",
        ),
    )
    ax.annotate(
        "Official auto-selected twins\n0.532 -> 0.370 (#1,899, 871-tie block)",
        xy=(0.532, 0.370),
        xytext=(0.5142, 0.3704),
        color=c["selected"],
        fontsize=8.2,
        fontweight="bold",
        va="center",
        bbox=label_box,
        arrowprops=dict(arrowstyle="->", color=c["selected"], lw=1.1, shrinkA=3, shrinkB=7),
    )
    ax.annotate(
        "100% clean-room thu-s5\n0.508 -> 0.366 (beat 0.531 fork)",
        xy=(0.508, 0.366),
        xytext=(0.5005, 0.3602),
        color=c["clean"],
        fontsize=8.2,
        fontweight="bold",
        va="center",
        bbox=label_box,
        arrowprops=dict(arrowstyle="->", color=c["clean"], lw=1.0, shrinkA=3, shrinkB=6),
    )
    ax.annotate(
        "0.531 public-fork PB\n0.531 -> 0.364 (-0.167 cliff)",
        xy=(0.531, 0.364),
        xytext=(0.5130, 0.3586),
        color=c["ink2"],
        fontsize=8.1,
        va="center",
        bbox=label_box,
        arrowprops=dict(arrowstyle="->", color=c["ink2"], lw=0.9, shrinkA=3, shrinkB=6),
    )

    ax.set_xlim(0.4985, 0.5345)
    ax.set_ylim(0.3565, 0.3835)
    ax.grid(True, color=c["grid"], lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=c["ink2"], length=0, pad=6)
    ax.set_xlabel("Public leaderboard MRR@25 (31% split, ~124 molecules)", color=c["ink2"], labelpad=8)
    ax.set_ylabel("Final Private leaderboard MRR@25 (69% split, ~276 molecules)", color=c["ink2"], labelpad=8)

    fig.text(
        0.025,
        0.955,
        "Higher Public scores fell behind lower-Public clean-CV consensus models on Private LB",
        color=c["ink"],
        fontsize=12.0,
        fontweight="bold",
    )
    fig.text(
        0.025,
        0.920,
        f"Enveda CASMI 2026: all {len(comp)} competitive submissions (pub >= 0.500; Spearman rho = {rho:+.4f}). Four unselected C2 runs cleared Bronze (0.374).",
        color=c["ink2"],
        fontsize=8.7,
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.135),
        ncol=3,
        frameon=False,
        fontsize=8.3,
        labelcolor=c["ink"],
        handletextpad=0.35,
        columnspacing=1.1,
    )
    fig.subplots_adjust(left=0.095, right=0.97, top=0.80, bottom=0.115)
    out_path = out_dir / f"shakeup-{theme}.png"
    fig.savefig(out_path, facecolor=c["surface"])
    plt.close(fig)
    return out_path


def draw_cv_vindication(cutoffs: dict[str, object], theme: str, out_dir: Path) -> Path:
    """Three-panel comparison: Clean Offline CV vs Tiny Public LB (inverted) vs Final Private LB."""
    c = THEMES[theme]
    _configure_style(c)

    ladder = cutoffs["cv_vindication_ladder"]
    assert isinstance(ladder, list)
    labels = ["k = 1.00\n(unanimous)", "k = 0.72\n(thu-s2)", "k = 0.62\n(thu-s3)", "Free R1\n(thu-s4)"]
    x = np.arange(len(labels))

    np139 = [float(r["np139_mrr25"]) for r in ladder]
    npex = [float(r["npex121_mrr25"]) for r in ladder]
    pub = [float(r["public_mrr25"]) for r in ladder]
    priv = [float(r["private_mrr25"]) for r in ladder]

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.4), dpi=200)
    fig.patch.set_facecolor(c["surface"])

    # Panel 1: Offline clean NP benchmarks
    ax = axes[0]
    ax.set_facecolor(c["surface"])
    ax.plot(x, np139, marker="o", lw=2.2, ms=7, color=c["clean"], label="NP139 (OOD)")
    ax.plot(x, npex, marker="s", lw=2.2, ms=6.5, color=c["accent"], ls="--", label="NPex121 (timsTOF)")
    for xi, y1, y2 in zip(x, np139, npex, strict=True):
        ax.text(xi, y1 + 0.008, f"{y1:.3f}", ha="center", va="bottom", color=c["clean"], fontsize=8.0, fontweight="bold")
        ax.text(xi, y2 - 0.011, f"{y2:.3f}", ha="center", va="top", color=c["accent"], fontsize=8.0)
    ax.set_title("1. Clean Offline CV\n(peaked at k=0.62 / 0.72)", color=c["ink"], fontsize=9.8, fontweight="bold", pad=10)
    ax.set_ylim(0.325, 0.495)
    ax.set_ylabel("MRR@25", color=c["ink2"])
    ax.legend(loc="lower right", frameon=False, fontsize=7.8, labelcolor=c["ink"])

    # Panel 2: Tiny Public LB (mirage)
    ax = axes[1]
    ax.set_facecolor(c["surface"])
    ax.plot(x, pub, marker="o", lw=2.2, ms=7, color=c["flood"])
    pub_offsets = [(-0.0014, "top"), (0.0011, "bottom"), (0.0011, "bottom"), (0.0012, "bottom")]
    for xi, yp, (dy, va) in zip(x, pub, pub_offsets, strict=True):
        ax.text(xi, yp + dy, f"{yp:.3f}", ha="center", va=va, color=c["flood"], fontsize=8.2, fontweight="bold")
    ax.axhline(0.531, color=c["muted"], lw=1.0, ls=":")
    ax.text(3.22, 0.5315, "0.531 PB", ha="right", color=c["muted"], fontsize=7.8)
    ax.set_title("2. Tiny Public LB (~124 mols)\n(monotonically inverted)", color=c["flood"], fontsize=9.8, fontweight="bold", pad=10)
    ax.set_ylim(0.509, 0.536)

    # Panel 3: Final Private LB (vindication)
    ax = axes[2]
    ax.set_facecolor(c["surface"])
    ax.axhspan(0.374, 0.3792, color=c["bronze"], alpha=0.11, zorder=0)
    ax.axhline(0.374, color=c["bronze"], lw=1.2, ls="--", zorder=1)
    ax.text(-0.26, 0.37445, "Bronze 0.374", ha="left", color=c["bronze"], fontsize=7.8, fontweight="bold")
    ax.axhline(0.364, color=c["muted"], lw=1.0, ls=":")
    ax.text(3.22, 0.3644, "0.531 fork (0.364)", ha="right", color=c["muted"], fontsize=7.6)
    ax.plot(x, priv, marker="o", lw=2.4, ms=7.5, color=c["c2"], zorder=4)
    priv_offsets = [(-0.0009, "top"), (0.00075, "bottom"), (0.00075, "bottom"), (-0.00095, "top")]
    for xi, yv, (dy, va) in zip(x, priv, priv_offsets, strict=True):
        ax.text(xi, yv + dy, f"{yv:.3f}", ha="center", va=va, color=c["c2"], fontsize=8.3, fontweight="bold")
    ax.set_title("3. Final Private LB (~276 mols)\n(vindicated offline CV)", color=c["c2"], fontsize=9.8, fontweight="bold", pad=10)
    ax.set_ylim(0.362, 0.3792)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8, color=c["ink2"])
        ax.set_xlim(-0.38, 3.38)
        ax.grid(True, axis="y", color=c["grid"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=c["ink2"], length=0, pad=5)

    fig.text(
        0.02,
        0.955,
        "The Thursday C2 inversion was a Public-LB mirage, not an offline-CV failure",
        color=c["ink"],
        fontsize=12.0,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.905,
        "Measured across the exact 4-point C2 Rank-1 consensus ladder (thu-s1 to thu-s4). Offline NP139/NPex121 and Private LB share the same peak.",
        color=c["ink2"],
        fontsize=8.6,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.14, wspace=0.28)
    out_path = out_dir / f"cv_vindication-{theme}.png"
    fig.savefig(out_path, facecolor=c["surface"])
    plt.close(fig)
    return out_path


def draw_wave_attribution(df: pd.DataFrame, cutoffs: dict[str, object], theme: str, out_dir: Path) -> Path:
    """Chronological progression of Private MRR@25 and Public-to-Private cliff across all waves."""
    c = THEMES[theme]
    _configure_style(c)

    scored = df.dropna(subset=["public_mrr25", "private_mrr25"]).copy()
    scored["public_mrr25"] = scored["public_mrr25"].astype(float)
    scored["private_mrr25"] = scored["private_mrr25"].astype(float)
    scored["shift"] = scored["private_mrr25"] - scored["public_mrr25"]

    waves = (
        scored.groupby("wave", sort=False)
        .agg(
            pub_max=("public_mrr25", "max"),
            priv_max=("private_mrr25", "max"),
            mean_shift=("shift", "mean"),
        )
        .reset_index()
    )
    comp_waves = waves[waves["wave"] != "CleanRoom-v3-Probe (Nov 25-26)"].reset_index(drop=True)
    y = np.arange(len(comp_waves))

    priv_cuts = cutoffs["private_cutoffs"]
    assert isinstance(priv_cuts, dict)
    bronze_cut = float(priv_cuts["bronze"]["score"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.3, 5.2), dpi=200, sharey=True, gridspec_kw={"width_ratios": [1.48, 1.0]}
    )
    fig.patch.set_facecolor(c["surface"])

    bar_colors = [
        c["c2"]
        if val >= bronze_cut - 1e-9
        else (c["selected"] if w.startswith("Mon-W2") else (c["flood"] if w.startswith("Sun-W1") else c["muted"]))
        for w, val in zip(comp_waves["wave"], comp_waves["priv_max"], strict=True)
    ]

    ax1.set_facecolor(c["surface"])
    ax1.barh(y, comp_waves["priv_max"], height=0.62, color=bar_colors, alpha=0.9, zorder=3)
    ax1.axvline(bronze_cut, color=c["bronze"], lw=1.2, ls="--", zorder=4)
    ax1.text(bronze_cut + 0.00045, 0.15, "Bronze cutoff\n0.374 (#742)", color=c["bronze"], fontsize=8.0, fontweight="bold", va="top")
    for yi, val in zip(y, comp_waves["priv_max"], strict=True):
        if 0.3715 <= val < 0.374:
            # Place cleanly inside the right edge of the bar so it never grazes the 0.374 line
            ax1.text(val - 0.0004, yi, f"{val:.3f}", va="center", ha="right", color=c["surface"], fontsize=8.0, fontweight="bold", zorder=5)
        else:
            ax1.text(
                val + 0.0004,
                yi,
                f"{val:.3f}",
                va="center",
                color=c["ink"],
                fontsize=8.0,
                fontweight="bold" if val >= bronze_cut else "normal",
            )
    ax1.set_xlim(0.355, 0.381)
    ax1.set_yticks(y)
    ax1.set_yticklabels(comp_waves["wave"], fontsize=8.3, color=c["ink"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Best Private MRR@25 in wave", color=c["ink2"], labelpad=6)
    ax1.set_title("Wave-by-wave best Private MRR@25", color=c["ink"], fontsize=9.8, fontweight="bold", pad=8)

    ax2.set_facecolor(c["surface"])
    shift_vals = comp_waves["mean_shift"].to_numpy()
    shift_colors = [c["clean"] if s > -0.150 else c["muted"] for s in shift_vals]
    ax2.barh(y, shift_vals, height=0.62, color=shift_colors, alpha=0.88, zorder=3)
    for yi, sv in zip(y, shift_vals, strict=True):
        ax2.text(sv - 0.0012, yi, f"{sv:+.3f}", va="center", ha="right", color=c["ink"], fontsize=8.0)
    ax2.set_xlim(-0.184, -0.125)
    ax2.set_xlabel("Mean (Private - Public) shift", color=c["ink2"], labelpad=6)
    ax2.set_title("Public-to-Private domain shift", color=c["ink"], fontsize=9.8, fontweight="bold", pad=8)

    for ax in (ax1, ax2):
        ax.grid(True, axis="x", color=c["grid"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=c["ink2"], length=0, pad=5)

    handles = [
        Line2D([0], [0], color=c["c2"], lw=7, label="Bronze-zone NP-clean C2 waves (Dec 10-11)"),
        Line2D([0], [0], color=c["selected"], lw=7, label="Final Mon W2 (auto-selected 0.532 twins)"),
        Line2D([0], [0], color=c["flood"], lw=7, label="Sun W1 (R2-5 outsider flooding)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.905),
        ncol=3,
        frameon=False,
        fontsize=8.0,
        labelcolor=c["ink"],
    )
    fig.text(
        0.02,
        0.955,
        "Chronological attribution: Bronze-zone performance peaked on Dec 10-11 before retreating to public forks",
        color=c["ink"],
        fontsize=11.4,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.922,
        "Pure CPU clean-room calibration probes (Nov 25-26, omitted from zoom) shifted only -0.004 (0.293 -> 0.283) vs -0.162..-0.167 for public forks.",
        color=c["ink2"],
        fontsize=8.3,
    )
    fig.subplots_adjust(left=0.22, right=0.98, top=0.80, bottom=0.11, wspace=0.14)
    out_path = out_dir / f"wave_attribution-{theme}.png"
    fig.savefig(out_path, facecolor=c["surface"])
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate light/dark CASMI 2026 charts from verified ledger.")
    parser.add_argument("--ledger", default=str(REPO_ROOT / "data/submissions_ledger.csv"))
    parser.add_argument("--cutoffs", default=str(REPO_ROOT / "data/private_lb_cutoffs.json"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "docs/assets"))
    args = parser.parse_args(argv)

    df = pd.read_csv(args.ledger)
    cutoffs = json.loads(Path(args.cutoffs).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    for theme in THEMES:
        written.append(draw_shakeup(df, cutoffs, theme, out_dir).name)
        written.append(draw_cv_vindication(cutoffs, theme, out_dir).name)
        written.append(draw_wave_attribution(df, cutoffs, theme, out_dir).name)
    print("Wrote:", ", ".join(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
