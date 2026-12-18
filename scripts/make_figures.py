"""Generate publication-quality figures for README.md from committed ``results/`` files.

Run from the repository root::

    uv run python scripts/make_figures.py

Outputs under ``docs/figures/``:

- ``mc_size_calibration.png``: finite-sample size calibration under ``garch-t5``
  from ``results/mc-full/size_power.csv``.
- ``esr_bootstrap_and_power.png``: paired asymptotic vs. bootstrap ESR size/power
  (``results/mc-esr-boot/size_power.csv``) and cross-test power by failure mode
  (``results/mc-full/size_power.csv``).
- ``study_forecasters.png``: volatility-regime exceedance calibration and Model
  Confidence Set (FZ0 loss) inclusion across 5 assets x 5 forecasters
  (``results/study-v1/``).
- ``esr_alpha1_and_misspec.png``: 300 DPI two-panel diagnostic of the v3
  misspecification ablation (``results/mc-esr-boot/misspec_decomp.json``) and
  paired asymptotic vs. bootstrap ESR size/power at ``alpha = 1%``
  (``results/mc-esr-boot-alpha1/size_power.csv``).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "docs" / "figures"

# Cohesive publication palette (Okabe-Ito inspired, colorblind-safe)
C_NAVY = "#1E3A5F"
C_BLUE = "#0072B2"
C_TEAL = "#0F766E"
C_TEAL_LIGHT = "#99F6E4"
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"
C_VERMILION = "#D55E00"
C_CRIMSON = "#991B1B"
C_PURPLE = "#8B5CF6"
C_SLATE = "#64748B"
C_TEXT = "#111827"
C_MUTED = "#4B5563"
C_GRID = "#E5E7EB"
C_ROSE_BG = "#FEE2E2"
C_ROSE_TXT = "#991B1B"


def _apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D1D5DB",
            "axes.linewidth": 0.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.labelcolor": C_TEXT,
            "xtick.color": C_MUTED,
            "ytick.color": C_MUTED,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "text.color": C_TEXT,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "grid.color": C_GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "savefig.dpi": 220,
            "savefig.facecolor": "white",
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_mc_size_figure(out_path: Path) -> None:
    """Figure 1: finite-sample size calibration across n for alpha = 1% and 2.5%."""
    df = pd.read_csv(RESULTS / "mc-full" / "size_power.csv")
    size = df[(df["kind"] == "size") & (df["dgp"] == "garch-t5")].copy()

    ns = [250, 500, 1000, 2000, 5000]
    n_to_x = {n: i for i, n in enumerate(ns)}

    series = [
        ("as_z2", "Acerbi-Szekely Z2", C_TEAL, "o", "-", 2.1, -0.09),
        ("kupiec", "Kupiec POF", C_SLATE, "s", "--", 1.5, -0.06),
        ("dq", "Dynamic Quantile (DQ)", C_VERMILION, "^", "-", 2.0, -0.03),
        ("esr_v1", "Strict ESR (v1, asym.)", C_PURPLE, "D", "-", 2.1, 0.00),
        ("christoffersen_ind", "Christoffersen Ind.", C_AMBER, "v", "-.", 1.7, 0.03),
        ("mcneil_frey", "McNeil-Frey (boot-t)", C_SKY, "P", ":", 1.8, 0.06),
        ("esr_v3", "ESR v3 (one-sided asym.)", C_CRIMSON, "X", "-", 2.1, 0.09),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.45), sharey=True)
    fig.subplots_adjust(top=0.75, bottom=0.12, left=0.07, right=0.98, wspace=0.07)

    for ax, alpha, label in zip(axes, (0.01, 0.025), ("α = 1%", "α = 2.5%"), strict=True):
        _clean_axes(ax)
        ax.axhspan(3.0, 7.0, color="#ECFDF5", zorder=0)
        ax.axhline(5.0, color="#059669", linestyle="--", linewidth=1.1, zorder=1)
        ax.grid(axis="y", zorder=0)

        sub_a = size[(size["alpha"] - alpha).abs() < 1e-12]
        for test_id, name, color, marker, ls, lw, dx in series:
            sub = sub_a[sub_a["test"] == test_id].sort_values("n")
            xs = np.array([n_to_x[int(v)] + dx for v in sub["n"]])
            ys = 100.0 * sub["rate"].to_numpy()
            yerr_lo = np.maximum(0.0, ys - 100.0 * sub["lo"].to_numpy())
            yerr_hi = np.maximum(0.0, 100.0 * sub["hi"].to_numpy() - ys)
            ax.errorbar(
                xs,
                ys,
                yerr=[yerr_lo, yerr_hi],
                label=name,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=5.8,
                capsize=2.3,
                elinewidth=1.0,
                zorder=3,
            )

        ax.set_title(f"Tail level {label}", pad=8, loc="left")
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels([f"{n:,}" for n in ns])
        ax.set_xlabel("Sample size (n)")
        ax.set_xlim(-0.35, 4.35)
        ax.set_ylim(-0.5, 18.2)
        ax.set_yticks([0, 5, 10, 15])
        ax.set_yticklabels(["0%", "5%", "10%", "15%"])

    axes[0].set_ylabel("Rejection rate at 5% nominal level")

    # Crisp, non-overlapping callouts anchored to exact values in results/mc-full/size_power.csv
    axes[0].annotate(
        "DQ peaks at 16.3%\n(still 7.9% at n = 5,000)",
        xy=(1 - 0.03, 16.3),
        xytext=(1.75, 15.1),
        fontsize=8.3,
        color=C_VERMILION,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_VERMILION, "lw": 0.9},
    )
    axes[0].annotate(
        "Strict ESR: 11.7% → 4.1%",
        xy=(1.0, 11.7),
        xytext=(1.75, 11.4),
        fontsize=8.3,
        color=C_PURPLE,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_PURPLE, "lw": 0.9},
    )
    axes[0].annotate(
        "ESR v3: 0.1–0.8%",
        xy=(1 + 0.09, 0.30),
        xytext=(-0.27, 0.25),
        fontsize=8.3,
        color=C_CRIMSON,
        fontweight="bold",
        va="center",
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 0.9},
    )

    axes[1].annotate(
        "Acerbi-Szekely Z2:\n4.6–5.4% in all 45 cells",
        xy=(1.5, 4.82),
        xytext=(0.75, 13.4),
        fontsize=8.5,
        color=C_TEAL,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 0.95},
    )
    axes[1].annotate(
        "Christoffersen Ind.\nflips to 6.8% at n = 5,000",
        xy=(4 + 0.03, 6.8),
        xytext=(2.35, 10.6),
        fontsize=8.2,
        color="#B45309",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_AMBER, "lw": 0.9},
    )
    axes[1].text(
        -0.27,
        3.25,
        "Nominal 5% (±2 pp band)",
        fontsize=8.0,
        color="#047857",
        ha="left",
        va="bottom",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.89),
        ncol=4,
        columnspacing=1.3,
        handlelength=2.2,
    )
    fig.suptitle(
        "Finite-sample size calibration under a true GARCH(1,1)-t5 model",
        x=0.07,
        y=0.972,
        ha="left",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.text(
        0.07,
        0.922,
        "Full Monte Carlo (4.04M replications): 10,000 reps/cell for VaR & ES tests, "
        "1,000 for ESR tests; error bars show 95% Wilson intervals.",
        fontsize=9.0,
        color=C_MUTED,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_esr_bootstrap_and_power_figure(out_path: Path) -> None:
    """Figure 2: ESR bootstrap cure (left) and power matrix at n = 2,000, a = 2.5% (right)."""
    boot = pd.read_csv(RESULTS / "mc-esr-boot" / "size_power.csv")
    full = pd.read_csv(RESULTS / "mc-full" / "size_power.csv")

    fig = plt.figure(figsize=(13.2, 5.45))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.15], wspace=0.45)
    fig.subplots_adjust(top=0.79, bottom=0.17, left=0.06, right=0.98)

    # --- Panel A: Asymptotic vs Bootstrap ESR (n = 1,000, alpha = 2.5%) ---
    ax_a = fig.add_subplot(gs[0])
    _clean_axes(ax_a)

    rows_spec = [
        ("esr_v3", "garch-t5", "v3 Size\n(null)"),
        ("esr_v1", "garch-t5", "v1 Size\n(null)"),
        ("esr_v3", "scale-0.85", "v3 Power\n(scale 0.85×)"),
        ("esr_v3", "normal-tails", "v3 Power\n(normal tails)"),
    ]
    asym_vals, asym_lo, asym_hi = [], [], []
    boot_vals, boot_lo, boot_hi = [], [], []
    xlabels = []
    for test_id, dgp, lbl in rows_spec:
        r = boot[
            (boot["mode"] == "warp")
            & (boot["test"] == test_id)
            & (boot["dgp"] == dgp)
            & (boot["n"] == 1000)
        ].iloc[0]
        asym_vals.append(100.0 * r["asym_rate"])
        asym_lo.append(max(0.0, 100.0 * (r["asym_rate"] - r["asym_lo"])))
        asym_hi.append(max(0.0, 100.0 * (r["asym_hi"] - r["asym_rate"])))
        boot_vals.append(100.0 * r["boot_rate"])
        boot_lo.append(max(0.0, 100.0 * (r["boot_rate"] - r["boot_lo"])))
        boot_hi.append(max(0.0, 100.0 * (r["boot_hi"] - r["boot_rate"])))
        xlabels.append(lbl)

    x = np.arange(len(rows_spec))
    w = 0.35
    ax_a.grid(axis="y", zorder=0)
    ax_a.axhline(5.0, color="#059669", linestyle="--", linewidth=1.0, zorder=1)
    ax_a.annotate(
        "5% nominal",
        xy=(0.50, 5.0),
        xytext=(0.50, 19.5),
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#047857",
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 0.9},
    )

    bars_a = ax_a.bar(
        x - w / 2,
        asym_vals,
        width=w,
        color="#94A3B8",
        edgecolor="white",
        label="Asymptotic",
        zorder=3,
    )
    bars_b = ax_a.bar(
        x + w / 2,
        boot_vals,
        width=w,
        color=C_BLUE,
        edgecolor="white",
        label="Bootstrap (warp-speed)",
        zorder=3,
    )
    ax_a.errorbar(
        x - w / 2,
        asym_vals,
        yerr=[asym_lo, asym_hi],
        fmt="none",
        ecolor="#334155",
        elinewidth=1.0,
        capsize=3,
        zorder=4,
    )
    ax_a.errorbar(
        x + w / 2,
        boot_vals,
        yerr=[boot_lo, boot_hi],
        fmt="none",
        ecolor=C_NAVY,
        elinewidth=1.0,
        capsize=3,
        zorder=4,
    )

    label_bbox = {"facecolor": "white", "edgecolor": "none", "pad": 0.9, "alpha": 0.88}
    for bar, hi_err, val in zip(bars_a, asym_hi, asym_vals, strict=True):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            val + hi_err + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=C_MUTED,
            bbox=label_bbox,
            zorder=5,
        )
    for bar, hi_err, val in zip(bars_b, boot_hi, boot_vals, strict=True):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            val + hi_err + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color=C_NAVY,
            bbox=label_bbox,
            zorder=5,
        )

    ax_a.axvline(1.5, color="#D1D5DB", linestyle=":", linewidth=1.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(xlabels)
    ax_a.set_ylabel("Rejection rate at 5% level")
    ax_a.set_ylim(0, 84)
    ax_a.set_yticks([0, 20, 40, 60, 80])
    ax_a.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax_a.set_title("A. Bootstrap fixes one-sided ESR v3 (n = 1,000, α = 2.5%)", loc="left", pad=10)
    ax_a.legend(loc="upper left", fontsize=8.8)

    # --- Panel B: Cross-test power heatmap at n = 2,000, alpha = 2.5% ---
    ax_b = fig.add_subplot(gs[1])
    power = full[
        (full["kind"] == "power") & (full["n"] == 2000) & ((full["alpha"] - 0.025).abs() < 1e-12)
    ]

    tests_order = [
        ("as_z2", "Acerbi-Szekely Z2"),
        ("kupiec", "Kupiec POF"),
        ("christoffersen_cc", "Christoffersen CC"),
        ("dq", "Dynamic Quantile (DQ)"),
        ("as_z1", "Acerbi-Szekely Z1"),
        ("mcneil_frey", "McNeil-Frey"),
        ("esr_v3", "ESR v3 (asym.)"),
        ("esr_v1", "Strict ESR (v1)"),
    ]
    dgps_order = [
        ("scale-0.85", "Understated scale\n(0.85× true risk)"),
        ("normal-tails", "Wrong tail shape\n(normal on t5)"),
        ("unconditional", "Unconditional vol\n(constant σ on GARCH)"),
    ]

    mat = np.full((len(tests_order), len(dgps_order)), np.nan)
    for i, (tid, _) in enumerate(tests_order):
        for j, (dgp, _) in enumerate(dgps_order):
            sub = power[(power["test"] == tid) & (power["dgp"] == dgp)]
            if len(sub):
                mat[i, j] = 100.0 * float(sub.iloc[0]["rate"])

    cmap = mpl.colormaps["YlGnBu"].copy()
    cmap.set_bad("#F3F4F6")
    ax_b.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto")

    for i in range(len(tests_order)):
        for j in range(len(dgps_order)):
            v = mat[i, j]
            if np.isnan(v):
                ax_b.text(j, i, "not run", ha="center", va="center", fontsize=8.2, color="#9CA3AF")
            else:
                txt_color = "white" if v >= 58 else C_TEXT
                ax_b.text(
                    j,
                    i,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9.1,
                    fontweight="bold" if v >= 70 else "normal",
                    color=txt_color,
                )

    ax_b.set_xticks(range(len(dgps_order)))
    ax_b.set_xticklabels([lbl for _, lbl in dgps_order], fontsize=8.8)
    ax_b.set_yticks(range(len(tests_order)))
    ax_b.set_yticklabels([lbl for _, lbl in tests_order], fontsize=9.0)
    ax_b.set_title("B. Power by failure mode (n = 2,000, α = 2.5%, full MC)", loc="left", pad=10)
    ax_b.set_xticks(np.arange(-0.5, len(dgps_order), 1), minor=True)
    ax_b.set_yticks(np.arange(-0.5, len(tests_order), 1), minor=True)
    ax_b.grid(which="minor", color="white", linewidth=1.6)
    ax_b.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_b.spines.values():
        spine.set_visible(False)

    fig.suptitle(
        "Bootstrap calibration of ESR v3 and diagnostic power across failure modes",
        x=0.06,
        y=0.96,
        ha="left",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.895,
        "One-sided bootstrap nearly doubles ESR v3 power while restoring nominal size; "
        "each test family targets a distinct misspecification.",
        fontsize=9.0,
        color=C_MUTED,
    )
    fig.text(
        0.06,
        0.025,
        "Left: 1,000 null reps / 400 power reps (two-sided v3 bootstrap is oversized at 8.1% — "
        "use one-sided only).  Right: 2,000 reps/cell (VaR/ES), 300 (ESR); ESR needs no σ "
        "or predictive distribution.",
        fontsize=8.1,
        color=C_MUTED,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_study_figure(out_path: Path) -> None:
    """Figure 3: empirical study — regime exceedance calibration (left) & MCS grid (right)."""
    reg = pd.read_csv(RESULTS / "study-v1" / "regimes.csv")
    cmp = pd.read_csv(RESULTS / "study-v1" / "compare.csv")
    bt = pd.read_csv(RESULTS / "study-v1" / "backtests.csv")

    models = ["evt-pot", "fhs", "caviar-sav", "gjr-t", "hs"]
    model_labels = {
        "evt-pot": "EVT-POT",
        "fhs": "Filtered HS",
        "caviar-sav": "CAViaR-SAV",
        "gjr-t": "GJR-GARCH-t",
        "hs": "Historical Sim.",
    }

    fig = plt.figure(figsize=(13.0, 5.45))
    outer = gridspec.GridSpec(1, 2, width_ratios=[0.95, 1.32], wspace=0.30)
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.10, right=0.97)

    # --- Panel A: Pooled exceedance rates in Calm vs Turbulent regimes (2 stacked sub-panels) ---
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.40)
    pooled = (
        reg.groupby(["alpha", "regime", "model"], as_index=False)
        .agg(hits=("hits", "sum"), n=("n", "sum"))
        .assign(rate=lambda d: 100.0 * d["hits"] / d["n"])
    )

    y_pos = np.arange(len(models))
    for idx, (alpha, nominal_pct, xmax) in enumerate(((0.01, 1.0, 1.75), (0.025, 2.5, 4.1))):
        ax = fig.add_subplot(left_gs[idx])
        _clean_axes(ax)
        ax.grid(axis="x", zorder=0)
        ax.axvline(nominal_pct, color="#059669", linestyle="--", linewidth=1.1, zorder=1)
        sub = pooled[(pooled["alpha"] - alpha).abs() < 1e-12]
        calm_vals = [
            float(sub[(sub["model"] == m) & (sub["regime"] == "calm")]["rate"].iloc[0])
            for m in models
        ]
        turb_vals = [
            float(sub[(sub["model"] == m) & (sub["regime"] == "turbulent")]["rate"].iloc[0])
            for m in models
        ]

        for i, (cv, tv) in enumerate(zip(calm_vals, turb_vals, strict=True)):
            ax.plot([cv, tv], [i, i], color="#9CA3AF", linewidth=1.6, zorder=2)
        ax.scatter(
            calm_vals,
            y_pos,
            color=C_SKY,
            edgecolor=C_NAVY,
            linewidth=0.9,
            s=52,
            zorder=4,
            label="Calm regime",
        )
        ax.scatter(
            turb_vals,
            y_pos,
            color=C_VERMILION,
            edgecolor="#7C2D12",
            linewidth=0.9,
            marker="D",
            s=46,
            zorder=4,
            label="Turbulent regime",
        )

        hs_i = models.index("hs")
        gjr_i = models.index("gjr-t")
        ax.text(
            calm_vals[hs_i] - 0.04 * xmax,
            hs_i,
            f"{calm_vals[hs_i]:.2f}%",
            ha="right",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color=C_NAVY,
        )
        ax.text(
            max(calm_vals[gjr_i], turb_vals[gjr_i]) + 0.03 * xmax,
            gjr_i,
            f"{max(calm_vals[gjr_i], turb_vals[gjr_i]):.2f}%",
            ha="left",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color=C_VERMILION,
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels([model_labels[m] for m in models], fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlim(0.0, xmax)
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f%%"))
        title_str = (
            "A. Pooled exceedance rates by volatility regime (α = 1%)"
            if idx == 0
            else "α = 2.5% (dashed line = nominal target)"
        )
        ax.set_title(title_str, loc="left", fontsize=9.8 if idx == 0 else 9.0, pad=6)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8.0, ncol=1, borderaxespad=0.2)
        else:
            ax.set_xlabel("Pooled exceedance rate (~4,242 OOS days per regime)")

    # --- Panel B: Model Confidence Set (FZ0 loss) inclusion across 10 asset x level cells ---
    ax_b = fig.add_subplot(outer[1])
    assets = [
        ("BTCUSDT", "BTC"),
        ("ETHUSDT", "ETH"),
        ("NASDAQCOM", "NDX"),
        ("NIKKEI225", "NKY"),
        ("SP500", "SPX"),
    ]
    cols = [(a, short, alpha) for alpha in (0.01, 0.025) for a, short in assets]
    grid = np.zeros((len(models), len(cols)), dtype=int)

    for i, m in enumerate(models):
        for j, (asset, _, alpha) in enumerate(cols):
            sub = cmp[
                (cmp["asset"] == asset)
                & ((cmp["alpha"] - alpha).abs() < 1e-12)
                & (cmp["model"] == m)
            ]
            in90 = bool(sub[sub["mcs"] == "mcs_90"]["included"].iloc[0])
            in75 = bool(sub[sub["mcs"] == "mcs_75"]["included"].iloc[0])
            grid[i, j] = 2 if in75 else (1 if in90 else 0)

    tile_colors = {0: C_ROSE_BG, 1: C_TEAL_LIGHT, 2: C_TEAL}
    tile_text = {0: ("×", C_ROSE_TXT), 1: ("90%", C_TEAL), 2: ("75%", "white")}

    for i in range(len(models)):
        for j in range(len(cols)):
            val = grid[i, j]
            rect = mpatches.FancyBboxPatch(
                (j - 0.43, i - 0.37),
                0.86,
                0.74,
                boxstyle="round,pad=0.02,rounding_size=0.10",
                facecolor=tile_colors[val],
                edgecolor="white",
                linewidth=1.0,
            )
            ax_b.add_patch(rect)
            txt, tcol = tile_text[val]
            ax_b.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color=tcol,
            )

    # Right margin summary: 90% MCS count and BH strict-ESR rejections (well spaced)
    col_mcs, col_bh = 10.25, 11.65
    ax_b.text(col_mcs, -0.78, "90%\nMCS", ha="center", va="center", fontsize=8.3, fontweight="bold")
    ax_b.text(col_bh, -0.78, "BH\nESR", ha="center", va="center", fontsize=8.3, fontweight="bold")
    for i, m in enumerate(models):
        n90 = int(np.sum(grid[i] >= 1))
        n_bh = int((bt[bt["model"] == m]["esr_v1_q_bh"] < 0.05).sum())
        ax_b.text(
            col_mcs,
            i,
            f"{n90}/10",
            ha="center",
            va="center",
            fontsize=8.9,
            fontweight="bold",
            color=C_CRIMSON if n90 <= 2 else C_TEAL,
        )
        ax_b.text(
            col_bh,
            i,
            f"{n_bh}/10",
            ha="center",
            va="center",
            fontsize=8.9,
            fontweight="bold" if n_bh >= 1 else "normal",
            color=C_CRIMSON if n_bh >= 5 else C_MUTED,
        )

    ax_b.plot([4.5, 4.5], [-0.45, len(models) - 0.55], color="#9CA3AF", linestyle="--", lw=1.0)
    ax_b.plot([9.55, 9.55], [-0.45, len(models) - 0.55], color="#D1D5DB", linestyle="-", lw=0.8)
    ax_b.text(2.0, -0.78, "α = 1%", ha="center", va="center", fontsize=8.9, fontweight="bold")
    ax_b.text(7.0, -0.78, "α = 2.5%", ha="center", va="center", fontsize=8.9, fontweight="bold")

    ax_b.set_xlim(-0.6, 12.35)
    ax_b.set_ylim(len(models) - 0.45, -1.20)
    ax_b.set_xticks(range(len(cols)))
    ax_b.set_xticklabels([short for _, short, _ in cols], fontsize=8.6)
    ax_b.set_yticks(range(len(models)))
    ax_b.set_yticklabels([model_labels[m] for m in models], fontsize=8.8)
    ax_b.tick_params(length=0)
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    ax_b.set_title(
        "B. Model Confidence Set (FZ0 loss) & BH strict-ESR rejections", loc="left", pad=10
    )

    legend_patches = [
        mpatches.Patch(facecolor=C_TEAL, label="In 75% & 90% MCS"),
        mpatches.Patch(facecolor=C_TEAL_LIGHT, label="In 90% MCS only"),
        mpatches.Patch(facecolor=C_ROSE_BG, label="Excluded (<10%)"),
    ]
    ax_b.legend(
        handles=legend_patches,
        loc="lower left",
        bbox_to_anchor=(0.0, -0.19),
        ncol=3,
        fontsize=8.4,
        handlelength=1.4,
    )

    fig.suptitle(
        "Empirical forecaster study: 5 assets × 5 models, out-of-sample 2021–2026",
        x=0.10,
        y=0.96,
        ha="left",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.text(
        0.10,
        0.895,
        "Historical simulation fails calm-regime calibration and exits the 90% MCS "
        "in 8/10 cells; the 4 conditional models tie at 9/10.",
        fontsize=9.0,
        color=C_MUTED,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_alpha1_and_misspec_figure(out_path: Path) -> None:
    """Figure 4 (300 DPI): v3 misspecification ablation (left) and alpha = 1% boot MC (right)."""
    decomp = json.loads((RESULTS / "mc-esr-boot" / "misspec_decomp.json").read_text("utf-8"))
    a1 = pd.read_csv(RESULTS / "mc-esr-boot-alpha1" / "size_power.csv")

    fig = plt.figure(figsize=(13.6, 6.2))
    outer = gridspec.GridSpec(1, 2, width_ratios=[0.95, 1.25], wspace=0.40)
    fig.subplots_adjust(top=0.81, bottom=0.12, left=0.14, right=0.97)

    # --- Panel A: Ablation of misspecification terms on sd(T*) / sd(T0) ---
    ax_a = fig.add_subplot(outer[0])
    _clean_axes(ax_a)
    ax_a.grid(axis="x", zorder=0)
    ax_a.axvline(1.0, color="#059669", linestyle="--", linewidth=1.1, zorder=1)

    arms_spec = [
        ("base", "Default (all misspec)"),
        ("no_l22", "Drop Λ₂₂ term only"),
        ("no_c22", "Drop C₂₂ term only"),
        ("no_l12", "Drop Λ₁₂ term"),
        ("no_c12", "Drop C₁₂ term"),
        ("only_l12", "Keep Λ₁₂ alone"),
        ("nomis", "No misspec terms"),
        ("emp", "Empirical IF SE"),
    ]
    y = np.arange(len(arms_spec))
    dy = 0.17

    d025 = decomp["designs"]["garch-t5-025"]["arms"]
    d01 = decomp["designs"]["garch-t5-01"]["arms"]

    for offset, src, color, marker, label in (
        (-dy, d025, C_BLUE, "o", "garch-t5, α = 2.5% (R = 400)"),
        (+dy, d01, C_VERMILION, "D", "garch-t5, α = 1.0% (R = 200)"),
    ):
        pts = np.array([src[k]["sd_Tstar_over_sd_T0"][0] for k, _ in arms_spec])
        lo = np.maximum(
            0.0, pts - np.array([src[k]["sd_Tstar_over_sd_T0"][1] for k, _ in arms_spec])
        )
        hi = np.maximum(
            0.0, np.array([src[k]["sd_Tstar_over_sd_T0"][2] for k, _ in arms_spec]) - pts
        )
        ax_a.errorbar(
            pts,
            y + offset,
            xerr=[lo, hi],
            fmt=marker,
            color=color,
            ecolor=color,
            markersize=6.0,
            capsize=2.6,
            elinewidth=1.2,
            label=label,
            zorder=4,
        )

    ax_a.axhline(2.5, color="#D1D5DB", linestyle=":", linewidth=1.0)
    ax_a.text(
        1.54,
        2.38,
        r"$-2\,A\,C_{12}^{\mathrm{mis},\xi}$ active",
        fontsize=8.3,
        color=C_CRIMSON,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax_a.text(
        1.54,
        2.62,
        r"$-2\,A\,C_{12}^{\mathrm{mis},\xi} = 0$",
        fontsize=8.3,
        color=C_TEAL,
        fontweight="bold",
        ha="right",
        va="top",
    )
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([lbl for _, lbl in arms_spec], fontsize=8.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.44, 1.58)
    ax_a.set_xlabel("sd(T*) / sd(T₀) with 95% bootstrap CI (ideal = 1.0)")
    ax_a.set_title("A. Block-Schur ablation of ESR v3 resample compression", loc="left", pad=10)
    ax_a.legend(loc="upper right", fontsize=8.0, handletextpad=0.4)

    # --- Panel B: Two stacked sub-panels (Size at 0-18% top, Power at 0-100% bottom) ---
    right_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1], height_ratios=[1.55, 1.0], hspace=0.44
    )

    # B1: Size at alpha = 1%
    ax_s = fig.add_subplot(right_gs[0])
    _clean_axes(ax_s)
    ax_s.axvspan(3.0, 7.0, color="#ECFDF5", zorder=0)
    ax_s.axvline(5.0, color="#059669", linestyle="--", linewidth=1.1, zorder=1)
    ax_s.grid(axis="x", zorder=0)

    size_spec = [
        ("esr_v1", "garch-t5", 1000, "v1 · garch-t5 (n=1,000)"),
        ("esr_v1", "garch-t5", 2000, "v1 · garch-t5 (n=2,000)"),
        ("esr_v1", "garch-normal", 1000, "v1 · garch-normal (n=1,000)"),
        ("esr_v3", "garch-t5", 1000, "v3 · garch-t5 (n=1,000)"),
        ("esr_v3", "garch-t5", 2000, "v3 · garch-t5 (n=2,000)"),
        ("esr_v3", "garch-normal", 1000, "v3 · garch-normal (n=1,000)"),
        ("esr_v3", "iid-normal", 1000, "v3 · iid-normal (const fc)"),
        ("esr_v3", "iid-t5", 1000, "v3 · iid-t5 (const fc)"),
    ]
    ys = np.arange(len(size_spec))
    dys = 0.16

    def _plot_paired(ax: plt.Axes, spec: list[tuple[str, str, int, str]], dy_v: float) -> None:
        a_pts, a_lo, a_hi = [], [], []
        b_pts, b_lo, b_hi = [], [], []
        for tid, dgp, n_val, _ in spec:
            row = a1[(a1["test"] == tid) & (a1["dgp"] == dgp) & (a1["n"] == n_val)].iloc[0]
            a_pts.append(100.0 * row["asym_rate"])
            a_lo.append(max(0.0, 100.0 * (row["asym_rate"] - row["asym_lo"])))
            a_hi.append(max(0.0, 100.0 * (row["asym_hi"] - row["asym_rate"])))
            b_pts.append(100.0 * row["boot_rate"])
            b_lo.append(max(0.0, 100.0 * (row["boot_rate"] - row["boot_lo"])))
            b_hi.append(max(0.0, 100.0 * (row["boot_hi"] - row["boot_rate"])))
        yy = np.arange(len(spec))
        ax.errorbar(
            a_pts,
            yy - dy_v,
            xerr=[a_lo, a_hi],
            fmt="s",
            color=C_SLATE,
            ecolor=C_SLATE,
            markersize=5.2,
            capsize=2.2,
            elinewidth=1.0,
            label="Asymptotic",
            zorder=3,
        )
        ax.errorbar(
            b_pts,
            yy + dy_v,
            xerr=[b_lo, b_hi],
            fmt="o",
            color=C_BLUE,
            ecolor=C_NAVY,
            markersize=5.6,
            capsize=2.2,
            elinewidth=1.1,
            label="Bootstrap (warp-speed)",
            zorder=4,
        )

    _plot_paired(ax_s, size_spec, dys)
    ax_s.axhline(2.5, color="#D1D5DB", linestyle=":", linewidth=0.9)
    ax_s.set_yticks(ys)
    ax_s.set_yticklabels([lbl for *_, lbl in size_spec], fontsize=8.3)
    ax_s.invert_yaxis()
    ax_s.set_xlim(-0.5, 17.5)
    ax_s.set_xticks([0, 5, 10, 15])
    ax_s.set_xticklabels(["0%", "5%", "10%", "15%"])
    ax_s.set_xlabel("Null rejection rate at 5% nominal level (green band = 3–7%)")
    ax_s.set_title("B. Size calibration at α = 1% (paired warp-speed MC)", loc="left", pad=8)
    ax_s.legend(loc="lower right", fontsize=8.2)

    # B2: Power at alpha = 1%, n = 1,000
    ax_p = fig.add_subplot(right_gs[1])
    _clean_axes(ax_p)
    ax_p.grid(axis="x", zorder=0)

    power_spec = [
        ("esr_v3", "normal-tails", 1000, "v3 · normal-tails"),
        ("esr_v3", "scale-0.85", 1000, "v3 · scale-0.85"),
        ("esr_v3", "unconditional", 1000, "v3 · unconditional (const fc)"),
        ("esr_v1", "normal-tails", 1000, "v1 · normal-tails"),
        ("esr_v1", "scale-0.85", 1000, "v1 · scale-0.85"),
    ]
    _plot_paired(ax_p, power_spec, 0.16)
    ax_p.set_yticks(np.arange(len(power_spec)))
    ax_p.set_yticklabels([lbl for *_, lbl in power_spec], fontsize=8.3)
    ax_p.invert_yaxis()
    ax_p.set_xlim(-2.0, 95.0)
    ax_p.set_xticks([0, 20, 40, 60, 80])
    ax_p.set_xticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax_p.set_xlabel("Rejection rate under misspecification (n = 1,000, α = 1%)")
    ax_p.set_title("C. Power at α = 1% (n = 1,000; 250 reps/cell)", loc="left", pad=8)

    fig.suptitle(
        "ESR v3 resample SE mechanism and bootstrap calibration at α = 1%",
        x=0.14,
        y=0.96,
        ha="left",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.text(
        0.14,
        0.902,
        r"The $-2\,A\,C_{12}^{\mathrm{mis},\xi}$ cross-term drives resample SE inflation "
        "(1.68× at α = 1%); bootstrap fixes v1 size at n = 1,000 and v3 size by n = 2,000.",
        fontsize=9.0,
        color=C_MUTED,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    _apply_style()
    make_mc_size_figure(OUT_DIR / "mc_size_calibration.png")
    make_esr_bootstrap_and_power_figure(OUT_DIR / "esr_bootstrap_and_power.png")
    make_study_figure(OUT_DIR / "study_forecasters.png")
    make_alpha1_and_misspec_figure(OUT_DIR / "esr_alpha1_and_misspec.png")
    print(f"Wrote 4 figures to {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
