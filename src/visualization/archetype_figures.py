"""Visualization for Experiment 2: Research-informed user archetypes.

Generates publication-quality figures comparing system-level meritocracy
across archetype mixture configurations and per-archetype satisfaction
metrics.

Figures follow ICML 2026 formatting: 300 DPI, colorblind-safe palette,
10pt minimum font, single-column (3.25in) or double-column (6.75in) width.

Usage:
    from src.visualization.archetype_figures import (
        plot_archetype_comparison,
        plot_archetype_satisfaction,
    )
    plot_archetype_comparison(system_df)
    plot_archetype_satisfaction(archetype_df)
"""

import os
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as sp_stats


# ---------------------------------------------------------------
# ICML 2026 figure constants (match generate_paper_figures.py)
# ---------------------------------------------------------------
SINGLE_COL = 3.25    # inches (one column)
DOUBLE_COL = 6.75    # inches (full page width, two-column span)
DPI = 300
FONT_SIZE = 10
LABEL_SIZE = 11
TITLE_SIZE = 12

# Colorblind-safe palette for mixture configs
MIXTURE_COLORS = {
    "baseline": "#7f7f7f",           # grey
    "western_social_media": "#d62728",  # red
    "niche_platform": "#2ca02c",        # green
    "viral_platform": "#1f77b4",        # blue
}

MIXTURE_LABELS = {
    "baseline": "Baseline\n(Homogeneous)",
    "western_social_media": "Western Social\nMedia",
    "niche_platform": "Niche\nPlatform",
    "viral_platform": "Viral\nPlatform",
}

# Colorblind-safe palette for archetypes
ARCHETYPE_COLORS = {
    "passive_consumer": "#7f7f7f",    # grey
    "quality_seeker": "#2ca02c",      # green
    "trend_follower": "#d62728",      # red
    "niche_enthusiast": "#9467bd",    # purple
    "novelty_seeker": "#ff7f0e",      # orange
}

ARCHETYPE_LABELS = {
    "passive_consumer": "Passive\nConsumer",
    "quality_seeker": "Quality\nSeeker",
    "trend_follower": "Trend\nFollower",
    "niche_enthusiast": "Niche\nEnthusiast",
    "novelty_seeker": "Novelty\nSeeker",
}


def _setup_style():
    """Apply ICML 2026 publication styling."""
    sns.set_style("whitegrid")
    matplotlib.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "legend.fontsize": FONT_SIZE - 1,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 1,
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save_fig(fig, name, output_dir):
    """Save figure as both PDF and PNG."""
    for ext in ["pdf", "png"]:
        path = os.path.join(output_dir, f"{name}.{ext}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"  Saved: {name}.pdf / .png")
    plt.close(fig)


def plot_archetype_comparison(
    system_df: pd.DataFrame,
    output_dir: str = "output/paper",
) -> None:
    """Bar chart: system-level Spearman rho by mixture config vs baseline.

    Shows mean Spearman rho with 95% CI error bars for each mixture
    configuration and the homogeneous baseline.

    Args:
        system_df: DataFrame with columns: config, seed, spearman_rho
            (from run_experiment_2).
        output_dir: Directory to save figure files.
    """
    _setup_style()
    os.makedirs(output_dir, exist_ok=True)

    # Order: baseline first, then mixtures
    config_order = ["baseline", "western_social_media", "niche_platform", "viral_platform"]
    config_order = [c for c in config_order if c in system_df["config"].unique()]

    means = []
    cis = []
    colors = []
    labels = []

    for config_name in config_order:
        sub = system_df[system_df["config"] == config_name]
        values = sub["spearman_rho"].values
        mean = np.mean(values)
        n = len(values)

        if n > 1:
            sem = np.std(values, ddof=1) / np.sqrt(n)
            t_crit = sp_stats.t.ppf(0.975, df=n - 1)
            ci = t_crit * sem
        else:
            ci = 0.0

        means.append(mean)
        cis.append(ci)
        colors.append(MIXTURE_COLORS.get(config_name, "#333333"))
        labels.append(MIXTURE_LABELS.get(config_name, config_name))

    fig, ax = plt.subplots(figsize=(SINGLE_COL + 0.5, 3.5))
    x = np.arange(len(config_order))

    bars = ax.bar(x, means, yerr=cis, capsize=4, color=colors,
                  alpha=0.85, edgecolor="white", linewidth=0.8)

    # Add value labels on bars
    for i, (bar, val, ci_val) in enumerate(zip(bars, means, cis)):
        y_pos = bar.get_height() + ci_val + 0.005
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=FONT_SIZE - 2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FONT_SIZE - 2)
    ax.set_ylabel("Spearman $\\rho$ (Quality vs Engagement)")
    ax.set_title("Meritocracy by Platform Population Type")
    ax.set_ylim(bottom=0)

    # Reference line at baseline
    if len(means) > 0:
        ax.axhline(y=means[0], color="#7f7f7f", linestyle="--",
                    alpha=0.4, linewidth=0.8)

    fig.tight_layout()
    _save_fig(fig, "fig9_archetype_comparison", output_dir)


def plot_archetype_satisfaction(
    archetype_df: pd.DataFrame,
    output_dir: str = "output/paper",
) -> None:
    """Grouped bar chart: per-archetype quality exposure across mixture configs.

    Shows how different archetype groups experience content quality
    depending on the platform's population composition. Quality seekers
    should consistently see higher-quality content.

    Args:
        archetype_df: DataFrame with columns: config, seed, archetype,
            engagement_rate, quality_exposure (from run_experiment_2).
        output_dir: Directory to save figure files.
    """
    _setup_style()
    os.makedirs(output_dir, exist_ok=True)

    # Filter to non-baseline configs
    df = archetype_df[archetype_df["config"] != "baseline"].copy()
    if len(df) == 0:
        print("  No non-baseline archetype data to plot")
        return

    # Archetype order (by expected quality preference)
    arch_order = [
        "passive_consumer", "trend_follower", "novelty_seeker",
        "niche_enthusiast", "quality_seeker",
    ]
    arch_order = [a for a in arch_order if a in df["archetype"].unique()]

    config_order = ["western_social_media", "niche_platform", "viral_platform"]
    config_order = [c for c in config_order if c in df["config"].unique()]

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 3.5))
    n_configs = len(config_order)
    n_archetypes = len(arch_order)
    width = 0.8 / n_configs
    x = np.arange(n_archetypes)

    for i, config_name in enumerate(config_order):
        means_list = []
        cis_list = []

        for arch in arch_order:
            sub = df[(df["config"] == config_name) & (df["archetype"] == arch)]
            if len(sub) > 0:
                values = sub["quality_exposure"].values
                mean = np.mean(values)
                n = len(values)
                if n > 1:
                    sem = np.std(values, ddof=1) / np.sqrt(n)
                    t_crit = sp_stats.t.ppf(0.975, df=n - 1)
                    ci = t_crit * sem
                else:
                    ci = 0.0
            else:
                mean = 0.0
                ci = 0.0

            means_list.append(mean)
            cis_list.append(ci)

        offset = (i - n_configs / 2 + 0.5) * width
        color = MIXTURE_COLORS.get(config_name, "#333333")
        label = config_name.replace("_", " ").title()
        ax.bar(x + offset, means_list, width, yerr=cis_list,
               capsize=3, color=color, label=label,
               alpha=0.85, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [ARCHETYPE_LABELS.get(a, a) for a in arch_order],
        fontsize=FONT_SIZE - 2,
    )
    ax.set_ylabel("Quality Exposure")
    ax.set_title("Per-Archetype Content Quality by Platform Type")
    ax.legend(fontsize=FONT_SIZE - 2, loc="upper left")
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    _save_fig(fig, "fig_supp_archetype_satisfaction", output_dir)
