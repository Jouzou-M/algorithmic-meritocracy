"""Pareto frontier and distribution comparison figures for Experiment 1.

Generates publication-quality figures showing the trade-offs between
quality-alignment (Spearman rho), engagement, and diversity (ECS) across
the 7 static weight distributions.

ICML 2026 formatting:
- Single-column width:  3.25 inches
- Full page width:      6.75 inches (two-column span)
- Font: 10pt minimum for readability
- Colourblind-friendly palette throughout

Figures produced:
- fig8_pareto_frontier.pdf/.png: 1x3 subplot with 2D Pareto projections
- fig_supp_distribution_comparison.pdf/.png: Time series of key metrics
"""

import os
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------
# ICML 2026 figure constants (matching generate_paper_figures.py)
# ---------------------------------------------------------------
SINGLE_COL = 3.25    # inches (one column)
DOUBLE_COL = 6.75    # inches (full page width, two-column span)
DPI = 300
FONT_SIZE = 10
LABEL_SIZE = 11
TITLE_SIZE = 12

# Colorblind-safe palette for 7 distributions
# Using Wong (2011) colorblind palette + IBM Design Library
DIST_COLORS = {
    "platform_default": "#999999",   # grey (baseline)
    "all_quality":      "#0072B2",   # blue
    "all_history":      "#D55E00",   # vermillion
    "uniform_random":   "#009E73",   # bluish green
    "quality_biased":   "#56B4E9",   # sky blue
    "discovery_biased": "#E69F00",   # orange
    "bimodal":          "#CC79A7",   # reddish purple
}

DIST_LABELS = {
    "platform_default": "Platform Default",
    "all_quality":      "All Quality",
    "all_history":      "All History",
    "uniform_random":   "Uniform Random",
    "quality_biased":   "Quality Biased",
    "discovery_biased": "Discovery Biased",
    "bimodal":          "Bimodal",
}

DIST_MARKERS = {
    "platform_default": "*",   # star for baseline
    "all_quality":      "o",
    "all_history":      "s",
    "uniform_random":   "D",
    "quality_biased":   "^",
    "discovery_biased": "v",
    "bimodal":          "P",
}


def setup_style():
    """Apply ICML 2026 publication styling."""
    sns.set_style("whitegrid")
    matplotlib.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "legend.fontsize": FONT_SIZE - 2,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 1,
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig, name, output_dir="output/paper"):
    """Save figure as both PDF and PNG."""
    os.makedirs(output_dir, exist_ok=True)
    for ext in ["pdf", "png"]:
        path = os.path.join(output_dir, f"{name}.{ext}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"  Saved: {name}.pdf / .png")
    plt.close(fig)


def _plot_pareto_panel(
    ax,
    agg_df: pd.DataFrame,
    x_metric: str,
    y_metric: str,
    x_label: str,
    y_label: str,
    pareto_mask: np.ndarray,
    title: str = "",
):
    """Plot a single 2D Pareto projection panel.

    Shows one point per distribution (mean value at t=99) with error bars
    from the CI. Pareto-optimal points are connected with a dashed line.
    Platform default is highlighted with a star marker.

    Args:
        ax: Matplotlib axes to plot on.
        agg_df: Aggregated results (one row per distribution).
        x_metric: Column name for x-axis (without _mean suffix).
        y_metric: Column name for y-axis (without _mean suffix).
        x_label: Display label for x-axis.
        y_label: Display label for y-axis.
        pareto_mask: Boolean array indicating Pareto-optimal points.
        title: Panel title.
    """
    x_mean = f"{x_metric}_mean"
    y_mean = f"{y_metric}_mean"
    x_ci_lo = f"{x_metric}_ci_lo"
    x_ci_hi = f"{x_metric}_ci_hi"
    y_ci_lo = f"{y_metric}_ci_lo"
    y_ci_hi = f"{y_metric}_ci_hi"

    for i, (_, row) in enumerate(agg_df.iterrows()):
        dist = row["distribution"]
        color = DIST_COLORS.get(dist, "#333333")
        marker = DIST_MARKERS.get(dist, "o")
        label = DIST_LABELS.get(dist, dist)

        x_val = row[x_mean]
        y_val = row[y_mean]

        # Error bars (CI width)
        x_err_lo = x_val - row.get(x_ci_lo, x_val)
        x_err_hi = row.get(x_ci_hi, x_val) - x_val
        y_err_lo = y_val - row.get(y_ci_lo, y_val)
        y_err_hi = row.get(y_ci_hi, y_val) - y_val

        markersize = 12 if dist == "platform_default" else 8
        zorder = 10 if dist == "platform_default" else 5

        ax.errorbar(
            x_val, y_val,
            xerr=[[x_err_lo], [x_err_hi]],
            yerr=[[y_err_lo], [y_err_hi]],
            fmt=marker,
            color=color,
            markersize=markersize,
            markeredgecolor="black" if dist == "platform_default" else color,
            markeredgewidth=1.0 if dist == "platform_default" else 0.5,
            capsize=3,
            capthick=1,
            elinewidth=1,
            label=label,
            zorder=zorder,
        )

    # Connect Pareto-optimal points with dashed line
    pareto_rows = agg_df[pareto_mask].copy()
    if len(pareto_rows) > 1:
        # Sort by x for a sensible connecting line
        pareto_rows = pareto_rows.sort_values(x_mean)
        ax.plot(
            pareto_rows[x_mean].values,
            pareto_rows[y_mean].values,
            "k--",
            alpha=0.4,
            linewidth=1.2,
            zorder=1,
            label="_nolegend_",
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title:
        ax.set_title(title, fontsize=FONT_SIZE)


def plot_pareto_frontier(
    agg_df: pd.DataFrame,
    output_dir: str = "output/paper",
):
    """Create a 1x3 subplot figure showing 2D Pareto projections.

    Panel 1: Spearman rho vs Total Engagement
    Panel 2: Spearman rho vs Effective Catalog Size
    Panel 3: Total Engagement vs Effective Catalog Size

    Each panel:
    - 7 points (one per distribution) with error bars
    - Pareto front connected by dashed line
    - Platform default highlighted with star marker
    - Colorblind-safe colors

    Args:
        agg_df: Aggregated results from aggregate_experiment_1.
        output_dir: Directory to save figures.

    Returns:
        The matplotlib figure.
    """
    setup_style()

    # Import Pareto computation
    from src.experiments.run_e1_static import compute_pareto_front

    # Compute Pareto front across 3 key objectives
    pareto_metrics = ["spearman_rho_mean", "total_engagement_mean", "effective_catalog_size_mean"]
    points = agg_df[pareto_metrics].values
    pareto_mask = compute_pareto_front(points)

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL, 3.0))

    # Panel 1: Spearman rho vs Total Engagement
    _plot_pareto_panel(
        axes[0], agg_df,
        x_metric="total_engagement",
        y_metric="spearman_rho",
        x_label="Total Engagement",
        y_label=r"Spearman $\rho$ (Quality-Engagement)",
        pareto_mask=pareto_mask,
        title="(a) Quality vs Engagement",
    )

    # Panel 2: Spearman rho vs Effective Catalog Size
    _plot_pareto_panel(
        axes[1], agg_df,
        x_metric="effective_catalog_size",
        y_metric="spearman_rho",
        x_label="Effective Catalog Size",
        y_label=r"Spearman $\rho$",
        pareto_mask=pareto_mask,
        title="(b) Quality vs Diversity",
    )

    # Panel 3: Total Engagement vs Effective Catalog Size
    _plot_pareto_panel(
        axes[2], agg_df,
        x_metric="effective_catalog_size",
        y_metric="total_engagement",
        x_label="Effective Catalog Size",
        y_label="Total Engagement",
        pareto_mask=pareto_mask,
        title="(c) Engagement vs Diversity",
    )

    # Single legend below all panels
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.18),
        fontsize=FONT_SIZE - 2,
        frameon=True,
    )

    fig.suptitle(
        "Pareto Trade-offs Across User Weight Distributions (t=99)",
        fontsize=TITLE_SIZE,
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "fig8_pareto_frontier", output_dir)

    return fig


def plot_distribution_comparison(
    results_df: pd.DataFrame,
    output_dir: str = "output/paper",
):
    """Time series comparison of key metrics across distributions.

    3-panel figure: Spearman rho, Effective Catalog Size, Total Engagement
    over time. One line per distribution with CI bands computed across seeds.

    Args:
        results_df: Full results from run_experiment_1 (all timesteps, all seeds).
        output_dir: Directory to save figures.

    Returns:
        The matplotlib figure.
    """
    setup_style()

    from scipy import stats as sp_stats

    # Aggregate by distribution x timestep
    metric_panels = [
        ("spearman_rho", r"Spearman $\rho$ (Quality-Engagement)", None),
        ("effective_catalog_size", "Effective Catalog Size", None),
        ("total_engagement", "Total Engagement", None),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL, 3.0))

    for panel_idx, (metric, ylabel, ylim) in enumerate(metric_panels):
        ax = axes[panel_idx]

        for dist_name in DIST_COLORS:
            dist_data = results_df[results_df["distribution"] == dist_name]
            if len(dist_data) == 0:
                continue

            # Aggregate across seeds per timestep
            agg = dist_data.groupby("timestep").agg(
                mean=(metric, "mean"),
                std=(metric, "std"),
                count=(metric, "count"),
            ).reset_index()

            n = agg["count"].values
            t_crit = sp_stats.t.ppf(0.975, df=np.maximum(n - 1, 1))
            sem = agg["std"].values / np.sqrt(n)
            ci_half = t_crit * sem

            color = DIST_COLORS[dist_name]
            label = DIST_LABELS[dist_name]

            ax.plot(
                agg["timestep"], agg["mean"],
                color=color,
                label=label,
                linewidth=1.5,
            )
            ax.fill_between(
                agg["timestep"],
                agg["mean"] - ci_half,
                agg["mean"] + ci_half,
                color=color,
                alpha=0.1,
            )

        ax.set_xlabel("Timestep")
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(ylim)

    # Panel titles
    axes[0].set_title("(a) Quality Alignment", fontsize=FONT_SIZE)
    axes[1].set_title("(b) Content Diversity", fontsize=FONT_SIZE)
    axes[2].set_title("(c) Platform Engagement", fontsize=FONT_SIZE)

    # Single legend below
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.18),
        fontsize=FONT_SIZE - 2,
        frameon=True,
    )

    fig.suptitle(
        "Metric Evolution Under Different User Weight Distributions",
        fontsize=TITLE_SIZE,
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "fig_supp_distribution_comparison", output_dir)

    return fig


if __name__ == "__main__":
    print("Generating Experiment 1 figures...")

    # Load pre-computed data
    results_path = "output/data/experiment_1_static_distributions.csv"
    agg_path = "output/data/experiment_1_aggregated.csv"

    if not os.path.exists(results_path) or not os.path.exists(agg_path):
        print("ERROR: Run experiment first (run_e1_static.py)")
        exit(1)

    results_df = pd.read_csv(results_path)
    agg_df = pd.read_csv(agg_path)

    print("\n[1/2] Pareto frontier figure...")
    plot_pareto_frontier(agg_df)

    print("\n[2/2] Distribution comparison figure...")
    plot_distribution_comparison(results_df)

    print("\nDone!")
