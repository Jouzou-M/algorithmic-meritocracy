"""Figures for Experiment 3: Partial Adoption / Gradual Rollout.

Two publication-quality figures:
  fig10_dose_response: Adoption rate vs Spearman rho (random + quality_seeker)
  fig_supp_externality: Adopter vs non-adopter quality exposure

Follows ICML 2026 formatting conventions from generate_paper_figures.py:
  - Single-column width: 3.25 inches
  - Full page width: 6.75 inches
  - DPI: 300, Font: 10pt minimum
  - Colourblind-friendly palette
"""

import os
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as sp_stats

from src.experiments.run_e3_adoption import fit_dose_response


# ---------------------------------------------------------------
# ICML 2026 style constants (consistent with generate_paper_figures.py)
# ---------------------------------------------------------------
SINGLE_COL = 3.25
DOUBLE_COL = 6.75
DPI = 300
FONT_SIZE = 10
LABEL_SIZE = 11
TITLE_SIZE = 12

# Colourblind-friendly colours for the two scenarios
SCENARIO_COLORS = {
    "random": "#1f77b4",          # blue
    "quality_seeker": "#d62728",  # red
}
SCENARIO_LABELS = {
    "random": "Random Adoption",
    "quality_seeker": "Quality-Seeker Adoption",
}
SCENARIO_MARKERS = {
    "random": "o",
    "quality_seeker": "s",
}


def setup_style():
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


def save_fig(fig, name, output_dir="output/paper"):
    """Save figure as both PDF and PNG."""
    os.makedirs(output_dir, exist_ok=True)
    for ext in ["pdf", "png"]:
        path = os.path.join(output_dir, f"{name}.{ext}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"  Saved: {name}.pdf / .png")
    plt.close(fig)


# ---------------------------------------------------------------
# Figure 10: Dose-Response Curve
# ---------------------------------------------------------------

def plot_dose_response(
    results_df: pd.DataFrame,
    output_dir: str = "output/paper",
    show_fit: bool = True,
) -> None:
    """Dose-response curve: adoption rate vs Spearman rho.

    Two lines (random vs quality_seeker scenarios) with 95% CI bands.
    Horizontal dashed line at baseline (p=0).
    Optionally overlay the best-fit parametric curve.

    Args:
        results_df: Must have columns [adoption_rate, scenario, spearman_rho].
            Typically the full system-level results at t=99.
        output_dir: Directory to save figures.
        show_fit: Whether to overlay best-fit curve.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL + 0.5, 3.5))

    scenarios = ["random", "quality_seeker"]

    for scenario in scenarios:
        sub = results_df[results_df["scenario"] == scenario]
        if len(sub) == 0:
            continue

        # Aggregate by adoption rate
        agg = sub.groupby("adoption_rate").agg(
            rho_mean=("spearman_rho", "mean"),
            rho_std=("spearman_rho", "std"),
            rho_count=("spearman_rho", "count"),
        ).reset_index()

        n = agg["rho_count"].values
        t_crit = sp_stats.t.ppf(0.975, df=np.maximum(n - 1, 1))
        sem = agg["rho_std"].values / np.sqrt(n)
        ci = t_crit * sem

        x = agg["adoption_rate"].values
        y = agg["rho_mean"].values

        color = SCENARIO_COLORS[scenario]
        label = SCENARIO_LABELS[scenario]
        marker = SCENARIO_MARKERS[scenario]

        # Main line with markers
        ax.plot(x, y, marker=marker, color=color, label=label,
                linewidth=1.8, markersize=5, zorder=3)

        # CI band
        ax.fill_between(x, y - ci, y + ci, color=color, alpha=0.15)

        # Best-fit curve overlay
        if show_fit:
            fit_result = fit_dose_response(sub, metric="spearman_rho")
            if fit_result["best_model"] != "none" and len(fit_result["x_fit"]) > 0:
                ax.plot(fit_result["x_fit"], fit_result["y_fit"],
                        "--", color=color, alpha=0.5, linewidth=1.0)

    # Baseline line (p=0 value)
    baseline_sub = results_df[results_df["adoption_rate"] == 0.0]
    if len(baseline_sub) > 0:
        baseline_rho = baseline_sub["spearman_rho"].mean()
        ax.axhline(y=baseline_rho, color="gray", linestyle=":",
                    linewidth=0.8, alpha=0.6,
                    label=f"Baseline (p=0): {baseline_rho:.3f}")

    ax.set_xlabel("Adoption Rate (p)")
    ax.set_ylabel("Spearman $\\rho$ (Quality-Engagement)")
    ax.set_title("Dose-Response: Adoption Rate vs Quality Alignment")
    ax.legend(loc="lower right", fontsize=FONT_SIZE - 2)
    ax.set_xlim(-0.02, 1.02)

    save_fig(fig, "fig10_dose_response", output_dir)


# ---------------------------------------------------------------
# Figure: Dose-Response for multiple metrics (2-panel)
# ---------------------------------------------------------------

def plot_dose_response_multi(
    results_df: pd.DataFrame,
    output_dir: str = "output/paper",
) -> None:
    """Two-panel dose-response: Spearman rho and Gini engagement.

    Left panel: adoption rate vs Spearman rho (want higher = better)
    Right panel: adoption rate vs Gini engagement (want lower = more equal)

    Args:
        results_df: Full system-level results at t=99.
        output_dir: Directory to save figures.
    """
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.5))

    metrics = [
        ("spearman_rho", "Spearman $\\rho$", "Quality Alignment"),
        ("gini_engagement", "Gini (Engagement)", "Engagement Inequality"),
    ]

    for idx, (metric, ylabel, title) in enumerate(metrics):
        ax = axes[idx]

        for scenario in ["random", "quality_seeker"]:
            sub = results_df[results_df["scenario"] == scenario]
            if len(sub) == 0:
                continue

            agg = sub.groupby("adoption_rate").agg(
                metric_mean=(metric, "mean"),
                metric_std=(metric, "std"),
                metric_count=(metric, "count"),
            ).reset_index()

            n = agg["metric_count"].values
            t_crit = sp_stats.t.ppf(0.975, df=np.maximum(n - 1, 1))
            sem = agg["metric_std"].values / np.sqrt(n)
            ci = t_crit * sem

            x = agg["adoption_rate"].values
            y = agg["metric_mean"].values

            color = SCENARIO_COLORS[scenario]
            label = SCENARIO_LABELS[scenario]
            marker = SCENARIO_MARKERS[scenario]

            ax.plot(x, y, marker=marker, color=color, label=label,
                    linewidth=1.8, markersize=4, zorder=3)
            ax.fill_between(x, y - ci, y + ci, color=color, alpha=0.15)

        ax.set_xlabel("Adoption Rate (p)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=FONT_SIZE)
        ax.set_xlim(-0.02, 1.02)
        if idx == 0:
            ax.legend(loc="lower right", fontsize=FONT_SIZE - 2)

    fig.suptitle("Partial Adoption: System-Level Effects",
                 fontsize=TITLE_SIZE, y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig10_dose_response_multi", output_dir)


# ---------------------------------------------------------------
# Supplementary: Externality Analysis
# ---------------------------------------------------------------

def plot_externality(
    group_metrics_df: pd.DataFrame,
    output_dir: str = "output/paper",
) -> None:
    """Externality analysis: adopter vs non-adopter engagement rates.

    X-axis: adoption rate.
    Two lines: adopter engagement rate, non-adopter engagement rate.
    Shows whether non-adopters benefit (positive externality) from
    adopters' quality-seeking choices.

    Args:
        group_metrics_df: Must have columns [adoption_rate, scenario,
            adopter_engagement_rate, nonadopter_engagement_rate].
        output_dir: Directory to save figures.
    """
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.5))

    scenarios = ["random", "quality_seeker"]
    group_colors = {
        "adopter": "#2ca02c",      # green
        "nonadopter": "#ff7f0e",   # orange
    }
    group_labels = {
        "adopter": "Adopters",
        "nonadopter": "Non-Adopters",
    }

    for ax_idx, scenario in enumerate(scenarios):
        ax = axes[ax_idx]
        sub = group_metrics_df[group_metrics_df["scenario"] == scenario]
        if len(sub) == 0:
            continue

        for group, col in [("adopter", "adopter_engagement_rate"),
                           ("nonadopter", "nonadopter_engagement_rate")]:
            # Aggregate by adoption rate
            valid = sub.dropna(subset=[col])
            if len(valid) == 0:
                continue

            agg = valid.groupby("adoption_rate").agg(
                rate_mean=(col, "mean"),
                rate_std=(col, "std"),
                rate_count=(col, "count"),
            ).reset_index()

            # Filter out rates where we have no data for this group
            # (e.g., no non-adopters at p=1.0, no adopters at p=0.0)
            agg = agg[agg["rate_count"] > 0]

            n = agg["rate_count"].values
            t_crit = sp_stats.t.ppf(0.975, df=np.maximum(n - 1, 1))
            sem = agg["rate_std"].values / np.sqrt(n)
            ci = t_crit * sem

            x = agg["adoption_rate"].values
            y = agg["rate_mean"].values

            color = group_colors[group]
            label = group_labels[group]
            marker = "o" if group == "adopter" else "s"

            ax.plot(x, y, marker=marker, color=color, label=label,
                    linewidth=1.8, markersize=4, zorder=3)
            ax.fill_between(x, y - ci, y + ci, color=color, alpha=0.15)

        ax.set_xlabel("Adoption Rate (p)")
        ax.set_ylabel("Engagement Rate")
        ax.set_title(SCENARIO_LABELS[scenario], fontsize=FONT_SIZE)
        ax.legend(loc="best", fontsize=FONT_SIZE - 2)
        ax.set_xlim(-0.02, 1.02)

    fig.suptitle("Externality Analysis: Adopter vs Non-Adopter Engagement",
                 fontsize=TITLE_SIZE, y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig_supp_externality", output_dir)


# ---------------------------------------------------------------
# All-in-one plotting function
# ---------------------------------------------------------------

def generate_all_e3_figures(
    system_df: Optional[pd.DataFrame] = None,
    group_df: Optional[pd.DataFrame] = None,
    output_dir: str = "output/paper",
) -> None:
    """Generate all Experiment 3 figures from saved CSV data.

    Loads data from output/data/ if not provided directly.

    Args:
        system_df: System-level results. If None, loads from CSV.
        group_df: Group-level results. If None, loads from CSV.
        output_dir: Directory to save figures.
    """
    data_dir = "output/data"

    if system_df is None:
        csv_path = os.path.join(data_dir, "experiment_3_partial_adoption.csv")
        if os.path.exists(csv_path):
            system_df = pd.read_csv(csv_path)
        else:
            print("  ERROR: experiment_3_partial_adoption.csv not found")
            return

    if group_df is None:
        csv_path = os.path.join(data_dir, "experiment_3_group_metrics.csv")
        if os.path.exists(csv_path):
            group_df = pd.read_csv(csv_path)
        else:
            print("  WARNING: experiment_3_group_metrics.csv not found, skipping externality plot")
            group_df = None

    # Filter to final timestep for dose-response
    final_t = system_df["timestep"].max()
    final_df = system_df[system_df["timestep"] == final_t]

    print("  Generating dose-response curve...")
    plot_dose_response(final_df, output_dir)

    print("  Generating multi-panel dose-response...")
    plot_dose_response_multi(final_df, output_dir)

    if group_df is not None:
        print("  Generating externality analysis...")
        plot_externality(group_df, output_dir)

    print("  All E3 figures generated.")
