"""Visualisation for Experiment 4: Adaptive/Dynamic User Behavior.

Updated figures for naive vs realistic model comparison:
    fig11: Phase portrait -- naive (converges to single point) vs realistic
           (spreads out) trajectories. Hero comparison figure.
    fig12: Convergence dynamics -- weight evolution showing sustained diversity
           in realistic model.
    fig13: Adaptive vs baselines comparison (Spearman, Gini, Engagement)
           including naive, realistic, and static-best.
    fig_supp_satisfaction_types: Per-satisfaction-type weight trajectories
           showing how different types maintain different weights.
    fig_supp_lr_sweep: Learning rate vs final Spearman rho and convergence.

All figures follow the project's publication styling conventions.
"""

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
import seaborn as sns


# ---------------------------------------------------------------
# Consistent publication style (matching figures.py)
# ---------------------------------------------------------------
FIGURE_DPI = 300
FONT_SIZE = 11
LABEL_SIZE = 12
TITLE_SIZE = 13

# Updated colour palette for naive vs realistic
ADAPTIVE_COLORS = {
    "A_naive": "#d62728",                    # red (naive / convergent)
    "A_realistic": "#1f77b4",                # blue (realistic / diverse)
    "B_realistic": "#ff7f0e",                # orange (realistic random start)
    "D_baseline_default": "#7f7f7f",         # grey
    "D_baseline_bimodal": "#2ca02c",         # green
    # Keep old keys for backward compat
    "A_default_start": "#d62728",
    "B_random_start": "#ff7f0e",
    "D_baseline_quality_biased": "#2ca02c",
}

ADAPTIVE_LABELS = {
    "A_naive": "Naive adaptive (default start)",
    "A_realistic": "Realistic adaptive (default start)",
    "B_realistic": "Realistic adaptive (random start)",
    "D_baseline_default": "Static (platform default)",
    "D_baseline_bimodal": "Static (bimodal)",
    # Backward compat
    "A_default_start": "Adaptive (default start)",
    "B_random_start": "Adaptive (random start)",
    "D_baseline_quality_biased": "Static (quality-biased)",
}

# Satisfaction type colours
STYPE_COLORS = {
    "engagement": "#1f77b4",   # blue
    "novelty": "#ff7f0e",      # orange
    "niche": "#2ca02c",        # green
    "balanced": "#9467bd",     # purple
}


def _setup_style():
    """Apply consistent publication styling."""
    sns.set_style("whitegrid")
    matplotlib.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "legend.fontsize": FONT_SIZE - 1,
        "figure.dpi": 100,
    })


def _save_fig(fig, base_path: str):
    """Save as both PDF and PNG."""
    fig.savefig(base_path + ".pdf", dpi=FIGURE_DPI, bbox_inches="tight")
    fig.savefig(base_path + ".png", dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"  Saved: {base_path}.pdf and .png")
    plt.close(fig)


# ---------------------------------------------------------------
# Figure 11: Phase Portrait -- HERO: Naive vs Realistic
# ---------------------------------------------------------------

def plot_phase_portrait(
    weight_history_df: pd.DataFrame,
    output_dir: str = "output/paper",
):
    """Phase portrait: mean(alpha) vs mean(gamma) trajectory over time.

    Hero comparison: Naive model converges to a single point (quality-dominated),
    while realistic model maintains spread across weight space.

    Shows A_naive (red) and A_realistic (blue) trajectories, plus
    B_realistic (orange) if available.
    """
    _setup_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))

    # Determine which configs exist
    available = set(weight_history_df["config"].unique())
    configs_to_plot = []
    for c in ["A_naive", "A_realistic", "B_realistic",
              "A_default_start", "B_random_start"]:
        if c in available and c not in [x for x in configs_to_plot]:
            configs_to_plot.append(c)

    config_cmaps = {
        "A_naive": cm.Reds,
        "A_realistic": cm.Blues,
        "B_realistic": cm.Oranges,
        "A_default_start": cm.Blues,
        "B_random_start": cm.Oranges,
    }

    for config_name in configs_to_plot:
        config_data = weight_history_df[weight_history_df["config"] == config_name]
        if len(config_data) == 0:
            continue

        # Average across seeds
        avg = config_data.groupby("timestep").agg(
            alpha_mean=("alpha_mean", "mean"),
            gamma_mean=("gamma_mean", "mean"),
        ).reset_index().sort_values("timestep")

        alpha_vals = avg["alpha_mean"].values
        gamma_vals = avg["gamma_mean"].values
        timesteps = avg["timestep"].values

        t_norm = (timesteps - timesteps.min()) / max(1, timesteps.max() - timesteps.min())

        cmap = config_cmaps.get(config_name, cm.viridis)
        points = np.array([alpha_vals, gamma_vals]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        lc = LineCollection(segments, cmap=cmap, norm=plt.Normalize(0, 1),
                            linewidth=2.5, alpha=0.9)
        lc.set_array(t_norm[:-1])
        ax.add_collection(lc)

        label = ADAPTIVE_LABELS.get(config_name, config_name)
        ax.plot(alpha_vals[0], gamma_vals[0], 'o', markersize=10,
                color=cmap(0.3), label=f"{label} (start)",
                zorder=5)
        ax.plot(alpha_vals[-1], gamma_vals[-1], '*', markersize=16,
                color=cmap(0.9), markeredgecolor='black', markeredgewidth=0.5,
                label=f"{label} (t={int(timesteps[-1])})",
                zorder=6)

    # Reference diagonal
    ax.plot([0, 0.7], [0, 0.7], 'k:', alpha=0.3, linewidth=1,
            label=r"$\alpha = \gamma$ line")

    ax.set_xlabel(r"Mean $\alpha$ (history weight)", fontsize=LABEL_SIZE)
    ax.set_ylabel(r"Mean $\gamma$ (quality weight)", fontsize=LABEL_SIZE)
    ax.set_title("Phase Portrait: Naive vs Realistic Adaptation",
                 fontsize=TITLE_SIZE)

    # Set axis limits
    all_data = weight_history_df[weight_history_df["config"].isin(configs_to_plot)]
    if len(all_data) > 0:
        avg_all = all_data.groupby(["config", "timestep"]).agg(
            alpha_mean=("alpha_mean", "mean"),
            gamma_mean=("gamma_mean", "mean"),
        ).reset_index()
        a_min, a_max = avg_all["alpha_mean"].min(), avg_all["alpha_mean"].max()
        g_min, g_max = avg_all["gamma_mean"].min(), avg_all["gamma_mean"].max()
        pad = 0.05
        ax.set_xlim(max(0, a_min - pad), min(1, a_max + pad))
        ax.set_ylim(max(0, g_min - pad), min(1, g_max + pad))

    ax.legend(loc="best", fontsize=FONT_SIZE - 2, framealpha=0.9)
    ax.set_aspect("equal", adjustable="box")

    fig.tight_layout()
    _save_fig(fig, os.path.join(output_dir, "fig11_phase_portrait"))


# ---------------------------------------------------------------
# Figure 12: Convergence Dynamics -- Realistic Model
# ---------------------------------------------------------------

def plot_convergence_dynamics(
    weight_history_df: pd.DataFrame,
    system_metrics_df: pd.DataFrame,
    output_dir: str = "output/paper",
):
    """3-panel figure: weight evolution, weight std, and satisfaction.

    Left: mean(alpha) and mean(gamma) over time for naive vs realistic.
    Middle: alpha_std (weight diversity) over time -- key metric.
    Right: fraction of satisfied users over time.
    """
    _setup_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # Determine which configs to plot
    available = set(weight_history_df["config"].unique())
    configs_to_plot = [c for c in ["A_naive", "A_realistic", "B_realistic",
                                    "A_default_start", "B_random_start"]
                       if c in available]

    colors = {
        "A_naive": "#d62728", "A_realistic": "#1f77b4",
        "B_realistic": "#ff7f0e",
        "A_default_start": "#1f77b4", "B_random_start": "#ff7f0e",
    }

    # ---- Left panel: Weight evolution ----
    for config_name in configs_to_plot:
        config_data = weight_history_df[weight_history_df["config"] == config_name]
        if len(config_data) == 0:
            continue

        color = colors.get(config_name, "#333333")
        label_base = ADAPTIVE_LABELS.get(config_name, config_name)

        agg = config_data.groupby("timestep").agg(
            alpha_mean_avg=("alpha_mean", "mean"),
            alpha_mean_lo=("alpha_mean", lambda x: np.percentile(x, 5)),
            alpha_mean_hi=("alpha_mean", lambda x: np.percentile(x, 95)),
            gamma_mean_avg=("gamma_mean", "mean"),
            gamma_mean_lo=("gamma_mean", lambda x: np.percentile(x, 5)),
            gamma_mean_hi=("gamma_mean", lambda x: np.percentile(x, 95)),
        ).reset_index().sort_values("timestep")

        t = agg["timestep"].values

        ax1.plot(t, agg["alpha_mean_avg"], color=color, linewidth=2,
                 label=rf"{label_base} $\alpha$")
        ax1.fill_between(t, agg["alpha_mean_lo"], agg["alpha_mean_hi"],
                         color=color, alpha=0.15)

        ax1.plot(t, agg["gamma_mean_avg"], color=color, linewidth=2,
                 linestyle="--", label=rf"{label_base} $\gamma$")
        ax1.fill_between(t, agg["gamma_mean_lo"], agg["gamma_mean_hi"],
                         color=color, alpha=0.10)

    ax1.set_xlabel("Timestep", fontsize=LABEL_SIZE)
    ax1.set_ylabel("Mean weight value", fontsize=LABEL_SIZE)
    ax1.set_title(r"(a) Weight evolution: $\alpha$ and $\gamma$",
                  fontsize=TITLE_SIZE)
    ax1.legend(loc="best", fontsize=FONT_SIZE - 2)

    # ---- Middle panel: Weight diversity (alpha_std) ----
    for config_name in configs_to_plot:
        config_data = weight_history_df[weight_history_df["config"] == config_name]
        if len(config_data) == 0:
            continue

        color = colors.get(config_name, "#333333")
        label = ADAPTIVE_LABELS.get(config_name, config_name)

        agg = config_data.groupby("timestep").agg(
            alpha_std_avg=("alpha_std", "mean"),
            alpha_std_lo=("alpha_std", lambda x: np.percentile(x, 5)),
            alpha_std_hi=("alpha_std", lambda x: np.percentile(x, 95)),
        ).reset_index().sort_values("timestep")

        t = agg["timestep"].values
        ax2.plot(t, agg["alpha_std_avg"], color=color, linewidth=2,
                 label=label)
        ax2.fill_between(t, agg["alpha_std_lo"], agg["alpha_std_hi"],
                         color=color, alpha=0.15)

    ax2.set_xlabel("Timestep", fontsize=LABEL_SIZE)
    ax2.set_ylabel(r"Std($\alpha$) across users", fontsize=LABEL_SIZE)
    ax2.set_title(r"(b) Weight diversity ($\sigma_\alpha$)", fontsize=TITLE_SIZE)
    ax2.legend(loc="best", fontsize=FONT_SIZE - 2)

    # ---- Right panel: Fraction satisfied ----
    for config_name in configs_to_plot:
        config_data = weight_history_df[weight_history_df["config"] == config_name]
        if len(config_data) == 0:
            continue

        color = colors.get(config_name, "#333333")
        label = ADAPTIVE_LABELS.get(config_name, config_name)

        agg = config_data.groupby("timestep").agg(
            frac_satisfied_avg=("frac_satisfied", "mean"),
            frac_satisfied_lo=("frac_satisfied", lambda x: np.percentile(x, 5)),
            frac_satisfied_hi=("frac_satisfied", lambda x: np.percentile(x, 95)),
        ).reset_index().sort_values("timestep")

        t = agg["timestep"].values
        ax3.plot(t, agg["frac_satisfied_avg"], color=color, linewidth=2,
                 label=label)
        ax3.fill_between(t, agg["frac_satisfied_lo"], agg["frac_satisfied_hi"],
                         color=color, alpha=0.15)

    ax3.set_xlabel("Timestep", fontsize=LABEL_SIZE)
    ax3.set_ylabel("Fraction satisfied", fontsize=LABEL_SIZE)
    ax3.set_title("(c) User satisfaction over time", fontsize=TITLE_SIZE)
    ax3.legend(loc="best", fontsize=FONT_SIZE - 2)
    ax3.set_ylim(0, 1.05)

    fig.tight_layout()
    _save_fig(fig, os.path.join(output_dir, "fig12_convergence"))


# ---------------------------------------------------------------
# Figure 13: Adaptive vs Baselines Comparison
# ---------------------------------------------------------------

def plot_adaptive_vs_baselines(
    system_metrics_df: pd.DataFrame,
    output_dir: str = "output/paper",
):
    """3-panel comparison: Spearman, Gini, Engagement over time.

    Five lines: baseline (platform default), best static (bimodal),
    naive adaptive, realistic adaptive (default start), realistic (random start).
    """
    _setup_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Determine available configs
    available = set(system_metrics_df["config"].unique())
    configs_to_plot = [c for c in [
        "D_baseline_default",
        "D_baseline_bimodal",
        "A_naive",
        "A_realistic",
        # Backward compat
        "D_baseline_quality_biased",
        "A_default_start",
    ] if c in available]

    colors = {
        "D_baseline_default": "#7f7f7f",
        "D_baseline_bimodal": "#2ca02c",
        "D_baseline_quality_biased": "#2ca02c",
        "A_naive": "#d62728",
        "A_realistic": "#1f77b4",
        "A_default_start": "#1f77b4",
    }
    labels = {
        "D_baseline_default": "Static (platform default)",
        "D_baseline_bimodal": "Static (bimodal)",
        "D_baseline_quality_biased": "Static (quality-biased)",
        "A_naive": "Naive adaptive",
        "A_realistic": "Realistic adaptive",
        "A_default_start": "Adaptive (default start)",
    }
    linestyles = {
        "D_baseline_default": ":",
        "D_baseline_bimodal": "--",
        "D_baseline_quality_biased": "--",
        "A_naive": "-.",
        "A_realistic": "-",
        "A_default_start": "-",
    }

    panels = [
        ("spearman_rho", "Spearman rho", "(a) Quality alignment"),
        ("gini_engagement", "Gini (engagement)", "(b) Inequality"),
        ("effective_catalog_size", "Effective catalog size", "(c) Content diversity"),
    ]

    for ax, (metric, ylabel, title) in zip(axes, panels):
        for config_name in configs_to_plot:
            config_data = system_metrics_df[
                system_metrics_df["config"] == config_name
            ]
            if len(config_data) == 0:
                continue

            agg = config_data.groupby("timestep").agg(
                metric_mean=(metric, "mean"),
                metric_lo=(metric, lambda x: np.percentile(x, 5)),
                metric_hi=(metric, lambda x: np.percentile(x, 95)),
            ).reset_index().sort_values("timestep")

            t = agg["timestep"].values
            color = colors.get(config_name, "#333333")
            label = labels.get(config_name, config_name)
            ls = linestyles.get(config_name, "-")

            ax.plot(t, agg["metric_mean"], color=color, linewidth=2,
                    linestyle=ls, label=label)
            ax.fill_between(t, agg["metric_lo"], agg["metric_hi"],
                            color=color, alpha=0.12)

        ax.set_xlabel("Timestep", fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
        ax.set_title(title, fontsize=TITLE_SIZE)
        ax.legend(loc="best", fontsize=FONT_SIZE - 2)

    fig.tight_layout()
    _save_fig(fig, os.path.join(output_dir, "fig13_adaptive_comparison"))


# ---------------------------------------------------------------
# NEW: Supplementary -- Per-Satisfaction-Type Weight Trajectories
# ---------------------------------------------------------------

def plot_satisfaction_types(
    weight_history_df: pd.DataFrame,
    output_dir: str = "output/paper",
):
    """Show how different satisfaction types maintain different weights.

    2x2 grid: each panel shows alpha and gamma trajectories for one
    satisfaction type in the realistic model. Demonstrates that type
    heterogeneity is the mechanism preserving diversity.
    """
    _setup_style()
    os.makedirs(output_dir, exist_ok=True)

    # Use A_realistic config
    config_name = "A_realistic"
    config_data = weight_history_df[weight_history_df["config"] == config_name]
    if len(config_data) == 0:
        print("  No A_realistic data found. Skipping satisfaction types figure.")
        return

    # Check if per-type columns exist
    type_cols = [c for c in config_data.columns if c.startswith("alpha_mean_")]
    if not type_cols:
        print("  No per-type weight columns found. Skipping satisfaction types figure.")
        return

    stypes = ["engagement", "novelty", "niche", "balanced"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for ax, stype in zip(axes.ravel(), stypes):
        alpha_col = f"alpha_mean_{stype}"
        gamma_col = f"gamma_mean_{stype}"
        sat_col = f"frac_satisfied_{stype}"

        if alpha_col not in config_data.columns:
            ax.set_title(f"{stype.title()} (no data)", fontsize=TITLE_SIZE)
            continue

        agg = config_data.groupby("timestep").agg(
            alpha_avg=(alpha_col, "mean"),
            alpha_lo=(alpha_col, lambda x: np.percentile(x, 5)),
            alpha_hi=(alpha_col, lambda x: np.percentile(x, 95)),
            gamma_avg=(gamma_col, "mean"),
            gamma_lo=(gamma_col, lambda x: np.percentile(x, 5)),
            gamma_hi=(gamma_col, lambda x: np.percentile(x, 95)),
        ).reset_index().sort_values("timestep")

        t = agg["timestep"].values
        color = STYPE_COLORS[stype]

        ax.plot(t, agg["alpha_avg"], color=color, linewidth=2,
                label=r"$\alpha$ (history)")
        ax.fill_between(t, agg["alpha_lo"], agg["alpha_hi"],
                        color=color, alpha=0.15)

        ax.plot(t, agg["gamma_avg"], color=color, linewidth=2,
                linestyle="--", label=r"$\gamma$ (quality)")
        ax.fill_between(t, agg["gamma_lo"], agg["gamma_hi"],
                        color=color, alpha=0.10)

        # Add satisfaction on secondary axis
        if sat_col in config_data.columns:
            sat_agg = config_data.groupby("timestep").agg(
                sat_avg=(sat_col, "mean"),
            ).reset_index().sort_values("timestep")

            ax2 = ax.twinx()
            ax2.plot(sat_agg["timestep"], sat_agg["sat_avg"],
                     color="gray", linewidth=1, linestyle=":", alpha=0.6,
                     label="% satisfied")
            ax2.set_ylim(0, 1.05)
            ax2.set_ylabel("Fraction satisfied", fontsize=FONT_SIZE - 1,
                          color="gray")

        ax.set_xlabel("Timestep", fontsize=LABEL_SIZE)
        ax.set_ylabel("Mean weight", fontsize=LABEL_SIZE)
        ax.set_title(f"{stype.title()} users ({SATISFACTION_TYPE_PCT.get(stype, '?')}%)",
                     fontsize=TITLE_SIZE)
        ax.legend(loc="best", fontsize=FONT_SIZE - 2)
        ax.set_ylim(0, 1.0)

    fig.suptitle("Per-Type Weight Trajectories (Realistic Model)",
                 fontsize=TITLE_SIZE + 1, y=1.02)
    fig.tight_layout()
    _save_fig(fig, os.path.join(output_dir, "fig_supp_satisfaction_types"))


# Type percentages for labels
SATISFACTION_TYPE_PCT = {
    "engagement": 40,
    "novelty": 25,
    "niche": 20,
    "balanced": 15,
}


# ---------------------------------------------------------------
# Supplementary: Learning Rate Sweep
# ---------------------------------------------------------------

def plot_learning_rate_sweep(
    weight_history_df: pd.DataFrame,
    convergence_df: pd.DataFrame,
    system_metrics_df: pd.DataFrame,
    output_dir: str = "output/paper",
):
    """Learning rate vs final Spearman rho and convergence speed."""
    _setup_style()
    os.makedirs(output_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    lr_configs = [c for c in system_metrics_df["config"].unique()
                  if c.startswith("C_lr_")]

    if not lr_configs:
        print("  No LR sweep data found. Skipping fig_supp_lr_sweep.")
        plt.close(fig)
        return

    # ---- Left panel: Final Spearman rho by LR ----
    max_t = system_metrics_df["timestep"].max()
    final = system_metrics_df[system_metrics_df["timestep"] == max_t]

    lr_rho_data = []
    for config_name in sorted(lr_configs):
        config_final = final[final["config"] == config_name]
        if len(config_final) == 0:
            continue
        lr_val = config_final["learning_rate"].iloc[0]
        rho_mean = config_final["spearman_rho"].mean()
        rho_std = config_final["spearman_rho"].std()
        rho_se = rho_std / np.sqrt(len(config_final))
        lr_rho_data.append({
            "lr": lr_val,
            "rho_mean": rho_mean,
            "rho_se": rho_se,
        })

    if lr_rho_data:
        lr_rho_df = pd.DataFrame(lr_rho_data).sort_values("lr")
        ax1.errorbar(
            lr_rho_df["lr"], lr_rho_df["rho_mean"],
            yerr=1.96 * lr_rho_df["rho_se"],
            marker="o", markersize=8, linewidth=2, capsize=4,
            color="#1f77b4",
        )
        ax1.set_xlabel("Learning rate", fontsize=LABEL_SIZE)
        ax1.set_ylabel("Final Spearman rho", fontsize=LABEL_SIZE)
        ax1.set_title("(a) Quality alignment vs learning rate", fontsize=TITLE_SIZE)
        ax1.set_xscale("log")

    # ---- Right panel: Convergence speed by LR ----
    lr_conv_data = []
    for config_name in sorted(lr_configs):
        conv_row = convergence_df[convergence_df["config"] == config_name]
        if len(conv_row) == 0:
            continue
        lr_val = conv_row["learning_rate"].iloc[0]
        conv_t = conv_row["convergence_timestep"].iloc[0]
        converged = conv_row["converged"].iloc[0]
        lr_conv_data.append({
            "lr": lr_val,
            "convergence_t": conv_t if converged else np.nan,
            "converged": converged,
        })

    if lr_conv_data:
        lr_conv_df = pd.DataFrame(lr_conv_data).sort_values("lr")
        converged_mask = lr_conv_df["converged"] == True

        if converged_mask.any():
            ax2.plot(
                lr_conv_df.loc[converged_mask, "lr"],
                lr_conv_df.loc[converged_mask, "convergence_t"],
                "o-", markersize=8, linewidth=2, color="#2ca02c",
                label="Converged",
            )
        if (~converged_mask).any():
            nc = lr_conv_df[~converged_mask]
            ax2.plot(
                nc["lr"], [max_t] * len(nc),
                "o", markersize=8, markerfacecolor="none",
                markeredgecolor="#d62728", markeredgewidth=2,
                label="Not converged",
            )

        ax2.set_xlabel("Learning rate", fontsize=LABEL_SIZE)
        ax2.set_ylabel("Convergence timestep", fontsize=LABEL_SIZE)
        ax2.set_title("(b) Convergence speed vs learning rate", fontsize=TITLE_SIZE)
        ax2.set_xscale("log")
        ax2.legend(loc="best", fontsize=FONT_SIZE - 2)

    fig.tight_layout()
    _save_fig(fig, os.path.join(output_dir, "fig_supp_lr_sweep"))


# ---------------------------------------------------------------
# Generate all E4 figures
# ---------------------------------------------------------------

def generate_all_e4_figures(
    system_metrics_df: pd.DataFrame,
    weight_history_df: pd.DataFrame,
    convergence_df: pd.DataFrame,
    output_dir: str = "output/paper",
):
    """Generate all Experiment 4 figures.

    Produces five figures: phase portrait, convergence dynamics,
    adaptive vs baselines comparison, per-satisfaction-type trajectories,
    and learning rate sweep.
    """
    print("Generating Experiment 4 figures...")

    if len(weight_history_df) > 0:
        plot_phase_portrait(weight_history_df, output_dir)
        plot_convergence_dynamics(weight_history_df, system_metrics_df, output_dir)

    if len(system_metrics_df) > 0:
        plot_adaptive_vs_baselines(system_metrics_df, output_dir)

    if len(weight_history_df) > 0:
        plot_satisfaction_types(weight_history_df, output_dir)

    if len(weight_history_df) > 0 and len(convergence_df) > 0:
        plot_learning_rate_sweep(
            weight_history_df, convergence_df, system_metrics_df, output_dir
        )

    print("All E4 figures generated.")
