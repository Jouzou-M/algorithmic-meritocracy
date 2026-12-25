"""Publication-quality figure generators for the paper.

Seven figures needed (implementing the Phase 3 subset now):
1. Gini coefficient of engagement over time (per algorithm config)
2. Meritocracy ratio over time (showing decline)
3. Scatter: true quality vs engagement at timesteps 0, 25, 50, 99
4. Causal diagram (DAG) — Phase 4
5. Bar chart: variance decomposition — Phase 4
6. Intervention comparison — Phase 5
7. Power law fit validation (against Strauss et al. α≈2)

All figures use matplotlib + seaborn with consistent NeurIPS styling.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

# ---------------------------------------------------------------
# Global figure style — NeurIPS publication quality
# ---------------------------------------------------------------
FIGURE_DPI = 300
FIGURE_FORMAT = "pdf"
FONT_SIZE = 11
LABEL_SIZE = 12
TITLE_SIZE = 13

# Colourblind-friendly palette (3 colours for 3 algorithm configs)
CONFIG_COLORS = {
    "history_dominated": "#d62728",   # red
    "balanced": "#2ca02c",            # green
    "quality_dominated": "#1f77b4",   # blue
    "default": "#7f7f7f",             # grey
}
CONFIG_LABELS = {
    "history_dominated": r"History-dominated ($\alpha$=0.7)",
    "balanced": r"Balanced ($\alpha$=$\beta$=$\gamma$)",
    "quality_dominated": r"Quality-dominated ($\gamma$=0.7)",
    "default": "Default",
}


def _setup_style():
    """Apply consistent publication styling."""
    sns.set_style("whitegrid")
    matplotlib.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "legend.fontsize": FONT_SIZE - 1,
        "figure.dpi": 100,  # screen; save uses FIGURE_DPI
    })


def _save_or_show(fig, save_path: Optional[str]):
    """Save figure to file or show interactively."""
    if save_path:
        fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------
# Figure 1: Gini coefficient over time
# ---------------------------------------------------------------

def plot_gini_over_time(
    metrics_by_config: Dict[str, pd.DataFrame],
    metric_col: str = "gini_engagement",
    save_path: Optional[str] = None,
) -> None:
    """Fig 1: Gini coefficient of engagement over time.

    One line per algorithm configuration. Shows increasing inequality
    as the feedback loop compounds.

    Args:
        metrics_by_config: Dict mapping config name → metrics DataFrame
            (output of compute_metrics_over_time).
        metric_col: Which Gini column to plot.
        save_path: If provided, saves figure to this path.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    for name, metrics_df in metrics_by_config.items():
        color = CONFIG_COLORS.get(name, "#333333")
        label = CONFIG_LABELS.get(name, name)
        ax.plot(
            metrics_df["timestep"],
            metrics_df[metric_col],
            color=color, label=label, linewidth=2,
        )

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Gini Coefficient")
    ax.set_title("Engagement Inequality Over Time")
    ax.legend(loc="best")
    ax.set_ylim(bottom=0)

    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure 2: Meritocracy ratio over time
# ---------------------------------------------------------------

def plot_meritocracy_ratio_over_time(
    metrics_by_config: Dict[str, pd.DataFrame],
    save_path: Optional[str] = None,
) -> None:
    """Fig 2: Meritocracy ratio over time.

    Shows the ratio declining as the feedback loop compounds — the
    central finding of the paper.

    Args:
        metrics_by_config: Dict mapping config name → metrics DataFrame.
        save_path: If provided, saves figure.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    for name, metrics_df in metrics_by_config.items():
        color = CONFIG_COLORS.get(name, "#333333")
        label = CONFIG_LABELS.get(name, name)
        ax.plot(
            metrics_df["timestep"],
            metrics_df["meritocracy_ratio"],
            color=color, label=label, linewidth=2,
        )

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Meritocracy Ratio")
    ax.set_title("Meritocracy Ratio Over Time\n(higher = more quality-driven)")
    ax.legend(loc="best")
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="_nolegend_")

    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure 3: Quality vs engagement scatter
# ---------------------------------------------------------------

def plot_quality_vs_engagement_scatter(
    df: pd.DataFrame,
    timesteps: Optional[List[int]] = None,
    config_name: str = "default",
    save_path: Optional[str] = None,
) -> None:
    """Fig 3: Scatter plots of true quality vs engagement.

    2x2 grid at selected timesteps. Should show correlation degrading
    over time as the algorithm amplifies initial advantages.

    Args:
        df: Full simulation DataFrame (single config run).
        timesteps: Which timesteps to plot. Default [0, 25, 50, 99].
        config_name: Name for the plot title.
        save_path: If provided, saves figure.
    """
    if timesteps is None:
        timesteps = [0, 25, 50, 99]

    _setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes = axes.flatten()

    for idx, t in enumerate(timesteps):
        ax = axes[idx]
        sub = df[df["timestep"] == t]
        if len(sub) == 0:
            ax.set_title(f"Timestep {t} (no data)")
            continue

        corr = sub["content_quality"].corr(sub["engagement_received"])

        ax.scatter(
            sub["content_quality"],
            sub["engagement_received"],
            alpha=0.3, s=12, color=CONFIG_COLORS.get(config_name, "#1f77b4"),
            edgecolors="none",
        )
        ax.set_xlabel("Content Quality (ground truth)")
        ax.set_ylabel("Engagement Received")
        ax.set_title(f"Timestep {t}  (r = {corr:.3f})")

        # Add regression line
        z = np.polyfit(sub["content_quality"], sub["engagement_received"], 1)
        p = np.poly1d(z)
        x_line = np.linspace(0, 1, 100)
        ax.plot(x_line, p(x_line), "r--", alpha=0.7, linewidth=1.5)

    fig.suptitle(
        f"Content Quality vs Engagement ({CONFIG_LABELS.get(config_name, config_name)})",
        fontsize=TITLE_SIZE, y=1.02,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure 7: Power law fit
# ---------------------------------------------------------------

def plot_power_law_fit(
    df: pd.DataFrame,
    timestep: int = 99,
    save_path: Optional[str] = None,
) -> None:
    """Fig 7: Power law fit validation.

    Shows that simulated engagement distribution follows a power law.
    Validates against Strauss et al. empirical findings (alpha ≈ 2).

    Plots the complementary CDF (CCDF) on log-log axes — a power law
    appears as a straight line.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to use for the fit.
        save_path: If provided, saves figure.
    """
    from src.analysis.replication_metrics import fit_power_law_exponent

    _setup_style()
    sub = df[df["timestep"] == timestep]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, (col, title) in enumerate([
        ("engagement_received", "Engagement Distribution"),
        ("visibility_allocated", "Visibility Distribution"),
    ]):
        ax = axes[idx]
        values = sub[col].values
        values = values[values > 0]

        if len(values) < 10:
            ax.set_title(f"{title} (insufficient data)")
            continue

        # CCDF: P(X > x)
        sorted_vals = np.sort(values)[::-1]
        ccdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)

        ax.loglog(sorted_vals, ccdf, "o", markersize=3, alpha=0.5, color="#1f77b4")

        # Fit power law
        alpha_est, se = fit_power_law_exponent(values)

        # Overlay theoretical power law line
        x_fit = np.linspace(sorted_vals[-1], sorted_vals[0], 100)
        x_min = sorted_vals[-1]
        y_fit = (x_fit / x_min) ** (-alpha_est + 1)  # CCDF of Pareto
        y_fit = y_fit / y_fit[0]  # normalise
        ax.loglog(x_fit, y_fit, "r--", linewidth=2,
                  label=rf"$\alpha$ = {alpha_est:.2f} $\pm$ {se:.2f}")

        ax.set_xlabel(col.replace("_", " ").title())
        ax.set_ylabel("P(X > x)")
        ax.set_title(f"{title} (t={timestep})")
        ax.legend(fontsize=FONT_SIZE - 1)

    fig.suptitle(
        r"Power Law Fit Validation (cf. Strauss et al. $\alpha$ $\approx$ 2)",
        fontsize=TITLE_SIZE,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure: Multi-metric replication dashboard
# ---------------------------------------------------------------

def plot_replication_dashboard(
    metrics_by_config: Dict[str, pd.DataFrame],
    save_path: Optional[str] = None,
) -> None:
    """Multi-panel dashboard showing all replication metrics.

    4 panels: Gini, Avg Popularity, Aggregate Diversity, Concentration.
    One line per algorithm config.

    Args:
        metrics_by_config: Dict mapping config name → metrics DataFrame.
        save_path: If provided, saves figure.
    """
    _setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    panels = [
        ("gini_engagement", "Engagement Gini Coefficient", axes[0, 0]),
        ("avg_popularity", "Avg Recommendation Popularity", axes[0, 1]),
        ("aggregate_diversity", "Aggregate Diversity", axes[1, 0]),
        ("engagement_concentration_top10pct", "Top 10% Engagement Share", axes[1, 1]),
    ]

    for col, title, ax in panels:
        for name, metrics_df in metrics_by_config.items():
            color = CONFIG_COLORS.get(name, "#333333")
            label = CONFIG_LABELS.get(name, name)
            ax.plot(
                metrics_df["timestep"], metrics_df[col],
                color=color, label=label, linewidth=2,
            )
        ax.set_xlabel("Timestep")
        ax.set_ylabel(title.split("(")[0].strip())
        ax.set_title(title)

    # Single legend for all panels
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), fontsize=FONT_SIZE)

    fig.suptitle(
        "Replication Baseline: Feedback Loop Dynamics (Mansoury et al.)",
        fontsize=TITLE_SIZE + 1, y=1.02,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure 4: Causal DAG (drawn with matplotlib patches)
# ---------------------------------------------------------------

def plot_causal_diagram(save_path: Optional[str] = None) -> None:
    """Fig 4: Causal DAG showing the feedback loop structure.

    Nodes: True Quality, Algorithm Score, Visibility, Engagement,
           Creator History (the feedback path).

    The diagram makes explicit which paths are causal (quality -> engagement)
    vs algorithmic (history -> visibility -> engagement), and where the
    feedback loop closes (engagement -> history -> next timestep).

    Uses matplotlib patches rather than graphviz to avoid extra dependencies.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Node positions: (x, y)
    nodes = {
        "True Quality":     (2.0, 6.5),
        "Content Quality\n(noisy estimate)": (2.0, 4.5),
        "Creator History":  (5.0, 6.5),
        "Algorithm Score":  (5.0, 4.5),
        "Visibility":       (5.0, 2.5),
        "Engagement":       (8.0, 2.5),
        "Follower Count":   (8.0, 6.5),
    }

    # Draw nodes as rounded boxes
    box_style = dict(
        boxstyle="round,pad=0.4", facecolor="white",
        edgecolor="black", linewidth=1.5,
    )
    highlight_box = dict(
        boxstyle="round,pad=0.4", facecolor="#ffffcc",
        edgecolor="#d62728", linewidth=2.0,
    )

    for name, (x, y) in nodes.items():
        style = highlight_box if name == "Creator History" else box_style
        ax.text(x, y, name, ha="center", va="center",
                fontsize=10, fontweight="bold", bbox=style)

    # Edges: (from, to, label, color, style)
    edges = [
        ("True Quality", "Content Quality\n(noisy estimate)", "", "#333", "-"),
        ("Content Quality\n(noisy estimate)", "Algorithm Score", r"$\gamma$", "#2ca02c", "-"),
        ("Creator History", "Algorithm Score", r"$\alpha$", "#d62728", "-"),
        ("Algorithm Score", "Visibility", "", "#333", "-"),
        ("Visibility", "Engagement", "exposure", "#1f77b4", "-"),
        ("True Quality", "Engagement", "direct\nquality\neffect", "#2ca02c", "--"),
        ("Follower Count", "Creator History", "initial\nadvantage", "#ff7f0e", "--"),
    ]

    # Feedback loop edge (curved)
    feedback_edge = ("Engagement", "Creator History", "FEEDBACK\nLOOP", "#d62728", "-")

    for (src, dst, label, color, ls) in edges:
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=2,
                linestyle=ls, shrinkA=25, shrinkB=25,
            ),
        )
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            # Offset labels slightly to avoid overlap
            if "direct" in label:
                mx -= 0.8
            ax.text(mx, my, label, ha="center", va="center",
                    fontsize=8, color=color, fontstyle="italic",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor="none", alpha=0.8))

    # Feedback loop: curved arrow from Engagement back to Creator History
    x1, y1 = nodes["Engagement"]
    x2, y2 = nodes["Creator History"]
    ax.annotate(
        "", xy=(x2 + 0.6, y2), xytext=(x1, y1 + 0.5),
        arrowprops=dict(
            arrowstyle="-|>", color="#d62728", lw=2.5,
            connectionstyle="arc3,rad=-0.3",
            shrinkA=20, shrinkB=25,
        ),
    )
    ax.text(7.8, 5.0, "FEEDBACK\nLOOP", ha="center", va="center",
            fontsize=9, color="#d62728", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#fff0f0",
                      edgecolor="#d62728", alpha=0.9))

    # Time annotation
    ax.annotate(
        "t+1", xy=(5.0, 7.5), fontsize=10, ha="center",
        color="#d62728", fontweight="bold",
    )
    ax.annotate(
        "t", xy=(5.0, 1.5), fontsize=10, ha="center",
        color="#333", fontweight="bold",
    )
    ax.annotate(
        "", xy=(5.0, 7.3), xytext=(5.0, 1.7),
        arrowprops=dict(arrowstyle="<-", color="#999", lw=1, linestyle=":"),
    )

    ax.set_title(
        "Causal Structure of the Recommendation Feedback Loop",
        fontsize=TITLE_SIZE + 1, fontweight="bold", pad=10,
    )

    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure 5: Variance decomposition over time (stacked area)
# ---------------------------------------------------------------

def plot_variance_decomposition(
    decomposition_df: pd.DataFrame,
    config_name: str = "default",
    save_path: Optional[str] = None,
) -> None:
    """Fig 5: Variance decomposition showing how quality, visibility,
    and history contributions shift over time.

    Uses a stacked area chart: the key visual is watching the "quality"
    band shrink while "visibility" and "history" grow.

    Args:
        decomposition_df: Output of compute_variance_decomposition_over_time().
            Columns: timestep, quality, visibility, history, shared,
            r_squared_full, unexplained.
        config_name: Config name for the title.
        save_path: If provided, saves figure.
    """
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    t = decomposition_df["timestep"].values

    # --- Left panel: Stacked area chart ---
    ax = axes[0]
    quality = decomposition_df["quality"].values
    visibility = decomposition_df["visibility"].values
    history = decomposition_df["history"].values
    shared = decomposition_df["shared"].values
    unexplained = decomposition_df["unexplained"].values

    ax.stackplot(
        t,
        quality, visibility, history, shared, unexplained,
        labels=["Quality (unique)", "Visibility (unique)",
                "History (unique)", "Shared variance", "Unexplained"],
        colors=["#2ca02c", "#1f77b4", "#d62728", "#ff7f0e", "#cccccc"],
        alpha=0.8,
    )
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Fraction of Variance")
    ax.set_title("Engagement Variance Decomposition Over Time")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right", fontsize=FONT_SIZE - 2)

    # --- Right panel: Quality share as percentage ---
    ax2 = axes[1]
    total_explained = quality + visibility + history + shared
    # Avoid division by zero
    safe_total = np.where(total_explained > 0, total_explained, 1.0)
    quality_pct = quality / safe_total * 100
    visibility_pct = visibility / safe_total * 100
    history_pct = history / safe_total * 100

    ax2.plot(t, quality_pct, color="#2ca02c", linewidth=2, label="Quality", marker="o", markersize=3)
    ax2.plot(t, visibility_pct, color="#1f77b4", linewidth=2, label="Visibility", marker="s", markersize=3)
    ax2.plot(t, history_pct, color="#d62728", linewidth=2, label="History", marker="^", markersize=3)

    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("% of Explained Variance")
    ax2.set_title("Relative Predictor Importance Over Time")
    ax2.legend(loc="best")
    ax2.set_ylim(0, 100)
    ax2.axhline(y=50, color="gray", linestyle="--", alpha=0.3)

    fig.suptitle(
        f"Causal Decomposition: {CONFIG_LABELS.get(config_name, config_name)}",
        fontsize=TITLE_SIZE + 1, y=1.02,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure 5b: Multi-config variance decomposition comparison
# ---------------------------------------------------------------

def plot_variance_decomposition_comparison(
    decomposition_by_config: Dict[str, pd.DataFrame],
    save_path: Optional[str] = None,
) -> None:
    """Compare variance decomposition across algorithm configurations.

    3-panel plot: one per config. Shows how the balance shifts differently
    depending on the algorithm weights.

    Args:
        decomposition_by_config: Dict mapping config name -> decomposition DataFrame.
        save_path: If provided, saves figure.
    """
    _setup_style()
    n_configs = len(decomposition_by_config)
    fig, axes = plt.subplots(1, n_configs, figsize=(5 * n_configs, 5))
    if n_configs == 1:
        axes = [axes]

    for idx, (name, dec_df) in enumerate(decomposition_by_config.items()):
        ax = axes[idx]
        t = dec_df["timestep"].values
        ax.stackplot(
            t,
            dec_df["quality"].values,
            dec_df["visibility"].values,
            dec_df["history"].values,
            dec_df["shared"].values,
            dec_df["unexplained"].values,
            labels=["Quality", "Visibility", "History", "Shared", "Unexplained"],
            colors=["#2ca02c", "#1f77b4", "#d62728", "#ff7f0e", "#cccccc"],
            alpha=0.8,
        )
        ax.set_xlabel("Timestep")
        if idx == 0:
            ax.set_ylabel("Fraction of Variance")
        ax.set_title(CONFIG_LABELS.get(name, name), fontsize=FONT_SIZE)
        ax.set_ylim(0, 1.05)

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.05), fontsize=FONT_SIZE - 1)

    fig.suptitle(
        "Variance Decomposition Across Algorithm Configurations",
        fontsize=TITLE_SIZE + 1, y=1.02,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure: ATE over time
# ---------------------------------------------------------------

def plot_ate_over_time(
    ate_df: pd.DataFrame,
    config_name: str = "default",
    save_path: Optional[str] = None,
) -> None:
    """Plot IPW-estimated Average Treatment Effect over time.

    Shows how the causal effect of visibility on engagement changes
    as the feedback loop compounds.

    Args:
        ate_df: Output of compute_ate_over_time().
        config_name: Config name for the title.
        save_path: If provided, saves figure.
    """
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    t = ate_df["timestep"].values

    # --- Left: ATE (IPW vs Naive) ---
    ax = axes[0]
    ax.plot(t, ate_df["ate_ipw"], color="#1f77b4", linewidth=2,
            label="IPW-adjusted ATE", marker="o", markersize=4)
    ax.plot(t, ate_df["ate_naive"], color="#d62728", linewidth=2,
            label="Naive (unadjusted) ATE", marker="s", markersize=4, linestyle="--")
    ax.fill_between(
        t,
        ate_df["ate_ipw"] - 1.96 * ate_df["se"],
        ate_df["ate_ipw"] + 1.96 * ate_df["se"],
        alpha=0.2, color="#1f77b4", label="95% CI",
    )
    ax.set_xlabel("Timestep")
    ax.set_ylabel("ATE of Visibility on Engagement")
    ax.set_title("Average Treatment Effect Over Time")
    ax.legend(loc="best")
    ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5)

    # --- Right: Adjustment factor ---
    ax2 = axes[1]
    ax2.bar(t, ate_df["adjustment_factor"], color="#ff7f0e", alpha=0.7, width=3)
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("IPW Adjustment (IPW - Naive)")
    ax2.set_title("Confounding Bias Correction")
    ax2.axhline(y=0, color="gray", linestyle=":", alpha=0.5)

    fig.suptitle(
        f"IPW Causal Analysis: {CONFIG_LABELS.get(config_name, config_name)}",
        fontsize=TITLE_SIZE + 1, y=1.02,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure: Coefficient trajectories
# ---------------------------------------------------------------

def plot_coefficient_trajectories(
    coef_df: pd.DataFrame,
    config_name: str = "default",
    save_path: Optional[str] = None,
) -> None:
    """Plot standardised regression coefficients over time.

    Shows the relative importance of quality, visibility, and history
    in predicting engagement, measured in standard deviation units.

    Args:
        coef_df: Output of compute_coefficient_trajectories().
        config_name: Config name for the title.
        save_path: If provided, saves figure.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    t = coef_df["timestep"].values
    ax.plot(t, coef_df["quality_coef"], color="#2ca02c", linewidth=2,
            label="Quality", marker="o", markersize=4)
    ax.plot(t, coef_df["visibility_coef"], color="#1f77b4", linewidth=2,
            label="Visibility", marker="s", markersize=4)
    ax.plot(t, coef_df["history_coef"], color="#d62728", linewidth=2,
            label="History", marker="^", markersize=4)

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Standardised Coefficient")
    ax.set_title(
        f"Standardised Regression Coefficients\n({CONFIG_LABELS.get(config_name, config_name)})"
    )
    ax.legend(loc="best")
    ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5)

    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure: IPW ranking divergence
# ---------------------------------------------------------------

def plot_ranking_comparison(
    rankings_df: pd.DataFrame,
    config_name: str = "default",
    save_path: Optional[str] = None,
) -> None:
    """Plot actual vs IPW-adjusted rankings.

    Shows how the algorithm distorts the "natural" ranking order.
    Creators above the diagonal benefited from algorithmic boost;
    those below were suppressed.

    Args:
        rankings_df: Output of compute_ipw_adjusted_rankings().
        config_name: Config name for the title.
        save_path: If provided, saves figure.
    """
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- Left: Actual vs Adjusted rank scatter ---
    ax = axes[0]
    colors = rankings_df["creator_true_quality"].values
    sc = ax.scatter(
        rankings_df["actual_rank"],
        rankings_df["adjusted_rank"],
        c=colors, cmap="RdYlGn", s=20, alpha=0.6,
        edgecolors="none",
    )
    plt.colorbar(sc, ax=ax, label="True Quality")

    # Diagonal line (no change)
    max_rank = rankings_df[["actual_rank", "adjusted_rank"]].max().max()
    ax.plot([1, max_rank], [1, max_rank], "k--", alpha=0.4, linewidth=1)
    ax.set_xlabel("Actual Rank (algorithm-driven)")
    ax.set_ylabel("IPW-Adjusted Rank (counterfactual)")
    ax.set_title("Actual vs Counterfactual Rankings")

    # --- Right: Rank change distribution ---
    ax2 = axes[1]
    rank_changes = rankings_df["rank_change"].values
    ax2.hist(rank_changes, bins=30, color="#1f77b4", alpha=0.7, edgecolor="white")
    ax2.axvline(x=0, color="red", linestyle="--", linewidth=1.5)
    ax2.set_xlabel("Rank Change (actual - adjusted)")
    ax2.set_ylabel("Count")
    ax2.set_title("Distribution of Rank Changes After IPW Adjustment")

    mean_change = np.mean(np.abs(rank_changes))
    ax2.text(
        0.95, 0.95,
        f"Mean |change| = {mean_change:.1f}",
        transform=ax2.transAxes, ha="right", va="top",
        fontsize=FONT_SIZE - 1,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    fig.suptitle(
        f"IPW Ranking Analysis: {CONFIG_LABELS.get(config_name, config_name)}",
        fontsize=TITLE_SIZE + 1, y=1.02,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure: Causal analysis dashboard (4-panel summary)
# ---------------------------------------------------------------

def plot_causal_dashboard(
    decomposition_by_config: Dict[str, pd.DataFrame],
    coef_by_config: Dict[str, pd.DataFrame],
    save_path: Optional[str] = None,
) -> None:
    """4-panel causal analysis dashboard.

    Top-left: Variance decomposition (quality share over time per config)
    Top-right: Standardised coefficients over time (history-dominated)
    Bottom-left: Quality's share of explained variance per config
    Bottom-right: R-squared trajectory per config

    Args:
        decomposition_by_config: Dict config -> decomposition DataFrame.
        coef_by_config: Dict config -> coefficient trajectory DataFrame.
        save_path: If provided, saves figure.
    """
    _setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # --- Top-left: Quality unique variance over time (all configs) ---
    ax = axes[0, 0]
    for name, dec_df in decomposition_by_config.items():
        color = CONFIG_COLORS.get(name, "#333")
        label = CONFIG_LABELS.get(name, name)
        ax.plot(dec_df["timestep"], dec_df["quality"],
                color=color, linewidth=2, label=label)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Partial R-squared (Quality)")
    ax.set_title("Quality's Unique Variance Contribution")
    ax.legend(fontsize=FONT_SIZE - 2)

    # --- Top-right: Coefficients for history-dominated ---
    ax = axes[0, 1]
    ref_config = "history_dominated"
    if ref_config in coef_by_config:
        cdf = coef_by_config[ref_config]
        ax.plot(cdf["timestep"], cdf["quality_coef"], color="#2ca02c",
                linewidth=2, label="Quality")
        ax.plot(cdf["timestep"], cdf["visibility_coef"], color="#1f77b4",
                linewidth=2, label="Visibility")
        ax.plot(cdf["timestep"], cdf["history_coef"], color="#d62728",
                linewidth=2, label="History")
        ax.legend(fontsize=FONT_SIZE - 2)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Standardised Coefficient")
    ax.set_title(f"Coefficients ({CONFIG_LABELS.get(ref_config, ref_config)})")
    ax.axhline(y=0, color="gray", linestyle=":", alpha=0.3)

    # --- Bottom-left: Quality % of explained variance ---
    ax = axes[1, 0]
    for name, dec_df in decomposition_by_config.items():
        color = CONFIG_COLORS.get(name, "#333")
        label = CONFIG_LABELS.get(name, name)
        total_exp = (dec_df["quality"] + dec_df["visibility"]
                     + dec_df["history"] + dec_df["shared"])
        safe = total_exp.where(total_exp > 0, 1.0)
        quality_pct = dec_df["quality"] / safe * 100
        ax.plot(dec_df["timestep"], quality_pct,
                color=color, linewidth=2, label=label)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Quality Share (%)")
    ax.set_title("Quality as % of Explained Variance")
    ax.set_ylim(0, 100)
    ax.axhline(y=50, color="gray", linestyle="--", alpha=0.3)

    # --- Bottom-right: R-squared over time ---
    ax = axes[1, 1]
    for name, dec_df in decomposition_by_config.items():
        color = CONFIG_COLORS.get(name, "#333")
        label = CONFIG_LABELS.get(name, name)
        ax.plot(dec_df["timestep"], dec_df["r_squared_full"],
                color=color, linewidth=2, label=label)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("R-squared")
    ax.set_title("Model Explanatory Power Over Time")
    ax.set_ylim(0, 1)

    # Shared legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), fontsize=FONT_SIZE)

    fig.suptitle(
        "Causal Decomposition Dashboard",
        fontsize=TITLE_SIZE + 2, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure 6: Intervention comparison (Phase 5)
# ---------------------------------------------------------------

def plot_intervention_comparison(
    comparison_df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> None:
    """Fig 6: Intervention comparison bar chart.

    Shows how each intervention changes the meritocracy ratio vs baseline,
    and the engagement cost of each intervention.

    Two panels:
    - Left: Meritocracy ratio for each intervention (higher = better)
    - Right: Engagement cost (% change from baseline)

    Args:
        comparison_df: Output of compute_intervention_comparison().
        save_path: If provided, saves figure.
    """
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Intervention display names and colours
    INTERVENTION_LABELS = {
        "baseline": "Baseline\n(no intervention)",
        "exploration_bonus": "Exploration\nBonus",
        "visibility_floor": "Visibility\nFloor",
        "history_dampening": "History\nDampening",
        "gini_constraint": "Gini\nConstraint",
    }
    INTERVENTION_COLORS = {
        "baseline": "#7f7f7f",
        "exploration_bonus": "#1f77b4",
        "visibility_floor": "#2ca02c",
        "history_dampening": "#d62728",
        "gini_constraint": "#ff7f0e",
    }

    names = comparison_df["intervention"].values
    labels = [INTERVENTION_LABELS.get(n, n) for n in names]
    colors = [INTERVENTION_COLORS.get(n, "#333") for n in names]

    # --- Left: Meritocracy ratio ---
    ax = axes[0]
    mr_values = comparison_df["meritocracy_ratio"].values
    bars = ax.bar(labels, mr_values, color=colors, alpha=0.8, edgecolor="white")
    ax.set_ylabel("Meritocracy Ratio")
    ax.set_title("Meritocracy Ratio by Intervention")
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3)

    # Add value labels on bars
    for bar, val in zip(bars, mr_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=FONT_SIZE - 2)

    # --- Right: Engagement vs Gini trade-off ---
    ax2 = axes[1]
    gini_values = comparison_df["gini_engagement"].values
    eng_values = comparison_df["total_engagement"].values

    # Normalise engagement to % of baseline
    baseline_eng = eng_values[0] if names[0] == "baseline" else eng_values.max()
    eng_pct = eng_values / baseline_eng * 100

    x = np.arange(len(names))
    width = 0.35
    bars1 = ax2.bar(x - width / 2, eng_pct, width, color=colors,
                     alpha=0.6, label="Engagement (% of baseline)")
    bars2 = ax2.bar(x + width / 2, gini_values * 100, width, color=colors,
                     alpha=0.9, label="Gini Coefficient (x100)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=FONT_SIZE - 2)
    ax2.set_ylabel("Value")
    ax2.set_title("Engagement vs Inequality Trade-off")
    ax2.legend(loc="upper right", fontsize=FONT_SIZE - 2)

    fig.suptitle(
        "Platform Design Interventions: Meritocracy vs Engagement",
        fontsize=TITLE_SIZE + 1, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure: Alpha sweep curve
# ---------------------------------------------------------------

def plot_alpha_sweep(
    sweep_df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> None:
    """Plot meritocracy ratio and other metrics vs alpha weight.

    Shows the continuous trade-off: as alpha increases (more history
    weight), meritocracy declines but total engagement may change.

    Args:
        sweep_df: Output of compute_sweep_summary(). Must have
            config_name (like "alpha_0.3"), meritocracy_ratio, etc.
        save_path: If provided, saves figure.
    """
    _setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Extract alpha value from config names
    alphas = []
    for name in sweep_df["config_name"]:
        try:
            alpha = float(name.replace("alpha_", ""))
        except ValueError:
            alpha = 0.0
        alphas.append(alpha)
    sweep_df = sweep_df.copy()
    sweep_df["alpha"] = alphas
    sweep_df = sweep_df.sort_values("alpha")

    x = sweep_df["alpha"].values

    # --- Panel 1: Meritocracy ratio vs alpha ---
    ax = axes[0]
    ax.plot(x, sweep_df["meritocracy_ratio"], "o-", color="#2ca02c",
            linewidth=2, markersize=8)
    ax.set_xlabel(r"$\alpha$ (History Weight)")
    ax.set_ylabel("Meritocracy Ratio")
    ax.set_title("Meritocracy vs Algorithm Weight")
    ax.set_xlim(-0.05, 0.85)
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3)
    ax.invert_xaxis()  # Higher alpha = less meritocratic (left to right)

    # --- Panel 2: Gini vs alpha ---
    ax = axes[1]
    ax.plot(x, sweep_df["gini_engagement"], "s-", color="#d62728",
            linewidth=2, markersize=8)
    ax.set_xlabel(r"$\alpha$ (History Weight)")
    ax.set_ylabel("Gini Coefficient")
    ax.set_title("Inequality vs Algorithm Weight")
    ax.set_xlim(-0.05, 0.85)
    ax.invert_xaxis()

    # --- Panel 3: Quality partial R-sq vs alpha ---
    ax = axes[2]
    ax.plot(x, sweep_df["quality_partial_r2"], "o-", color="#2ca02c",
            linewidth=2, markersize=6, label="Quality")
    ax.plot(x, sweep_df["visibility_partial_r2"], "s-", color="#1f77b4",
            linewidth=2, markersize=6, label="Visibility")
    ax.plot(x, sweep_df["history_partial_r2"], "^-", color="#d62728",
            linewidth=2, markersize=6, label="History")
    ax.set_xlabel(r"$\alpha$ (History Weight)")
    ax.set_ylabel("Partial R-squared")
    ax.set_title("Variance Decomposition vs Alpha")
    ax.set_xlim(-0.05, 0.85)
    ax.legend()
    ax.invert_xaxis()

    fig.suptitle(
        r"Algorithm Configuration Sweep: Varying $\alpha$ (History Weight)",
        fontsize=TITLE_SIZE + 1, y=1.02,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


# ---------------------------------------------------------------
# Figure: Quality definition comparison
# ---------------------------------------------------------------

def plot_quality_definition_comparison(
    quality_results: Dict[str, dict],
    save_path: Optional[str] = None,
) -> None:
    """Compare meritocracy ratios under different quality definitions.

    Shows that "meritocracy" depends on how you define quality --
    the central philosophical argument of the paper.

    Args:
        quality_results: Dict mapping config_name -> dict from
            compute_meritocracy_by_quality_definition().
        save_path: If provided, saves figure.
    """
    _setup_style()

    # Build data for grouped bar chart
    config_names = list(quality_results.keys())
    quality_names = list(quality_results[config_names[0]].keys())
    n_configs = len(config_names)
    n_qualities = len(quality_names)

    QUALITY_LABELS = {
        "user_satisfaction": "User\nSatisfaction",
        "diverse_appeal": "Diverse\nAppeal",
        "novelty": "Novelty",
    }
    QUALITY_COLORS = {
        "user_satisfaction": "#1f77b4",
        "diverse_appeal": "#2ca02c",
        "novelty": "#ff7f0e",
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(n_configs)
    width = 0.8 / n_qualities

    for i, qname in enumerate(quality_names):
        values = [
            quality_results[cname][qname]["meritocracy_ratio"]
            for cname in config_names
        ]
        offset = (i - n_qualities / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, values, width,
            color=QUALITY_COLORS.get(qname, "#333"),
            label=QUALITY_LABELS.get(qname, qname),
            alpha=0.8, edgecolor="white",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS.get(n, n) for n in config_names],
                        fontsize=FONT_SIZE - 1)
    ax.set_ylabel("Meritocracy Ratio")
    ax.set_title(
        "Meritocracy Depends on How You Define Quality",
        fontsize=TITLE_SIZE, fontweight="bold",
    )
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3)

    fig.tight_layout()
    _save_or_show(fig, save_path)
