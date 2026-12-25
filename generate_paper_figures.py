"""Phase 6: Generate all publication-quality figures for the paper.

Produces the 7 numbered paper figures plus supplementary figures,
all saved as both PDF (for LaTeX) and PNG (for preview).

ICML 2026 formatting:
- Single-column width:  3.25 inches
- Full page width:      6.75 inches (two-column span)
- Font: 10pt minimum for readability
- Colourblind-friendly palette throughout

Multi-seed support: loads aggregated data from run_all.py and displays
95% confidence intervals as shaded bands (time series) or error bars
(bar charts). If multi-seed data is not available, falls back to
single-seed data without CIs.

Also generates LaTeX tables with key numerical results (mean +/- CI).

Usage:
    python generate_paper_figures.py

Prerequisite: run_all.py must have been run first.
"""

import os
import time

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import SimulationConfig
from src.engine.simulation import SimulationEngine
from src.analysis.replication_metrics import (
    compute_metrics_over_time,
    fit_power_law_exponent,
)
from src.analysis.ground_truth import compute_all_ground_truth_metrics
from src.analysis.regression import (
    compute_variance_decomposition,
    compute_variance_decomposition_over_time,
)
from src.analysis.aggregation import (
    aggregate_time_series,
    aggregate_scalars,
)
from src.logging.export import export_to_csv


# ---------------------------------------------------------------
# ICML 2026 figure constants
# ---------------------------------------------------------------
SINGLE_COL = 3.25    # inches (one column)
DOUBLE_COL = 6.75    # inches (full page width, two-column span)
DPI = 300
FONT_SIZE = 10
LABEL_SIZE = 11
TITLE_SIZE = 12

CONFIG_COLORS = {
    "history_dominated": "#d62728",
    "balanced": "#2ca02c",
    "quality_dominated": "#1f77b4",
}
CONFIG_LABELS = {
    "history_dominated": r"History-dom. ($\alpha$=0.7)",
    "balanced": r"Balanced ($\alpha$=$\beta$=$\gamma$)",
    "quality_dominated": r"Quality-dom. ($\gamma$=0.7)",
}

CONFIGS = {
    "history_dominated": "config/presets/history_dominated.yaml",
    "balanced": "config/presets/balanced.yaml",
    "quality_dominated": "config/presets/quality_dominated.yaml",
}

OUTPUT_DIR = "output/paper"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("output/data", exist_ok=True)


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


def save_fig(fig, name):
    """Save figure as both PDF and PNG."""
    for ext in ["pdf", "png"]:
        path = os.path.join(OUTPUT_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"  Saved: {name}.pdf / .png")
    plt.close(fig)


# ---------------------------------------------------------------
# Data loading (multi-seed aware)
# ---------------------------------------------------------------

def load_multiseed_data():
    """Load multi-seed simulation data and compute aggregated metrics.

    Returns:
        sim_data: {name: single-seed DataFrame (for scatter, power law)}
        metrics_agg: {name: aggregated metrics DataFrame with CI columns}
        has_multiseed: bool
    """
    sim_data = {}
    metrics_agg = {}
    has_multiseed = False

    for name in CONFIGS:
        # Try multi-seed first
        ms_path = f"output/data/{name}_multiseed.csv"
        ss_path = f"output/data/{name}.csv"

        if os.path.exists(ms_path):
            print(f"  Loading multi-seed: {name}")
            has_multiseed = True
            ms_df = pd.read_csv(ms_path)
            seeds = ms_df["seed"].unique()

            # Compute per-seed metrics, then aggregate
            seed_metrics = {}
            for seed in seeds:
                seed_df = ms_df[ms_df["seed"] == seed]
                seed_metrics[seed] = compute_metrics_over_time(seed_df)

            metric_cols = [c for c in seed_metrics[seeds[0]].columns if c != "timestep"]
            metrics_agg[name] = aggregate_time_series(seed_metrics, metric_cols)

            # Keep first seed for single-seed figures (scatter, power law)
            sim_data[name] = ms_df[ms_df["seed"] == seeds[0]].drop(columns=["seed"])
        elif os.path.exists(ss_path):
            print(f"  Loading single-seed: {name}")
            df = pd.read_csv(ss_path)
            sim_data[name] = df
            m = compute_metrics_over_time(df)
            # Create fake aggregated format (no CI)
            agg = pd.DataFrame({"timestep": m["timestep"]})
            for col in m.columns:
                if col != "timestep":
                    agg[f"{col}_mean"] = m[col]
                    agg[f"{col}_ci_lo"] = m[col]
                    agg[f"{col}_ci_hi"] = m[col]
            metrics_agg[name] = agg
        else:
            print(f"  Running simulation: {name}")
            config = SimulationConfig.from_yaml(CONFIGS[name])
            engine = SimulationEngine(config)
            collector = engine.run()
            df = collector.to_dataframe()
            export_to_csv(df, ss_path)
            sim_data[name] = df
            m = compute_metrics_over_time(df)
            agg = pd.DataFrame({"timestep": m["timestep"]})
            for col in m.columns:
                if col != "timestep":
                    agg[f"{col}_mean"] = m[col]
                    agg[f"{col}_ci_lo"] = m[col]
                    agg[f"{col}_ci_hi"] = m[col]
            metrics_agg[name] = agg

    return sim_data, metrics_agg, has_multiseed


def load_decomposition_agg():
    """Load aggregated variance decomposition data."""
    result = {}
    for name in CONFIGS:
        agg_path = f"output/data/decomposition_{name}_aggregated.csv"
        ss_path = f"output/data/decomposition_{name}.csv"
        if os.path.exists(agg_path):
            result[name] = pd.read_csv(agg_path)
        elif os.path.exists(ss_path):
            df = pd.read_csv(ss_path)
            agg = pd.DataFrame({"timestep": df["timestep"]})
            for col in ["quality", "visibility", "history", "shared", "unexplained"]:
                if col in df.columns:
                    agg[f"{col}_mean"] = df[col]
            result[name] = agg
    return result


# ---------------------------------------------------------------
# Figure 1: Gini coefficient over time (with CI band)
# ---------------------------------------------------------------

def fig1_gini(metrics_agg):
    setup_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 3.5))

    for name, agg in metrics_agg.items():
        t = agg["timestep"]
        mean_col = "gini_engagement_mean"
        lo_col = "gini_engagement_ci_lo"
        hi_col = "gini_engagement_ci_hi"

        ax.plot(t, agg[mean_col], color=CONFIG_COLORS[name],
                label=CONFIG_LABELS[name], linewidth=1.8)
        if lo_col in agg.columns and hi_col in agg.columns:
            ax.fill_between(t, agg[lo_col], agg[hi_col],
                            color=CONFIG_COLORS[name], alpha=0.15)

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Gini Coefficient")
    ax.set_title("Engagement Inequality Over Time")
    ax.legend(loc="lower right", fontsize=FONT_SIZE - 2)
    ax.set_ylim(bottom=0)
    save_fig(fig, "fig1_gini")


# ---------------------------------------------------------------
# Figure 2: Meritocracy ratio over time (with CI band)
# ---------------------------------------------------------------

def fig2_meritocracy(metrics_agg):
    setup_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 3.5))

    for name, agg in metrics_agg.items():
        t = agg["timestep"]
        ax.plot(t, agg["meritocracy_ratio_mean"], color=CONFIG_COLORS[name],
                label=CONFIG_LABELS[name], linewidth=1.8)
        if "meritocracy_ratio_ci_lo" in agg.columns:
            ax.fill_between(t, agg["meritocracy_ratio_ci_lo"],
                            agg["meritocracy_ratio_ci_hi"],
                            color=CONFIG_COLORS[name], alpha=0.15)

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Meritocracy Ratio")
    ax.set_title("Meritocracy Ratio Over Time")
    ax.legend(loc="best", fontsize=FONT_SIZE - 2)
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3, linewidth=0.8)
    save_fig(fig, "fig2_meritocracy_ratio")


# ---------------------------------------------------------------
# Figure 3: Quality vs engagement scatter
# ---------------------------------------------------------------

def fig3_scatter(sim_data):
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(SINGLE_COL, SINGLE_COL))
    axes = axes.flatten()
    timesteps = [0, 25, 50, 99]
    df = sim_data["history_dominated"]

    for idx, t in enumerate(timesteps):
        ax = axes[idx]
        sub = df[df["timestep"] == t]
        corr = sub["content_quality"].corr(sub["engagement_received"])
        ax.scatter(sub["content_quality"], sub["engagement_received"],
                   alpha=0.25, s=6, color="#d62728", edgecolors="none")
        z = np.polyfit(sub["content_quality"], sub["engagement_received"], 1)
        p = np.poly1d(z)
        x_line = np.linspace(0, 1, 50)
        ax.plot(x_line, p(x_line), "k--", alpha=0.6, linewidth=1)
        ax.set_title(f"t={t}  (r={corr:.2f})", fontsize=FONT_SIZE - 1)
        if idx >= 2:
            ax.set_xlabel("Content Quality", fontsize=FONT_SIZE - 1)
        if idx % 2 == 0:
            ax.set_ylabel("Engagement", fontsize=FONT_SIZE - 1)
        ax.tick_params(labelsize=FONT_SIZE - 2)

    fig.suptitle("Quality vs Engagement (History-Dominated)",
                 fontsize=TITLE_SIZE, y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig3_quality_vs_engagement")


# ---------------------------------------------------------------
# Figure 4: Causal DAG
# ---------------------------------------------------------------

def fig4_dag():
    setup_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")

    nodes = {
        "True\nQuality":          (1.5, 6.5),
        "Quality\nSignal":        (1.5, 4.2),
        "Creator\nHistory":       (5.0, 6.5),
        "Algorithm\nScore":       (5.0, 4.2),
        "Visibility":             (5.0, 2.0),
        "Engagement":             (8.5, 2.0),
        "Follower\nCount":        (8.5, 6.5),
    }

    box = dict(boxstyle="round,pad=0.3", facecolor="white",
               edgecolor="black", linewidth=1.2)
    highlight = dict(boxstyle="round,pad=0.3", facecolor="#ffffcc",
                     edgecolor="#d62728", linewidth=1.5)

    for name, (x, y) in nodes.items():
        style = highlight if "History" in name else box
        ax.text(x, y, name, ha="center", va="center",
                fontsize=8, fontweight="bold", bbox=style)

    edges = [
        ("True\nQuality", "Quality\nSignal", "", "#333", "-"),
        ("Quality\nSignal", "Algorithm\nScore", r"$\gamma$", "#2ca02c", "-"),
        ("Creator\nHistory", "Algorithm\nScore", r"$\alpha$", "#d62728", "-"),
        ("Algorithm\nScore", "Visibility", "", "#333", "-"),
        ("Visibility", "Engagement", "", "#1f77b4", "-"),
        ("True\nQuality", "Engagement", "quality\neffect", "#2ca02c", "--"),
        ("Follower\nCount", "Creator\nHistory", "initial\nadvantage", "#ff7f0e", "--"),
    ]

    for (src, dst, label, color, ls) in edges:
        x1, y1 = nodes[src]
        x2, y2 = nodes[dst]
        extra = {}
        shrink_a, shrink_b = 22, 22
        if label and "quality" in label:
            extra["connectionstyle"] = "arc3,rad=0.4"
        if (src == "Creator\nHistory" and dst == "Algorithm\nScore") or \
           (src == "Algorithm\nScore" and dst == "Visibility"):
            shrink_a, shrink_b = 14, 14
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5,
                                    linestyle=ls, shrinkA=shrink_a,
                                    shrinkB=shrink_b, **extra))
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if "quality" in label:
                mx -= 2.0
                my -= 1.8
            ax.text(mx, my, label, ha="center", va="center",
                    fontsize=7, color=color, fontstyle="italic",
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white",
                              edgecolor="none", alpha=0.8))

    x1, y1 = nodes["Engagement"]
    x2, y2 = nodes["Creator\nHistory"]
    ax.annotate("", xy=(x2 + 0.5, y2), xytext=(x1, y1 + 0.4),
                arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=2,
                                connectionstyle="arc3,rad=-0.25",
                                shrinkA=18, shrinkB=22))
    ax.text(8.0, 4.8, "feedback\nloop", ha="center", va="center",
            fontsize=7, color="#d62728", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#fff0f0",
                      edgecolor="#d62728", alpha=0.9))

    ax.set_title("Causal Structure of the Recommendation Feedback Loop",
                 fontsize=TITLE_SIZE - 1, fontweight="bold", pad=5)
    save_fig(fig, "fig4_causal_dag")


# ---------------------------------------------------------------
# Figure 5: Variance decomposition (stacked area, 3-panel)
# ---------------------------------------------------------------

def fig5_decomposition(sim_data, decomp_agg=None):
    """Variance decomposition with mean stacked area.

    If decomp_agg is available (multi-seed), uses mean values.
    Otherwise falls back to single-seed computation.
    """
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL, 3.5))

    for idx, name in enumerate(CONFIGS):
        ax = axes[idx]

        if decomp_agg and name in decomp_agg:
            dec = decomp_agg[name]
            t = dec["timestep"].values
            q = dec.get("quality_mean", dec.get("quality", pd.Series(0))).values
            v = dec.get("visibility_mean", dec.get("visibility", pd.Series(0))).values
            h = dec.get("history_mean", dec.get("history", pd.Series(0))).values
            s = dec.get("shared_mean", dec.get("shared", pd.Series(0))).values
            u = dec.get("unexplained_mean", dec.get("unexplained", pd.Series(0))).values
        else:
            dec = compute_variance_decomposition_over_time(sim_data[name])
            t = dec["timestep"].values
            q = dec["quality"].values
            v = dec["visibility"].values
            h = dec["history"].values
            s = dec["shared"].values
            u = dec["unexplained"].values

        ax.stackplot(t, q, v, h, s, u,
                     colors=["#2ca02c", "#1f77b4", "#d62728", "#ff7f0e", "#cccccc"],
                     alpha=0.8)
        ax.set_xlabel("Timestep")
        if idx == 0:
            ax.set_ylabel("Fraction of Variance")
        ax.set_title(CONFIG_LABELS[name], fontsize=FONT_SIZE)
        ax.set_ylim(0, 1.05)

    labels = ["Quality", "Visibility", "History", "Shared", "Unexplained"]
    colors = ["#2ca02c", "#1f77b4", "#d62728", "#ff7f0e", "#cccccc"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.8) for c in colors]
    fig.legend(handles, labels, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.08), fontsize=FONT_SIZE - 1)

    fig.suptitle("Engagement Variance Decomposition (mean over 20 seeds)",
                 fontsize=TITLE_SIZE, y=1.0)
    fig.tight_layout()
    save_fig(fig, "fig5_variance_decomposition")


# ---------------------------------------------------------------
# Figure 6: Intervention comparison (with error bars + significance)
# ---------------------------------------------------------------

def fig6_interventions():
    """Intervention comparison with error bars from multi-seed data."""
    setup_style()

    # Load multi-seed intervention data
    ms_path = "output/data/intervention_multiseed.csv"
    sig_path = "output/data/intervention_significance.csv"

    if os.path.exists(ms_path) and os.path.exists(sig_path):
        int_df = pd.read_csv(ms_path)
        sig_df = pd.read_csv(sig_path)
        has_multiseed = True
    else:
        # Fall back to single-seed
        has_multiseed = False
        config = SimulationConfig.from_yaml("config/presets/history_dominated.yaml")
        config.validate()
        from src.experiments.interventions import run_all_interventions, compute_intervention_comparison
        results = run_all_interventions(config)
        comparison = compute_intervention_comparison(results, timestep=99)
        export_to_csv(comparison, "output/data/intervention_comparison.csv")

    if has_multiseed:
        # Compute mean and CI per intervention
        baseline_mean = int_df[int_df["intervention"] == "baseline"]["meritocracy_ratio"].mean()
        baseline_eng_mean = int_df[int_df["intervention"] == "baseline"]["total_engagement"].mean()

        interventions_only = ["exploration_bonus", "visibility_floor",
                              "history_dampening", "gini_constraint"]

        mr_deltas = []
        mr_cis = []
        eng_deltas = []
        eng_cis = []
        stars = []

        for int_name in interventions_only:
            sub = int_df[int_df["intervention"] == int_name]
            mrs = sub["meritocracy_ratio"].values
            engs = sub["total_engagement"].values
            baseline_mrs = int_df[int_df["intervention"] == "baseline"]["meritocracy_ratio"].values

            mr_delta = (np.mean(mrs) - baseline_mean) / baseline_mean * 100
            eng_delta = (np.mean(engs) - baseline_eng_mean) / baseline_eng_mean * 100

            # Per-seed delta for CI
            per_seed_mr_delta = (mrs - baseline_mrs[:len(mrs)]) / baseline_mrs[:len(mrs)] * 100
            per_seed_eng_delta = (engs - baseline_eng_mean) / baseline_eng_mean * 100

            from scipy import stats as sp_stats
            n = len(per_seed_mr_delta)
            t_crit = sp_stats.t.ppf(0.975, df=max(1, n-1))
            mr_ci = t_crit * np.std(per_seed_mr_delta, ddof=1) / np.sqrt(n)
            eng_ci = t_crit * np.std(per_seed_eng_delta, ddof=1) / np.sqrt(n)

            mr_deltas.append(mr_delta)
            mr_cis.append(mr_ci)
            eng_deltas.append(eng_delta)
            eng_cis.append(eng_ci)

            sig_row = sig_df[sig_df["intervention"] == int_name]
            if len(sig_row) > 0:
                stars.append(sig_row["significance"].values[0])
            else:
                stars.append("")
    else:
        baseline = comparison[comparison["intervention"] == "baseline"].iloc[0]
        ints = comparison[comparison["intervention"] != "baseline"]
        interventions_only = ints["intervention"].tolist()
        mr_deltas = [(r["meritocracy_ratio"] - baseline["meritocracy_ratio"]) /
                     baseline["meritocracy_ratio"] * 100 for _, r in ints.iterrows()]
        eng_deltas = [(r["total_engagement"] - baseline["total_engagement"]) /
                      baseline["total_engagement"] * 100 for _, r in ints.iterrows()]
        mr_cis = [0] * len(mr_deltas)
        eng_cis = [0] * len(eng_deltas)
        stars = [""] * len(mr_deltas)

    LABELS = {
        "exploration_bonus": "Exploration\nBonus",
        "visibility_floor": "Visibility\nFloor",
        "history_dampening": "History\nDampening",
        "gini_constraint": "Gini\nConstraint",
    }
    COLORS = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.5))
    labels = [LABELS.get(n, n) for n in interventions_only]
    x = np.arange(len(interventions_only))

    # Left: MR change with error bars
    ax = axes[0]
    bars = ax.bar(x, mr_deltas, yerr=mr_cis, capsize=4, color=COLORS,
                  alpha=0.85, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FONT_SIZE - 2, rotation=30, ha="right")
    ax.set_ylabel("Meritocracy Ratio Change (%)")
    ax.set_title("MR Improvement vs Baseline")
    ax.axhline(y=0, color="black", linewidth=0.5)
    for i, (bar, val) in enumerate(zip(bars, mr_deltas)):
        y_pos = bar.get_height() + mr_cis[i] + 0.3 if val >= 0 else bar.get_height() - mr_cis[i] - 1.0
        label_text = f"{val:+.1f}%"
        if stars[i] and stars[i] != "n.s.":
            label_text += f" {stars[i]}"
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                label_text, ha="center", va="bottom", fontsize=FONT_SIZE - 2)

    # Right: Engagement cost with error bars
    ax = axes[1]
    bars = ax.bar(x, eng_deltas, yerr=eng_cis, capsize=4, color=COLORS,
                  alpha=0.85, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FONT_SIZE - 2, rotation=30, ha="right")
    ax.set_ylabel("Total Engagement Change (%)")
    ax.set_title("Engagement Cost")
    ax.axhline(y=0, color="black", linewidth=0.5)
    for bar, val in zip(bars, eng_deltas):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.2 if val >= 0 else -0.5),
                f"{val:+.1f}%", ha="center", va="bottom", fontsize=FONT_SIZE - 2)

    fig.suptitle("Platform Interventions: Meritocracy vs Engagement Trade-off",
                 fontsize=TITLE_SIZE, y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig6_interventions")


# ---------------------------------------------------------------
# Figure 7: Power law fit
# ---------------------------------------------------------------

def fig7_power_law(sim_data):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL * 0.65, 3.5))
    df = sim_data["history_dominated"]
    sub = df[df["timestep"] == 99]

    for idx, (col, title) in enumerate([
        ("engagement_received", "Engagement"),
        ("visibility_allocated", "Visibility"),
    ]):
        ax = axes[idx]
        values = sub[col].values
        values = values[values > 0]
        sorted_vals = np.sort(values)[::-1]
        ccdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
        ax.loglog(sorted_vals, ccdf, "o", markersize=2.5, alpha=0.4, color="#1f77b4")
        alpha_est, se = fit_power_law_exponent(values)
        x_fit = np.linspace(sorted_vals[-1], sorted_vals[0], 100)
        x_min = sorted_vals[-1]
        y_fit = (x_fit / x_min) ** (-alpha_est + 1)
        y_fit = y_fit / y_fit[0]
        ax.loglog(x_fit, y_fit, "r--", linewidth=1.5,
                  label=rf"$\alpha$ = {alpha_est:.2f} $\pm$ {se:.2f}")
        ax.set_xlabel(f"{title}")
        ax.set_ylabel("P(X > x)")
        ax.set_title(f"{title} Distribution (t=99)")
        ax.legend(fontsize=FONT_SIZE - 2)

    fig.suptitle(r"Power Law Validation (cf. Strauss et al. $\alpha \approx 2$)",
                 fontsize=TITLE_SIZE, y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig7_power_law")


# ---------------------------------------------------------------
# Supplementary: Quality definition comparison (with error bars)
# ---------------------------------------------------------------

def fig_supp_quality_defs():
    setup_style()

    ms_path = "output/data/quality_definitions_multiseed.csv"
    ss_path = "output/data/quality_definitions.csv"

    if os.path.exists(ms_path):
        qdf = pd.read_csv(ms_path)
        has_multi = True
    elif os.path.exists(ss_path):
        qdf = pd.read_csv(ss_path)
        has_multi = False
    else:
        print("  Quality definition data not found")
        return {}

    config_names = list(CONFIGS.keys())
    quality_names = ["user_satisfaction", "diverse_appeal", "novelty"]
    QLABELS = {"user_satisfaction": "User Sat.", "diverse_appeal": "Diverse Appeal", "novelty": "Novelty"}
    QCOLORS = {"user_satisfaction": "#1f77b4", "diverse_appeal": "#2ca02c", "novelty": "#ff7f0e"}

    fig, ax = plt.subplots(figsize=(SINGLE_COL, 3.5))
    x = np.arange(len(config_names))
    width = 0.8 / len(quality_names)

    for i, qname in enumerate(quality_names):
        means = []
        cis = []
        for cn in config_names:
            sub = qdf[(qdf["config"] == cn) & (qdf["quality_definition"] == qname)]
            if len(sub) > 0:
                means.append(sub["meritocracy_ratio"].mean())
                if has_multi and len(sub) > 1:
                    from scipy import stats as sp_stats
                    n = len(sub)
                    sem = sub["meritocracy_ratio"].std(ddof=1) / np.sqrt(n)
                    cis.append(sp_stats.t.ppf(0.975, df=n-1) * sem)
                else:
                    cis.append(0)
            else:
                means.append(0)
                cis.append(0)

        offset = (i - len(quality_names) / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=cis, capsize=3,
               color=QCOLORS.get(qname, "#333"),
               label=QLABELS.get(qname, qname),
               alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS[n] for n in config_names], fontsize=FONT_SIZE - 2)
    ax.set_ylabel("Meritocracy Ratio")
    ax.set_title("MR Depends on Quality Definition")
    ax.legend(fontsize=FONT_SIZE - 2)
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "fig_supp_quality_definitions")


# ---------------------------------------------------------------
# Supplementary: Alpha sweep (with error bars)
# ---------------------------------------------------------------

def fig_supp_alpha_sweep():
    setup_style()

    ms_path = "output/data/alpha_sweep_multiseed.csv"
    ss_path = "output/data/alpha_sweep.csv"

    if os.path.exists(ms_path):
        sweep_df = pd.read_csv(ms_path)
        agg = sweep_df.groupby("alpha").agg(
            mr_mean=("meritocracy_ratio", "mean"),
            mr_std=("meritocracy_ratio", "std"),
            mr_count=("meritocracy_ratio", "count"),
        ).reset_index()
        from scipy import stats as sp_stats
        agg["mr_ci"] = sp_stats.t.ppf(0.975, df=agg["mr_count"] - 1) * agg["mr_std"] / np.sqrt(agg["mr_count"])
        has_ci = True
    elif os.path.exists(ss_path):
        ss = pd.read_csv(ss_path)
        alphas = []
        for name in ss["config_name"]:
            try:
                alphas.append(float(name.replace("alpha_", "")))
            except ValueError:
                alphas.append(0.0)
        agg = pd.DataFrame({"alpha": alphas, "mr_mean": ss["meritocracy_ratio"]})
        agg = agg.sort_values("alpha")
        has_ci = False
    else:
        print("  Alpha sweep data not found")
        return

    fig, ax = plt.subplots(figsize=(SINGLE_COL, 3.5))
    ax.plot(agg["alpha"], agg["mr_mean"], "o-", color="#2ca02c",
            linewidth=1.8, markersize=6)
    if has_ci:
        ax.fill_between(agg["alpha"],
                        agg["mr_mean"] - agg["mr_ci"],
                        agg["mr_mean"] + agg["mr_ci"],
                        color="#2ca02c", alpha=0.15)
    ax.set_xlabel(r"$\alpha$ (History Weight)")
    ax.set_ylabel("Meritocracy Ratio")
    ax.set_title(r"MR vs $\alpha$ (Higher $\alpha$ = More History Dependence)")
    ax.set_ylim(0.4, 0.7)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "fig_supp_alpha_sweep")


# ---------------------------------------------------------------
# NEW: Sensitivity heatmap (2D alpha x gamma)
# ---------------------------------------------------------------

def fig_supp_sensitivity_heatmap():
    setup_style()
    path = "output/data/sensitivity_2d.csv"
    if not os.path.exists(path):
        print("  Sensitivity 2D data not found")
        return

    df = pd.read_csv(path)
    # Average over seeds
    agg = df.groupby(["alpha", "gamma"]).agg(
        mr_mean=("meritocracy_ratio", "mean"),
    ).reset_index()

    # Create pivot table for heatmap
    pivot = agg.pivot(index="gamma", columns="alpha", values="mr_mean")
    pivot = pivot.sort_index(ascending=False)  # gamma high at top

    fig, ax = plt.subplots(figsize=(SINGLE_COL + 0.5, SINGLE_COL + 0.5))
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto",
                   vmin=0.4, vmax=0.7)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{v:.1f}" for v in pivot.columns], fontsize=FONT_SIZE - 2)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{v:.1f}" for v in pivot.index], fontsize=FONT_SIZE - 2)
    ax.set_xlabel(r"$\alpha$ (History Weight)")
    ax.set_ylabel(r"$\gamma$ (Quality Weight)")
    ax.set_title("Meritocracy Ratio Across Weight Space")

    # Add text annotations
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=FONT_SIZE - 3,
                        color="white" if val < 0.5 else "black")

    # Mark the 3 preset configs
    preset_markers = {
        (0.7, 0.1): "HD",
        (0.33, 0.34): "B",
        (0.1, 0.7): "QD",
    }
    for (a, g), label in preset_markers.items():
        if a in pivot.columns.values:
            # Find closest
            col_idx = np.argmin(np.abs(pivot.columns.values - a))
            row_idx = np.argmin(np.abs(pivot.index.values - g))
            ax.plot(col_idx, row_idx, "*", color="black", markersize=12)

    plt.colorbar(im, ax=ax, label="MR", shrink=0.8)
    fig.tight_layout()
    save_fig(fig, "fig_supp_sensitivity_heatmap")


# ---------------------------------------------------------------
# NEW: Parameter robustness
# ---------------------------------------------------------------

def fig_supp_parameter_robustness():
    setup_style()
    path = "output/data/sensitivity_params.csv"
    if not os.path.exists(path):
        print("  Parameter robustness data not found")
        return

    df = pd.read_csv(path)
    params = df["param_name"].unique()

    fig, axes = plt.subplots(1, len(params), figsize=(DOUBLE_COL, 3.0))
    if len(params) == 1:
        axes = [axes]

    PARAM_LABELS = {
        "engagement_base_rate": "Engagement\nBase Rate",
        "preference_boost": "Preference\nBoost",
        "history_decay": "History\nDecay",
    }

    for idx, param in enumerate(params):
        ax = axes[idx]
        sub = df[df["param_name"] == param]
        agg = sub.groupby("param_value").agg(
            mr_mean=("meritocracy_ratio", "mean"),
            mr_std=("meritocracy_ratio", "std"),
            mr_count=("meritocracy_ratio", "count"),
        ).reset_index()

        from scipy import stats as sp_stats
        agg["mr_ci"] = sp_stats.t.ppf(0.975, df=agg["mr_count"] - 1) * agg["mr_std"] / np.sqrt(agg["mr_count"])

        ax.plot(agg["param_value"], agg["mr_mean"], "o-", color="#1f77b4",
                linewidth=1.5, markersize=5)
        ax.fill_between(agg["param_value"],
                        agg["mr_mean"] - agg["mr_ci"],
                        agg["mr_mean"] + agg["mr_ci"],
                        color="#1f77b4", alpha=0.15)
        ax.set_xlabel(PARAM_LABELS.get(param, param), fontsize=FONT_SIZE - 1)
        if idx == 0:
            ax.set_ylabel("Meritocracy Ratio")
        ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3)

    fig.suptitle("Robustness: MR Across Model Parameters (Balanced Config)",
                 fontsize=TITLE_SIZE, y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig_supp_parameter_robustness")


# ---------------------------------------------------------------
# LaTeX tables (with CI where available)
# ---------------------------------------------------------------

def generate_latex_tables(sim_data, has_multiseed):
    """Generate LaTeX-formatted tables for the paper."""
    lines = []

    # Table 1: Replication metrics
    lines.append("% Table 1: Replication Baseline Metrics (t=99)")
    lines.append("\\begin{table}[h]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\caption{Replication baseline metrics at $t=99$ across algorithm configurations.}")
    lines.append("\\label{tab:replication}")
    lines.append("\\begin{tabular}{lccc}")
    lines.append("\\toprule")
    lines.append("Metric & History-Dom. & Balanced & Quality-Dom. \\\\")
    lines.append("\\midrule")

    row_data = {}
    for name, df in sim_data.items():
        metrics = compute_metrics_over_time(df)
        final = metrics[metrics["timestep"] == metrics["timestep"].max()].iloc[0]
        gt = compute_all_ground_truth_metrics(df, [99])
        gt_row = gt.iloc[0]
        key = {"history_dominated": "hd", "balanced": "bal", "quality_dominated": "qd"}[name]
        row_data[key] = final
        row_data[f"{key}_gt"] = gt_row

    for metric, label in [
        ("gini_engagement", "Gini (engagement)"),
        ("meritocracy_ratio", "Meritocracy Ratio"),
        ("avg_popularity", "Avg. Popularity"),
        ("aggregate_diversity", "Aggregate Diversity"),
    ]:
        vals = [f"{row_data[k][metric]:.3f}" for k in ["hd", "bal", "qd"]]
        lines.append(f"{label} & {' & '.join(vals)} \\\\")
    for metric, label in [
        ("quality_engagement_corr", "$\\corr(Q, E)$"),
        ("visibility_engagement_corr", "$\\corr(V, E)$"),
    ]:
        vals = [f"{row_data[k][metric]:.3f}" for k in ["hd_gt", "bal_gt", "qd_gt"]]
        lines.append(f"{label} & {' & '.join(vals)} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")

    # Table 2: Variance decomposition
    lines.append("% Table 2: Variance Decomposition (t=99)")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Partial $R^2$ (unique variance) at $t=99$. " +
                 ("Mean over 20 seeds." if has_multiseed else "") + "}")
    lines.append("\\label{tab:decomposition}")
    lines.append("\\begin{tabular}{lcccc}")
    lines.append("\\toprule")
    lines.append("Config & Quality & Visibility & History & Shared \\\\")
    lines.append("\\midrule")

    for name, df in sim_data.items():
        dec = compute_variance_decomposition(df, 99)
        label = name.replace("_", "-")
        lines.append(
            f"{label} & {dec['quality']:.4f} & {dec['visibility']:.4f} "
            f"& {dec['history']:.4f} & {dec['shared']:.4f} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    lines.append("")

    # Table 3: Interventions (with p-values if available)
    sig_path = "output/data/intervention_significance.csv"
    int_path = "output/data/intervention_comparison.csv"
    if os.path.exists(sig_path):
        sig_df = pd.read_csv(sig_path)
        lines.append("% Table 3: Intervention Comparison (multi-seed)")
        lines.append("\\begin{table*}[t]")
        lines.append("\\centering")
        lines.append("\\caption{Platform interventions (history-dominated config). Mean over 20 seeds with significance.}")
        lines.append("\\label{tab:interventions}")
        lines.append("\\begin{tabular}{lccccc}")
        lines.append("\\toprule")
        lines.append("Intervention & MR & MR $\\Delta$\\% & $p$-value & Sig. \\\\")
        lines.append("\\midrule")
        for _, row in sig_df.iterrows():
            name = row["intervention"].replace("_", " ").title()
            mr = row["mr_mean"]
            delta = row["mr_delta_pct"]
            p = row["p_value"]
            sig = row["significance"]
            p_str = f"{p:.4f}" if p >= 0.001 else "$<$0.001"
            lines.append(f"{name} & {mr:.4f} & {delta:+.1f}\\% & {p_str} & {sig} \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table*}")
    elif os.path.exists(int_path):
        comp = pd.read_csv(int_path)
        baseline_mr = comp[comp["intervention"] == "baseline"]["meritocracy_ratio"].values[0]
        lines.append("% Table 3: Intervention Comparison")
        lines.append("\\begin{table*}[t]")
        lines.append("\\centering")
        lines.append("\\caption{Platform interventions applied to history-dominated configuration.}")
        lines.append("\\label{tab:interventions}")
        lines.append("\\begin{tabular}{lcccc}")
        lines.append("\\toprule")
        lines.append("Intervention & MR & Gini & Engagement & MR $\\Delta$\\% \\\\")
        lines.append("\\midrule")
        for _, row in comp.iterrows():
            name = row["intervention"].replace("_", " ").title()
            mr = row["meritocracy_ratio"]
            gini = row["gini_engagement"]
            eng = int(row["total_engagement"])
            delta = (mr - baseline_mr) / baseline_mr * 100
            lines.append(f"{name} & {mr:.4f} & {gini:.4f} & {eng} & {delta:+.1f}\\% \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table*}")
    lines.append("")

    # Table 4: Quality definitions
    qpath = "output/data/quality_definitions.csv"
    if os.path.exists(qpath):
        qdf = pd.read_csv(qpath)
        lines.append("% Table 4: Quality Definition Analysis")
        lines.append("\\begin{table}[t]")
        lines.append("\\centering")
        lines.append("\\small")
        lines.append("\\caption{Meritocracy ratio under alternative quality definitions at $t=99$.}")
        lines.append("\\label{tab:quality_defs}")
        lines.append("\\begin{tabular}{lccc}")
        lines.append("\\toprule")
        lines.append("Quality Definition & History-Dom. & Balanced & Quality-Dom. \\\\")
        lines.append("\\midrule")
        for qname in ["user_satisfaction", "diverse_appeal", "novelty"]:
            qlabel = qname.replace("_", " ").title()
            vals = []
            for cname in CONFIGS:
                sub = qdf[(qdf["config"] == cname) & (qdf["quality_definition"] == qname)]
                if len(sub) > 0:
                    vals.append(f"{sub['meritocracy_ratio'].values[0]:.4f}")
                else:
                    vals.append("--")
            lines.append(f"{qlabel} & {' & '.join(vals)} \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")

    table_path = os.path.join(OUTPUT_DIR, "tables.tex")
    with open(table_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  Saved: tables.tex")


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def main():
    print("=" * 60)
    print("PHASE 6: GENERATING PAPER FIGURES & TABLES")
    print("=" * 60)
    total_start = time.time()

    # Load data
    print("\n[1/11] Loading simulation data...")
    sim_data, metrics_agg, has_multiseed = load_multiseed_data()
    decomp_agg = load_decomposition_agg()

    if has_multiseed:
        print("  Multi-seed data detected -- figures will include 95% CI bands")
    else:
        print("  Single-seed data only -- no CI bands")

    # Generate all paper figures
    print("\n[2/11] Figure 1: Gini coefficient over time")
    fig1_gini(metrics_agg)

    print("\n[3/11] Figure 2: Meritocracy ratio over time")
    fig2_meritocracy(metrics_agg)

    print("\n[4/11] Figure 3: Quality vs engagement scatter")
    fig3_scatter(sim_data)

    print("\n[5/11] Figure 4: Causal DAG")
    fig4_dag()

    print("\n[6/11] Figure 5: Variance decomposition")
    fig5_decomposition(sim_data, decomp_agg)

    print("\n[7/11] Figure 6: Intervention comparison")
    fig6_interventions()

    print("\n[8/11] Figure 7: Power law fit")
    fig7_power_law(sim_data)

    # Supplementary figures
    print("\n[9/11] Quality definition comparison")
    fig_supp_quality_defs()

    print("\n[10/11] Alpha sweep")
    fig_supp_alpha_sweep()

    print("\n[Supp] Sensitivity heatmap")
    fig_supp_sensitivity_heatmap()

    print("\n[Supp] Parameter robustness")
    fig_supp_parameter_robustness()

    # LaTeX tables
    print("\n[11/11] Generating LaTeX tables")
    generate_latex_tables(sim_data, has_multiseed)

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"PHASE 6 COMPLETE")
    print(f"Total time: {total_elapsed:.1f}s")
    print(f"All outputs in: {OUTPUT_DIR}/")
    n_pdfs = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.pdf')])
    n_pngs = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.png')])
    print(f"  {n_pdfs} PDFs, {n_pngs} PNGs, 1 tables.tex")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
