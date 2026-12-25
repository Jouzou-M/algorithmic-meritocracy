"""Phase 3: Replication Baseline -- Mansoury et al. (CIKM 2020)

Runs the simulation across all three algorithm configurations and
computes replication metrics to validate the framework:
1. Popularity bias amplifies over feedback iterations
2. Aggregate diversity declines
3. Engagement inequality (Gini) increases

Generates publication-quality figures saved to output/figures/.

Usage:
    python run_replication.py
"""

import os
import time
import numpy as np
import pandas as pd

from src.config import SimulationConfig
from src.engine.simulation import SimulationEngine
from src.analysis.replication_metrics import (
    compute_metrics_over_time,
    fit_power_law_exponent,
    gini_coefficient,
)
from src.analysis.ground_truth import compute_all_ground_truth_metrics
from src.logging.export import export_to_csv
from src.visualization.figures import (
    plot_gini_over_time,
    plot_meritocracy_ratio_over_time,
    plot_quality_vs_engagement_scatter,
    plot_power_law_fit,
    plot_replication_dashboard,
)


# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------
CONFIGS = {
    "history_dominated": "config/presets/history_dominated.yaml",
    "balanced": "config/presets/balanced.yaml",
    "quality_dominated": "config/presets/quality_dominated.yaml",
}
OUTPUT_DIR = "output"
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
DATA_DIR = os.path.join(OUTPUT_DIR, "data")

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def run_config(name: str, yaml_path: str) -> pd.DataFrame:
    """Run a single simulation configuration and return the DataFrame."""
    print(f"\n{'='*60}")
    print(f"Running: {name}")
    print(f"{'='*60}")

    config = SimulationConfig.from_yaml(yaml_path)
    config.validate()
    engine = SimulationEngine(config)

    start = time.time()
    collector = engine.run()
    elapsed = time.time() - start

    df = collector.to_dataframe()
    print(f"  Completed in {elapsed:.1f}s -- {len(df)} records")

    # Save raw data
    export_to_csv(df, os.path.join(DATA_DIR, f"{name}.csv"))
    return df


def print_replication_summary(
    name: str, df: pd.DataFrame, metrics: pd.DataFrame
):
    """Print a concise summary of replication metrics for one config."""
    print(f"\n--- {name} ---")

    # Gini trend
    g_first = metrics["gini_engagement"].iloc[0]
    g_last = metrics["gini_engagement"].iloc[-1]
    g_change = ((g_last - g_first) / g_first * 100) if g_first > 0 else 0
    print(f"  Gini (engagement):  {g_first:.4f} -> {g_last:.4f}  ({g_change:+.1f}%)")

    # Avg popularity trend
    p_first = metrics["avg_popularity"].iloc[1] if len(metrics) > 1 else 0
    p_last = metrics["avg_popularity"].iloc[-1]
    print(f"  Avg popularity:     {p_first:.4f} -> {p_last:.4f}")

    # Aggregate diversity trend
    d_first = metrics["aggregate_diversity"].iloc[0]
    d_last = metrics["aggregate_diversity"].iloc[-1]
    d_change = ((d_last - d_first) / d_first * 100) if d_first > 0 else 0
    print(f"  Agg diversity:      {d_first:.3f} -> {d_last:.3f}  ({d_change:+.1f}%)")

    # Concentration
    c_first = metrics["engagement_concentration_top10pct"].iloc[0]
    c_last = metrics["engagement_concentration_top10pct"].iloc[-1]
    print(f"  Top 10% share:      {c_first:.3f} -> {c_last:.3f}")

    # Meritocracy ratio
    mr_first = metrics["meritocracy_ratio"].iloc[0]
    mr_last = metrics["meritocracy_ratio"].iloc[-1]
    mr_change = ((mr_last - mr_first) / mr_first * 100) if mr_first > 0 else 0
    print(f"  Meritocracy ratio:  {mr_first:.3f} -> {mr_last:.3f}  ({mr_change:+.1f}%)")

    # Power law fit at final timestep
    final = df[df["timestep"] == df["timestep"].max()]
    alpha_eng, se_eng = fit_power_law_exponent(final["engagement_received"].values)
    alpha_vis, se_vis = fit_power_law_exponent(final["visibility_allocated"].values)
    print(f"  Power law alpha (eng):  {alpha_eng:.2f} +/- {se_eng:.2f}")
    print(f"  Power law alpha (vis):  {alpha_vis:.2f} +/- {se_vis:.2f}")


def main():
    print("=" * 60)
    print("PHASE 3: REPLICATION BASELINE")
    print("Mansoury et al. (CIKM 2020) -- Feedback Loop & Bias Amplification")
    print("=" * 60)

    total_start = time.time()

    # ---- Run all configurations ----
    sim_data = {}
    metrics_data = {}

    for name, yaml_path in CONFIGS.items():
        df = run_config(name, yaml_path)
        sim_data[name] = df
        metrics_data[name] = compute_metrics_over_time(df)

    # ---- Print replication summaries ----
    print("\n" + "=" * 60)
    print("REPLICATION RESULTS SUMMARY")
    print("=" * 60)

    for name in CONFIGS:
        print_replication_summary(name, sim_data[name], metrics_data[name])

    # ---- Check replication criteria ----
    print("\n" + "=" * 60)
    print("REPLICATION CRITERIA CHECK")
    print("=" * 60)

    hist_metrics = metrics_data["history_dominated"]
    checks = {
        "Gini increases (history-dominated)": (
            hist_metrics["gini_engagement"].iloc[-1]
            > hist_metrics["gini_engagement"].iloc[0]
        ),
        "Avg popularity increases": (
            hist_metrics["avg_popularity"].iloc[-1]
            > hist_metrics["avg_popularity"].iloc[2]  # skip t=0 (no history yet)
        ),
        "Meritocracy ratio declines": (
            hist_metrics["meritocracy_ratio"].iloc[-1]
            < hist_metrics["meritocracy_ratio"].iloc[0]
        ),
        "History-dom more unequal than quality-dom": (
            metrics_data["history_dominated"]["gini_engagement"].iloc[-1]
            > metrics_data["quality_dominated"]["gini_engagement"].iloc[-1]
        ),
    }

    for check_name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {check_name}")

    # ---- Save metrics ----
    for name, m in metrics_data.items():
        export_to_csv(m, os.path.join(DATA_DIR, f"metrics_{name}.csv"))

    # ---- Generate figures ----
    print("\n" + "=" * 60)
    print("GENERATING FIGURES")
    print("=" * 60)

    # Fig 1: Gini over time
    plot_gini_over_time(
        metrics_data,
        save_path=os.path.join(FIGURE_DIR, "fig1_gini_over_time.png"),
    )

    # Fig 2: Meritocracy ratio over time
    plot_meritocracy_ratio_over_time(
        metrics_data,
        save_path=os.path.join(FIGURE_DIR, "fig2_meritocracy_ratio.png"),
    )

    # Fig 3: Quality vs engagement scatter (one per config)
    for name, df in sim_data.items():
        plot_quality_vs_engagement_scatter(
            df, config_name=name,
            save_path=os.path.join(FIGURE_DIR, f"fig3_scatter_{name}.png"),
        )

    # Fig 7: Power law fit (history-dominated at final timestep)
    plot_power_law_fit(
        sim_data["history_dominated"],
        save_path=os.path.join(FIGURE_DIR, "fig7_power_law_fit.png"),
    )

    # Replication dashboard (4-panel summary)
    plot_replication_dashboard(
        metrics_data,
        save_path=os.path.join(FIGURE_DIR, "replication_dashboard.png"),
    )

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"TOTAL TIME: {total_elapsed:.1f}s")
    print(f"Figures saved to: {FIGURE_DIR}/")
    print(f"Data saved to: {DATA_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
