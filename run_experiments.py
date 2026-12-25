"""Phase 5: Extended Experiments

Runs three experiment categories:
5a. Algorithm configuration sweep (fine-grained alpha variation)
5b. Quality definition analysis (3 definitions x 3 configs)
5c. Intervention testing (4 platform design interventions)

Generates publication-quality figures and data files for each.

Usage:
    python run_experiments.py
"""

import os
import time
import numpy as np
import pandas as pd

from src.config import SimulationConfig
from src.engine.simulation import SimulationEngine
from src.experiments.parameter_sweep import (
    load_preset_configs,
    run_parameter_sweep,
    generate_alpha_sweep_configs,
    compute_sweep_summary,
)
from src.experiments.interventions import (
    run_all_interventions,
    compute_intervention_comparison,
)
from src.analysis.quality_definitions import (
    compute_meritocracy_by_quality_definition,
    ALL_QUALITY_METRICS,
)
from src.analysis.ground_truth import compute_meritocracy_ratio
from src.analysis.replication_metrics import gini_coefficient
from src.logging.export import export_to_csv
from src.visualization.figures import (
    plot_intervention_comparison,
    plot_alpha_sweep,
    plot_quality_definition_comparison,
)


# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------
OUTPUT_DIR = "output"
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
DATA_DIR = os.path.join(OUTPUT_DIR, "data")

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Reduced timesteps for the sweep (speed vs precision trade-off)
SWEEP_TIMESTEPS = 50


# ---------------------------------------------------------------
# 5a. Algorithm Configuration Sweep
# ---------------------------------------------------------------

def run_alpha_sweep():
    """Run fine-grained sweep over alpha values."""
    print("\n" + "=" * 60)
    print("5a. ALGORITHM CONFIGURATION SWEEP")
    print("Varying alpha (history weight) from 0.0 to 0.8")
    print("=" * 60)

    configs = generate_alpha_sweep_configs(
        alpha_values=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        n_timesteps=SWEEP_TIMESTEPS,
    )

    sweep_results = run_parameter_sweep(configs)
    sweep_summary = compute_sweep_summary(
        sweep_results, timestep=SWEEP_TIMESTEPS - 1
    )

    # Print summary
    print("\n--- Alpha Sweep Summary ---")
    for _, row in sweep_summary.iterrows():
        print(f"  {row['config_name']}: "
              f"MR={row['meritocracy_ratio']:.4f}  "
              f"Gini={row['gini_engagement']:.4f}  "
              f"Q_R2={row['quality_partial_r2']:.4f}  "
              f"V_R2={row['visibility_partial_r2']:.4f}")

    # Save
    export_to_csv(sweep_summary, os.path.join(DATA_DIR, "alpha_sweep.csv"))

    # Plot
    plot_alpha_sweep(
        sweep_summary,
        save_path=os.path.join(FIGURE_DIR, "fig_alpha_sweep.png"),
    )

    return sweep_results, sweep_summary


# ---------------------------------------------------------------
# 5b. Quality Definition Analysis
# ---------------------------------------------------------------

def run_quality_analysis(sim_data: dict = None):
    """Run quality definition comparison across configs."""
    print("\n" + "=" * 60)
    print("5b. QUALITY DEFINITION ANALYSIS")
    print("Three quality definitions x three algorithm configs")
    print("=" * 60)

    # Run the 3 preset configs if not provided
    if sim_data is None:
        sim_data = {}
        preset_configs = load_preset_configs()
        for config in preset_configs:
            name = config.experiment_name
            print(f"\n  Running simulation: {name}")
            engine = SimulationEngine(config)
            collector = engine.run()
            sim_data[name] = collector.to_dataframe()

    # Compute meritocracy under each quality definition
    quality_results = {}
    for name, df in sim_data.items():
        final_t = df["timestep"].max()
        quality_results[name] = compute_meritocracy_by_quality_definition(
            df, timestep=final_t
        )

    # Print comparison
    print("\n--- Quality Definition Comparison ---")
    print(f"  {'Config':<25} {'Quality Def':<20} {'MR':>8} {'corr(Q,E)':>10}")
    print(f"  {'-'*25} {'-'*20} {'-'*8} {'-'*10}")

    quality_rows = []
    for config_name, q_results in quality_results.items():
        for q_name, metrics in q_results.items():
            mr = metrics["meritocracy_ratio"]
            corr = metrics["quality_engagement_corr"]
            print(f"  {config_name:<25} {q_name:<20} {mr:>8.4f} {corr:>10.4f}")
            quality_rows.append({
                "config": config_name,
                "quality_definition": q_name,
                "meritocracy_ratio": mr,
                "quality_engagement_corr": corr,
                "visibility_engagement_corr": metrics["visibility_engagement_corr"],
            })

    quality_df = pd.DataFrame(quality_rows)
    export_to_csv(quality_df, os.path.join(DATA_DIR, "quality_definitions.csv"))

    # Plot
    plot_quality_definition_comparison(
        quality_results,
        save_path=os.path.join(FIGURE_DIR, "fig_quality_definitions.png"),
    )

    # Key finding check
    print("\n--- Key Finding: MR Varies by Definition ---")
    for config_name, q_results in quality_results.items():
        mrs = [q_results[q]["meritocracy_ratio"] for q in q_results]
        spread = max(mrs) - min(mrs)
        print(f"  {config_name}: MR range = [{min(mrs):.4f}, {max(mrs):.4f}] "
              f"(spread = {spread:.4f})")

    return quality_results


# ---------------------------------------------------------------
# 5c. Intervention Testing
# ---------------------------------------------------------------

def run_intervention_tests():
    """Run all 4 interventions on the history-dominated config."""
    print("\n" + "=" * 60)
    print("5c. INTERVENTION TESTING")
    print("Testing 4 platform design interventions")
    print("=" * 60)

    # Use history-dominated config as the baseline (worst case for meritocracy)
    config = SimulationConfig.from_yaml("config/presets/history_dominated.yaml")
    config.validate()

    intervention_results = run_all_interventions(config)

    # Compute comparison
    final_t = config.n_timesteps - 1
    comparison = compute_intervention_comparison(
        intervention_results, timestep=final_t
    )

    # Print comparison table
    print("\n--- Intervention Comparison (t=99) ---")
    print(f"  {'Intervention':<22} {'MR':>7} {'MR%':>8} "
          f"{'Gini_E':>8} {'Eng%':>8}")
    print(f"  {'-'*22} {'-'*7} {'-'*8} {'-'*8} {'-'*8}")

    baseline_mr = comparison[comparison["intervention"] == "baseline"]["meritocracy_ratio"].values[0]
    baseline_eng = comparison[comparison["intervention"] == "baseline"]["total_engagement"].values[0]

    for _, row in comparison.iterrows():
        name = row["intervention"]
        mr = row["meritocracy_ratio"]
        mr_change = ((mr - baseline_mr) / baseline_mr * 100)
        gini = row["gini_engagement"]
        eng_change = ((row["total_engagement"] - baseline_eng) / baseline_eng * 100)

        print(f"  {name:<22} {mr:>7.4f} {mr_change:>+7.1f}% "
              f"{gini:>8.4f} {eng_change:>+7.1f}%")

    # Save
    export_to_csv(comparison, os.path.join(DATA_DIR, "intervention_comparison.csv"))

    # Plot
    plot_intervention_comparison(
        comparison,
        save_path=os.path.join(FIGURE_DIR, "fig6_intervention_comparison.png"),
    )

    # Key finding checks
    print("\n--- Intervention Finding Checks ---")

    for _, row in comparison.iterrows():
        if row["intervention"] == "baseline":
            continue
        name = row["intervention"]
        mr = row["meritocracy_ratio"]
        mr_improved = mr > baseline_mr
        eng_change = ((row["total_engagement"] - baseline_eng) / baseline_eng * 100)

        status = "PASS" if mr_improved else "FAIL"
        print(f"  [{status}] {name} improves MR: {baseline_mr:.4f} -> {mr:.4f} "
              f"(engagement cost: {eng_change:+.1f}%)")

    return intervention_results, comparison


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def main():
    print("=" * 60)
    print("PHASE 5: EXTENDED EXPERIMENTS")
    print("=" * 60)

    total_start = time.time()

    # 5a: Alpha sweep
    sweep_results, sweep_summary = run_alpha_sweep()

    # 5b: Quality definition analysis (reuse 3 preset configs)
    # Run the 3 presets for quality analysis
    preset_data = {}
    preset_configs = load_preset_configs()
    for config in preset_configs:
        name = config.experiment_name
        if name in sweep_results:
            # Reuse from sweep if same config name exists
            preset_data[name] = sweep_results[name]
        else:
            print(f"\n  Running simulation for quality analysis: {name}")
            engine = SimulationEngine(config)
            collector = engine.run()
            preset_data[name] = collector.to_dataframe()

    quality_results = run_quality_analysis(preset_data)

    # 5c: Intervention testing
    intervention_results, comparison = run_intervention_tests()

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"PHASE 5 COMPLETE")
    print(f"Total time: {total_elapsed:.1f}s")
    print(f"Figures saved to: {FIGURE_DIR}/")
    print(f"Data saved to: {DATA_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
