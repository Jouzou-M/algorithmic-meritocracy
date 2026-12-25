"""Generate Experiment 4 figures from saved CSV data.

Reads the output CSV files produced by run_e4_adaptive.py and generates
all E4 figures (fig11-fig13 + supplementary).

Usage:
    python generate_e4_figures.py
"""

import pandas as pd
from src.visualization.adaptive_figures import generate_all_e4_figures


def main():
    print("Loading E4 data...")
    system_df = pd.read_csv("output/data/experiment_4_system_metrics.csv")
    wh_df = pd.read_csv("output/data/experiment_4_weight_history.csv")
    convergence_df = pd.read_csv("output/data/experiment_4_convergence.csv")

    print(f"  System metrics: {len(system_df)} rows")
    print(f"  Weight history: {len(wh_df)} rows")
    print(f"  Convergence: {len(convergence_df)} rows")
    print(f"  Configs: {sorted(system_df['config'].unique())}")
    print()

    generate_all_e4_figures(
        system_metrics_df=system_df,
        weight_history_df=wh_df,
        convergence_df=convergence_df,
        output_dir="output/paper",
    )


if __name__ == "__main__":
    main()
