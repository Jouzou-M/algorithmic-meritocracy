"""Phase 4: Causal Decomposition -- The Novel Contribution

Runs three complementary causal analysis methods across all algorithm
configurations and generates publication-quality figures:

1. Regression-based variance decomposition (partial R-squared)
   -> Shows how quality/visibility/history contributions shift over time

2. IPW (Inverse Propensity Weighting) causal estimation
   -> Estimates the Average Treatment Effect of visibility on engagement

3. IPW-adjusted ranking divergence
   -> Measures how much the algorithm distorts "natural" rankings

Key target findings:
- For history-dominated: quality explains <30% of engagement by t=99
- Top 1% creators: only 15-30% of engagement attributable to quality
- IPW adjustment substantially changes creator rankings (Spearman < 0.7)
- Feedback loop amplifies the visibility->engagement path over time

Usage:
    python run_causal_analysis.py
"""

import os
import time
import numpy as np
import pandas as pd

from src.config import SimulationConfig
from src.engine.simulation import SimulationEngine
from src.analysis.regression import (
    fit_engagement_model,
    compute_variance_decomposition,
    compute_variance_decomposition_over_time,
    compute_coefficient_trajectories,
)
from src.analysis.ipw import (
    estimate_ate_of_visibility,
    compute_ipw_adjusted_rankings,
    compute_ate_over_time,
    compute_ranking_divergence_ipw,
)
from src.analysis.ground_truth import compute_all_ground_truth_metrics
from src.logging.export import export_to_csv
from src.visualization.figures import (
    plot_causal_diagram,
    plot_variance_decomposition,
    plot_variance_decomposition_comparison,
    plot_ate_over_time,
    plot_coefficient_trajectories,
    plot_ranking_comparison,
    plot_causal_dashboard,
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
    print(f"Running simulation: {name}")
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


def print_regression_summary(name: str, df: pd.DataFrame):
    """Print regression decomposition summary for one config."""
    print(f"\n--- Regression Decomposition: {name} ---")

    # Early vs late timestep comparison
    for t_label, t in [("Early (t=5)", 5), ("Late (t=99)", 99)]:
        result = fit_engagement_model(df, t)
        if "error" in result:
            print(f"  {t_label}: {result['error']}")
            continue

        pr2 = result["partial_r_squared"]
        std = result["standardised_coefficients"]
        r2 = result["r_squared"]

        # Compute quality share of explained variance
        total_unique = sum(pr2.values())
        q_share = (pr2["content_quality"] / total_unique * 100) if total_unique > 0 else 0

        print(f"  {t_label}:")
        print(f"    R-squared = {r2:.4f}")
        print(f"    Partial R-sq:  quality={pr2['content_quality']:.4f}  "
              f"visibility={pr2['visibility_allocated']:.4f}  "
              f"history={pr2['creator_history_score']:.4f}")
        print(f"    Std coefs:     quality={std['content_quality']:.4f}  "
              f"visibility={std['visibility_allocated']:.4f}  "
              f"history={std['creator_history_score']:.4f}")
        print(f"    Quality's share of explained variance: {q_share:.1f}%")


def print_ipw_summary(name: str, df: pd.DataFrame):
    """Print IPW causal analysis summary for one config."""
    print(f"\n--- IPW Analysis: {name} ---")

    for t_label, t in [("Early (t=5)", 5), ("Late (t=99)", 99)]:
        ate_result = estimate_ate_of_visibility(df, t)
        if "error" in ate_result:
            print(f"  {t_label}: {ate_result['error']}")
            continue

        print(f"  {t_label}:")
        print(f"    ATE (IPW):  {ate_result['ate_ipw']:.4f}  (SE={ate_result['se']:.4f})")
        print(f"    ATE (naive): {ate_result['ate_naive']:.4f}")
        print(f"    Adjustment:  {ate_result['adjustment_factor']:.4f}")
        print(f"    IPW treated mean:  {ate_result['ipw_treated_mean']:.2f}")
        print(f"    IPW control mean:  {ate_result['ipw_control_mean']:.2f}")

    # Ranking divergence at final timestep
    div_result = compute_ranking_divergence_ipw(df, 99)
    if "error" not in div_result:
        print(f"  Ranking divergence (t=99):")
        print(f"    Spearman (actual vs adjusted): {div_result['spearman_actual_vs_adjusted']:.4f}")
        print(f"    Mean |rank change|: {div_result['mean_abs_rank_change']:.1f}")
        print(f"    Top 1% mean |rank change|: {div_result['top1pct_mean_rank_change']:.1f}")
        print(f"    Top 10% mean |rank change|: {div_result['top10pct_mean_rank_change']:.1f}")
        print(f"    Top 10% quality above median: {div_result['top10pct_quality_above_median']:.1%}")


def check_target_findings(sim_data: dict):
    """Check whether the simulation reproduces the target findings."""
    print("\n" + "=" * 60)
    print("TARGET FINDINGS CHECK")
    print("=" * 60)

    hist_df = sim_data["history_dominated"]

    # 1. Quality share < 30% at t=99 for history-dominated
    decomp = compute_variance_decomposition(hist_df, 99)
    total_unique = decomp["quality"] + decomp["visibility"] + decomp["history"] + decomp["shared"]
    quality_share = (decomp["quality"] / total_unique * 100) if total_unique > 0 else 0

    check_1 = quality_share < 30
    print(f"  [{'PASS' if check_1 else 'FAIL'}] Quality explains <30% at t=99 "
          f"(history-dom): {quality_share:.1f}%")

    # 2. Quality share declines from early to late
    decomp_early = compute_variance_decomposition(hist_df, 5)
    total_early = (decomp_early["quality"] + decomp_early["visibility"]
                   + decomp_early["history"] + decomp_early["shared"])
    q_share_early = (decomp_early["quality"] / total_early * 100) if total_early > 0 else 0

    check_2 = quality_share < q_share_early
    print(f"  [{'PASS' if check_2 else 'FAIL'}] Quality share declines over time: "
          f"{q_share_early:.1f}% -> {quality_share:.1f}%")

    # 3. IPW adjustment increases confounding bias over time
    # (the gap between naive and IPW-adjusted ATE grows)
    div = compute_ranking_divergence_ipw(hist_df, 99)
    if "error" not in div:
        rho = div["spearman_actual_vs_adjusted"]
        mean_change = div["mean_abs_rank_change"]
        check_3 = mean_change > 10  # meaningful rank changes exist
        print(f"  [{'PASS' if check_3 else 'FAIL'}] IPW causes meaningful rank changes "
              f"(mean |change| > 10): {mean_change:.1f}")
        print(f"    (Spearman actual vs adjusted: {rho:.4f})")
    else:
        print(f"  [SKIP] IPW ranking check: {div['error']}")

    # 4. Confounding bias (naive - IPW gap) grows over time
    ate_early = estimate_ate_of_visibility(hist_df, 5)
    ate_late = estimate_ate_of_visibility(hist_df, 99)
    if "error" not in ate_early and "error" not in ate_late:
        bias_early = abs(ate_early["adjustment_factor"])
        bias_late = abs(ate_late["adjustment_factor"])
        check_4 = bias_late > bias_early
        print(f"  [{'PASS' if check_4 else 'FAIL'}] Confounding bias grows over time: "
              f"{bias_early:.2f} -> {bias_late:.2f}")
    else:
        print("  [SKIP] Confounding bias check: insufficient data")

    # 5. History-dominated has higher quality UNIQUE partial R-sq than
    # quality-dominated (because in quality-dom, visibility tracks quality
    # closely -> multicollinearity reduces quality's unique contribution)
    qd_df = sim_data["quality_dominated"]
    decomp_qd = compute_variance_decomposition(qd_df, 99)

    check_5 = decomp["quality"] > decomp_qd["quality"]
    print(f"  [{'PASS' if check_5 else 'FAIL'}] History-dom has higher unique quality "
          f"partial R-sq than quality-dom: {decomp['quality']:.4f} vs {decomp_qd['quality']:.4f}")
    print(f"    (In quality-dom, visibility tracks quality -> multicollinearity "
          f"absorbs quality's unique contribution)")

    # 6. Visibility coefficient grows over time for history-dominated
    coef_df = compute_coefficient_trajectories(hist_df)
    if len(coef_df) > 2:
        vis_early = coef_df.iloc[1]["visibility_coef"]
        vis_late = coef_df.iloc[-1]["visibility_coef"]
        check_6 = vis_late > vis_early
        print(f"  [{'PASS' if check_6 else 'FAIL'}] Visibility coefficient grows: "
              f"{vis_early:.4f} -> {vis_late:.4f}")


def main():
    print("=" * 60)
    print("PHASE 4: CAUSAL DECOMPOSITION")
    print("The Novel Contribution -- Three Complementary Methods")
    print("=" * 60)

    total_start = time.time()

    # ---- Run all simulations ----
    sim_data = {}
    for name, yaml_path in CONFIGS.items():
        sim_data[name] = run_config(name, yaml_path)

    # ---- Method 1: Regression Decomposition ----
    print("\n" + "=" * 60)
    print("METHOD 1: REGRESSION-BASED VARIANCE DECOMPOSITION")
    print("=" * 60)

    decomposition_data = {}
    coef_data = {}
    for name, df in sim_data.items():
        print_regression_summary(name, df)
        decomposition_data[name] = compute_variance_decomposition_over_time(df)
        coef_data[name] = compute_coefficient_trajectories(df)
        # Save
        export_to_csv(
            decomposition_data[name],
            os.path.join(DATA_DIR, f"decomposition_{name}.csv"),
        )
        export_to_csv(
            coef_data[name],
            os.path.join(DATA_DIR, f"coefficients_{name}.csv"),
        )

    # ---- Method 2: IPW Causal Estimation ----
    print("\n" + "=" * 60)
    print("METHOD 2: INVERSE PROPENSITY WEIGHTING (IPW)")
    print("=" * 60)

    ate_data = {}
    for name, df in sim_data.items():
        print_ipw_summary(name, df)
        ate_data[name] = compute_ate_over_time(df)
        export_to_csv(
            ate_data[name],
            os.path.join(DATA_DIR, f"ate_{name}.csv"),
        )

    # ---- Method 3: IPW Ranking Divergence ----
    print("\n" + "=" * 60)
    print("METHOD 3: IPW-ADJUSTED RANKING DIVERGENCE")
    print("=" * 60)

    ranking_data = {}
    for name, df in sim_data.items():
        rankings = compute_ipw_adjusted_rankings(df, 99)
        if len(rankings) > 0:
            ranking_data[name] = rankings
            export_to_csv(
                rankings,
                os.path.join(DATA_DIR, f"rankings_{name}.csv"),
            )
            div = compute_ranking_divergence_ipw(df, 99)
            print(f"\n  {name}:")
            for k, v in div.items():
                if k != "timestep":
                    print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")

    # ---- Check target findings ----
    check_target_findings(sim_data)

    # ---- Generate figures ----
    print("\n" + "=" * 60)
    print("GENERATING FIGURES")
    print("=" * 60)

    # Fig 4: Causal DAG
    plot_causal_diagram(
        save_path=os.path.join(FIGURE_DIR, "fig4_causal_diagram.png"),
    )

    # Fig 5: Variance decomposition per config
    for name in CONFIGS:
        plot_variance_decomposition(
            decomposition_data[name],
            config_name=name,
            save_path=os.path.join(FIGURE_DIR, f"fig5_decomposition_{name}.png"),
        )

    # Fig 5b: Comparison across configs
    plot_variance_decomposition_comparison(
        decomposition_data,
        save_path=os.path.join(FIGURE_DIR, "fig5b_decomposition_comparison.png"),
    )

    # ATE over time per config
    for name in CONFIGS:
        if name in ate_data and len(ate_data[name]) > 0:
            plot_ate_over_time(
                ate_data[name],
                config_name=name,
                save_path=os.path.join(FIGURE_DIR, f"fig_ate_{name}.png"),
            )

    # Coefficient trajectories per config
    for name in CONFIGS:
        if name in coef_data and len(coef_data[name]) > 0:
            plot_coefficient_trajectories(
                coef_data[name],
                config_name=name,
                save_path=os.path.join(FIGURE_DIR, f"fig_coefficients_{name}.png"),
            )

    # IPW ranking comparison per config
    for name in CONFIGS:
        if name in ranking_data and len(ranking_data[name]) > 0:
            plot_ranking_comparison(
                ranking_data[name],
                config_name=name,
                save_path=os.path.join(FIGURE_DIR, f"fig_rankings_{name}.png"),
            )

    # Causal dashboard
    plot_causal_dashboard(
        decomposition_data,
        coef_data,
        save_path=os.path.join(FIGURE_DIR, "causal_dashboard.png"),
    )

    # ---- Ground truth comparison ----
    print("\n" + "=" * 60)
    print("GROUND TRUTH COMPARISON")
    print("=" * 60)
    for name, df in sim_data.items():
        gt = compute_all_ground_truth_metrics(df, [5, 50, 99])
        print(f"\n  {name}:")
        for _, row in gt.iterrows():
            t = int(row["timestep"])
            print(f"    t={t}: MR={row['meritocracy_ratio']:.4f}  "
                  f"rank_div={row['rank_divergence']:.4f}  "
                  f"corr(Q,E)={row['quality_engagement_corr']:.4f}  "
                  f"corr(V,E)={row['visibility_engagement_corr']:.4f}")

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"PHASE 4 COMPLETE")
    print(f"Total time: {total_elapsed:.1f}s")
    print(f"Figures saved to: {FIGURE_DIR}/")
    print(f"Data saved to: {DATA_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
