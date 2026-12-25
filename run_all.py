"""Master script: reproduce the entire pipeline with multi-seed statistical rigor.

Runs all phases in order:
  Phase 3: Replication baseline (Mansoury et al.) -- 20 seeds per config
  Phase 4: Causal decomposition (novel contribution) -- 20 seeds per config
  Phase 5: Extended experiments (sweep, quality defs, interventions) -- 20 seeds
  Phase 5b: Sensitivity analysis (2D sweep, parameter robustness)
  Phase 6: Paper figures & LaTeX tables (with CI bands and error bars)

Usage:
    python run_all.py              # Full pipeline (~35 min)
    python run_all.py --quick      # Skip sims if data exists, just regen figures
    python run_all.py --seeds 5    # Use fewer seeds for quick testing

Total time: ~35 minutes with 20 seeds on a modern machine.
"""

import copy
import os
import sys
import time
import numpy as np
import pandas as pd

from src.config import SimulationConfig, AlgorithmConfig
from src.engine.simulation import SimulationEngine
from src.analysis.aggregation import (
    DEFAULT_SEEDS,
    run_multi_seed,
    aggregate_time_series,
    aggregate_scalars,
    paired_permutation_test,
    significance_stars,
)
from src.analysis.replication_metrics import (
    compute_metrics_over_time,
    gini_coefficient,
)
from src.analysis.ground_truth import (
    compute_meritocracy_ratio,
    compute_all_ground_truth_metrics,
)
from src.analysis.regression import (
    compute_variance_decomposition_over_time,
    compute_variance_decomposition,
    fit_engagement_model_cv,
    fit_engagement_model_glm,
)
from src.analysis.ipw import (
    compute_ate_over_time,
    compute_ranking_divergence_ipw,
)
from src.analysis.quality_definitions import (
    compute_meritocracy_by_quality_definition,
)
from src.experiments.interventions import (
    run_all_interventions,
    compute_intervention_comparison,
    run_exploration_bonus,
    run_visibility_floor,
    run_history_dampening,
    run_gini_constraint,
    ExplorationBonusEngine,
    VisibilityFloorEngine,
    HistoryDampeningEngine,
    GiniConstraintEngine,
)
from src.experiments.parameter_sweep import (
    generate_alpha_sweep_configs,
    compute_sweep_summary,
)
from src.experiments.sensitivity import (
    run_2d_alpha_gamma_sweep,
    run_parameter_robustness,
)
from src.logging.export import export_to_csv


# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------
CONFIGS = {
    "history_dominated": "config/presets/history_dominated.yaml",
    "balanced": "config/presets/balanced.yaml",
    "quality_dominated": "config/presets/quality_dominated.yaml",
}

OUTPUT_DIR = "output"
DATA_DIR = os.path.join(OUTPUT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def parse_args():
    quick = "--quick" in sys.argv
    n_seeds = 20
    for i, arg in enumerate(sys.argv):
        if arg == "--seeds" and i + 1 < len(sys.argv):
            n_seeds = int(sys.argv[i + 1])
    seeds = list(range(42, 42 + n_seeds))
    return quick, seeds


# ---------------------------------------------------------------
# Phase 3: Multi-seed replication
# ---------------------------------------------------------------

def run_phase3_replication(seeds):
    """Run replication baseline across configs with multiple seeds."""
    print("\n" + "=" * 60)
    print("PHASE 3: MULTI-SEED REPLICATION BASELINE")
    print(f"  {len(seeds)} seeds per config, 3 configs = {len(seeds)*3} runs")
    print("=" * 60)

    all_sim_data = {}  # name -> {seed: df}
    all_metrics = {}   # name -> {seed: metrics_df}

    for name, yaml_path in CONFIGS.items():
        print(f"\n--- {name} ---")
        config = SimulationConfig.from_yaml(yaml_path)
        config.validate()

        seed_dfs = run_multi_seed(config, seeds=seeds)
        all_sim_data[name] = seed_dfs

        # Compute metrics per seed
        seed_metrics = {}
        for seed, df in seed_dfs.items():
            seed_metrics[seed] = compute_metrics_over_time(df)
        all_metrics[name] = seed_metrics

        # Save multi-seed raw data (concatenated with seed column)
        frames = []
        for seed, df in seed_dfs.items():
            d = df.copy()
            d["seed"] = seed
            frames.append(d)
        combined = pd.concat(frames, ignore_index=True)
        export_to_csv(combined, os.path.join(DATA_DIR, f"{name}_multiseed.csv"))

        # Also save single-seed for backward compat (seed=42)
        export_to_csv(seed_dfs[seeds[0]], os.path.join(DATA_DIR, f"{name}.csv"))

        # Save aggregated metrics
        metric_cols = [c for c in seed_metrics[seeds[0]].columns if c != "timestep"]
        agg = aggregate_time_series(seed_metrics, metric_cols)
        export_to_csv(agg, os.path.join(DATA_DIR, f"metrics_{name}_aggregated.csv"))
        # Single-seed metrics for backward compat
        export_to_csv(seed_metrics[seeds[0]], os.path.join(DATA_DIR, f"metrics_{name}.csv"))

    return all_sim_data, all_metrics


# ---------------------------------------------------------------
# Phase 4: Multi-seed causal analysis
# ---------------------------------------------------------------

def run_phase4_causal(all_sim_data, seeds):
    """Run causal analysis (decomposition, IPW, ground truth) per seed."""
    print("\n" + "=" * 60)
    print("PHASE 4: MULTI-SEED CAUSAL DECOMPOSITION")
    print("=" * 60)

    for name, seed_dfs in all_sim_data.items():
        print(f"\n--- {name} ---")

        # Variance decomposition per seed
        decomp_per_seed = {}
        for seed, df in seed_dfs.items():
            decomp_per_seed[seed] = compute_variance_decomposition_over_time(df)
        decomp_cols = ["quality", "visibility", "history", "shared", "r_squared_full", "unexplained"]
        agg_decomp = aggregate_time_series(decomp_per_seed, decomp_cols)
        export_to_csv(agg_decomp, os.path.join(DATA_DIR, f"decomposition_{name}_aggregated.csv"))
        # Single-seed for backward compat
        export_to_csv(decomp_per_seed[seeds[0]], os.path.join(DATA_DIR, f"decomposition_{name}.csv"))

        # IPW ATE per seed (only at 5 key timesteps for speed)
        print(f"  IPW analysis...")
        ate_per_seed = {}
        for seed, df in seed_dfs.items():
            ate_per_seed[seed] = compute_ate_over_time(df, timesteps=[0, 25, 50, 75, 99])
        ate_cols = ["ate_ipw", "ate_naive", "se", "adjustment_factor"]
        agg_ate = aggregate_time_series(ate_per_seed, ate_cols)
        export_to_csv(agg_ate, os.path.join(DATA_DIR, f"ate_{name}_aggregated.csv"))
        export_to_csv(ate_per_seed[seeds[0]], os.path.join(DATA_DIR, f"ate_{name}.csv"))

        # Ground truth metrics per seed
        gt_per_seed = {}
        for seed, df in seed_dfs.items():
            gt_per_seed[seed] = compute_all_ground_truth_metrics(df)
        gt_cols = ["meritocracy_ratio", "rank_divergence", "quality_engagement_corr", "visibility_engagement_corr"]
        agg_gt = aggregate_time_series(gt_per_seed, gt_cols)
        export_to_csv(agg_gt, os.path.join(DATA_DIR, f"ground_truth_{name}_aggregated.csv"))

        # IPW ranking divergence at t=99 per seed
        rank_metrics = {}
        for seed, df in seed_dfs.items():
            div = compute_ranking_divergence_ipw(df, 99)
            if "error" not in div:
                rank_metrics[seed] = {k: v for k, v in div.items() if k != "timestep"}
        if rank_metrics:
            agg_rank = aggregate_scalars(rank_metrics)
            print(f"  Rank divergence (t=99): mean |rank change| = "
                  f"{agg_rank.get('mean_abs_rank_change', {}).get('mean', 0):.1f} "
                  f"+/- {agg_rank.get('mean_abs_rank_change', {}).get('std', 0):.1f}")

    # Cross-validation and GLM robustness (single seed, final timestep)
    print("\n  Running CV and GLM robustness checks...")
    robustness_rows = []
    for name, seed_dfs in all_sim_data.items():
        df = seed_dfs[seeds[0]]
        cv_result = fit_engagement_model_cv(df, 99)
        glm_poisson = fit_engagement_model_glm(df, 99, family="poisson")

        if "error" not in cv_result:
            print(f"  {name} CV R2: {cv_result['cv_r2_mean']:.4f} "
                  f"(train: {cv_result['train_r2_mean']:.4f})")
        if "error" not in glm_poisson:
            print(f"  {name} Poisson pseudo-R2: {glm_poisson['pseudo_r2']:.4f}")

        robustness_rows.append({
            "config": name,
            "ols_r2_insample": cv_result.get("train_r2_mean", None),
            "ols_r2_cv": cv_result.get("cv_r2_mean", None),
            "poisson_pseudo_r2": glm_poisson.get("pseudo_r2", None),
            "poisson_aic": glm_poisson.get("aic", None),
        })

    export_to_csv(pd.DataFrame(robustness_rows), os.path.join(DATA_DIR, "glm_robustness.csv"))


# ---------------------------------------------------------------
# Phase 5: Multi-seed experiments
# ---------------------------------------------------------------

def run_phase5_experiments(all_sim_data, seeds):
    """Run alpha sweep, quality defs, and interventions with multi-seed."""
    print("\n" + "=" * 60)
    print("PHASE 5: MULTI-SEED EXPERIMENTS")
    print("=" * 60)

    # 5a: Alpha sweep with multi-seed
    print("\n--- 5a: Alpha Sweep (multi-seed) ---")
    alpha_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    sweep_rows = []

    for alpha in alpha_values:
        gamma = round(1.0 - alpha - 0.2, 2)
        if gamma < 0:
            continue
        print(f"  alpha={alpha} (gamma={gamma})")

        config = SimulationConfig(
            algorithm=AlgorithmConfig(alpha=alpha, beta=0.2, gamma=gamma),
            n_timesteps=50,
            experiment_name=f"alpha_{alpha:.1f}",
        )

        seed_dfs = run_multi_seed(config, seeds=seeds, verbose=False)
        final_t = 49

        for seed, df in seed_dfs.items():
            sub = df[df["timestep"] == final_t]
            mr = compute_meritocracy_ratio(df, final_t)
            gini = gini_coefficient(sub["engagement_received"].values)
            decomp = compute_variance_decomposition(df, final_t)

            sweep_rows.append({
                "alpha": alpha,
                "gamma": gamma,
                "seed": seed,
                "meritocracy_ratio": mr,
                "gini_engagement": gini,
                "quality_partial_r2": decomp.get("quality", 0),
                "visibility_partial_r2": decomp.get("visibility", 0),
                "shared_r2": decomp.get("shared", 0),
                "total_engagement": sub["engagement_received"].sum(),
            })

    sweep_df = pd.DataFrame(sweep_rows)
    export_to_csv(sweep_df, os.path.join(DATA_DIR, "alpha_sweep_multiseed.csv"))

    # Aggregated alpha sweep (backward compat)
    agg_sweep = sweep_df.groupby("alpha").agg(
        meritocracy_ratio=("meritocracy_ratio", "mean"),
        gini_engagement=("gini_engagement", "mean"),
        quality_partial_r2=("quality_partial_r2", "mean"),
        visibility_partial_r2=("visibility_partial_r2", "mean"),
    ).reset_index()
    agg_sweep["config_name"] = agg_sweep["alpha"].apply(lambda a: f"alpha_{a:.1f}")
    export_to_csv(agg_sweep, os.path.join(DATA_DIR, "alpha_sweep.csv"))

    # 5b: Quality definitions with multi-seed
    print("\n--- 5b: Quality Definitions (multi-seed) ---")
    quality_rows = []
    for name, seed_dfs in all_sim_data.items():
        for seed, df in seed_dfs.items():
            final_t = df["timestep"].max()
            q_results = compute_meritocracy_by_quality_definition(df, final_t)
            for q_name, metrics in q_results.items():
                quality_rows.append({
                    "config": name,
                    "quality_definition": q_name,
                    "seed": seed,
                    "meritocracy_ratio": metrics["meritocracy_ratio"],
                    "quality_engagement_corr": metrics["quality_engagement_corr"],
                    "visibility_engagement_corr": metrics["visibility_engagement_corr"],
                })

    quality_df = pd.DataFrame(quality_rows)
    export_to_csv(quality_df, os.path.join(DATA_DIR, "quality_definitions_multiseed.csv"))
    # Backward compat single-seed
    single = quality_df[quality_df["seed"] == seeds[0]].drop(columns=["seed"])
    export_to_csv(single, os.path.join(DATA_DIR, "quality_definitions.csv"))

    # 5c: Interventions with multi-seed + significance testing
    print("\n--- 5c: Interventions (multi-seed) ---")
    config = SimulationConfig.from_yaml("config/presets/history_dominated.yaml")
    config.validate()

    intervention_specs = {
        "baseline": (SimulationEngine, {}),
        "exploration_bonus": (ExplorationBonusEngine, {"epsilon": 0.15}),
        "visibility_floor": (VisibilityFloorEngine, {"min_impressions": 50}),
        "history_dampening": (HistoryDampeningEngine, {"max_history": None, "alpha_min": 0.1}),
        "gini_constraint": (GiniConstraintEngine, {"max_gini": 0.05}),
    }

    intervention_seed_results = {}  # {intervention_name: {seed: df}}
    for int_name, (engine_cls, kwargs) in intervention_specs.items():
        print(f"  {int_name}...")
        intervention_seed_results[int_name] = run_multi_seed(
            config, seeds=seeds, engine_class=engine_cls,
            engine_kwargs=kwargs, verbose=False,
        )

    # Compute metrics per intervention per seed
    intervention_rows = []
    intervention_mr_per_seed = {}  # for significance testing

    for int_name, seed_dfs in intervention_seed_results.items():
        mrs = []
        for seed, df in seed_dfs.items():
            sub = df[df["timestep"] == 99]
            mr = compute_meritocracy_ratio(df, 99)
            gini = gini_coefficient(sub["engagement_received"].values)
            total_eng = sub["engagement_received"].sum()
            mrs.append(mr)
            intervention_rows.append({
                "intervention": int_name,
                "seed": seed,
                "meritocracy_ratio": mr,
                "gini_engagement": gini,
                "total_engagement": total_eng,
            })
        intervention_mr_per_seed[int_name] = np.array(mrs)

    intervention_df = pd.DataFrame(intervention_rows)
    export_to_csv(intervention_df, os.path.join(DATA_DIR, "intervention_multiseed.csv"))

    # Significance tests vs baseline
    baseline_mrs = intervention_mr_per_seed["baseline"]
    sig_rows = []
    for int_name, mrs in intervention_mr_per_seed.items():
        if int_name == "baseline":
            p_val = 1.0
        else:
            p_val = paired_permutation_test(mrs, baseline_mrs)

        mean_mr = np.mean(mrs)
        mean_baseline = np.mean(baseline_mrs)
        delta_pct = (mean_mr - mean_baseline) / mean_baseline * 100

        sig_rows.append({
            "intervention": int_name,
            "mr_mean": mean_mr,
            "mr_std": np.std(mrs, ddof=1),
            "mr_delta_pct": delta_pct,
            "p_value": p_val,
            "significance": significance_stars(p_val),
        })
        print(f"  {int_name}: MR={mean_mr:.4f} (delta={delta_pct:+.1f}%, p={p_val:.4f} {significance_stars(p_val)})")

    sig_df = pd.DataFrame(sig_rows)
    export_to_csv(sig_df, os.path.join(DATA_DIR, "intervention_significance.csv"))

    # Backward-compat aggregated comparison
    agg_int = intervention_df.groupby("intervention").agg(
        meritocracy_ratio=("meritocracy_ratio", "mean"),
        gini_engagement=("gini_engagement", "mean"),
        total_engagement=("total_engagement", "mean"),
    ).reset_index()
    # Add pct change columns
    bl = agg_int[agg_int["intervention"] == "baseline"].iloc[0]
    for col in ["meritocracy_ratio", "gini_engagement", "total_engagement"]:
        agg_int[f"{col}_pct_change"] = (agg_int[col] - bl[col]) / abs(bl[col]) * 100
    # Add quality_engagement_corr placeholder
    agg_int["quality_engagement_corr"] = 0.0
    agg_int["gini_visibility"] = 0.0
    agg_int["mean_engagement"] = agg_int["total_engagement"] / 1000
    export_to_csv(agg_int, os.path.join(DATA_DIR, "intervention_comparison.csv"))

    return intervention_seed_results, sweep_df


# ---------------------------------------------------------------
# Phase 5b: Sensitivity analysis
# ---------------------------------------------------------------

def run_phase5b_sensitivity():
    """Run 2D sweep and parameter robustness analysis."""
    print("\n" + "=" * 60)
    print("PHASE 5b: SENSITIVITY ANALYSIS")
    print("=" * 60)

    # 2D alpha x gamma sweep (5 seeds, 50 timesteps)
    print("\n--- 2D Alpha x Gamma Sweep ---")
    sensitivity_2d = run_2d_alpha_gamma_sweep(
        seeds=list(range(42, 47)),
        n_timesteps=50,
        verbose=True,
    )
    export_to_csv(sensitivity_2d, os.path.join(DATA_DIR, "sensitivity_2d.csv"))
    print(f"  Saved {len(sensitivity_2d)} rows to sensitivity_2d.csv")

    # Parameter robustness
    print("\n--- Parameter Robustness ---")
    robustness = run_parameter_robustness(
        seeds=list(range(42, 47)),
        n_timesteps=50,
        verbose=True,
    )
    export_to_csv(robustness, os.path.join(DATA_DIR, "sensitivity_params.csv"))
    print(f"  Saved {len(robustness)} rows to sensitivity_params.csv")


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def main():
    quick, seeds = parse_args()
    total_start = time.time()

    print("=" * 60)
    print(f"FULL PIPELINE: Multi-Seed ({len(seeds)} seeds)")
    print("=" * 60)

    if not quick:
        # Phase 3: Replication
        all_sim_data, all_metrics = run_phase3_replication(seeds)

        # Phase 4: Causal analysis
        run_phase4_causal(all_sim_data, seeds)

        # Phase 5: Experiments
        run_phase5_experiments(all_sim_data, seeds)

        # Phase 5b: Sensitivity
        run_phase5b_sensitivity()
    else:
        print("\n  --quick mode: skipping Phases 3-5b (using cached data)")

    # Phase 6: Figures & tables
    print("\n>>> Phase 6: Paper Figures & Tables")
    print("-" * 40)
    import generate_paper_figures
    generate_paper_figures.main()

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"ALL PHASES COMPLETE")
    print(f"Total time: {total_elapsed:.0f}s ({total_elapsed/60:.1f} min)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
