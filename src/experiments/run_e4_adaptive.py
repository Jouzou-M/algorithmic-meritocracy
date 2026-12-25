"""Experiment 4: Adaptive/Dynamic User Behavior.

Runs the AdaptiveUserEngine across multiple configurations to study how
user satisfaction-driven weight adaptation affects system meritocracy.

Configurations (updated with naive vs realistic comparison):
    4A-naive: Original model (no fixes), default start, lr=0.05 -- for comparison
    4A-realistic: All 3 fixes, default start, lr=0.05
    4B-realistic: All 3 fixes, random start, lr=0.05
    4C-lr-sweep: All 3 fixes, lr in [0.01, 0.02, 0.05, 0.10, 0.20]
    4D-comparison: Naive vs realistic vs static-best (bimodal), head-to-head

Seeds: 20 (42-61)
Timesteps: 200

Outputs:
    experiment_4_system_metrics.csv: system-level metrics at every 10th timestep
    experiment_4_weight_history.csv: weight distribution stats every timestep
    experiment_4_convergence.csv: convergence diagnostics per config
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import SimulationConfig
from src.engine.user_control import UserControlEngine
from src.experiments.adaptive_users import AdaptiveUserEngine
from src.experiments.weight_distributions import (
    DISTRIBUTIONS,
    platform_default,
    uniform_random,
    quality_biased,
    bimodal,
)
from src.analysis.user_control_metrics import compute_user_control_metrics
from src.analysis.ground_truth import compute_meritocracy_ratio


# ---------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------
DEFAULT_SEEDS = list(range(42, 52))  # 10 seeds (faster; use 42-61 for full)
DEFAULT_N_TIMESTEPS = 200
EVAL_INTERVAL = 10  # compute system metrics every 10 timesteps

# Learning rates for sweep (Config C)
LR_SWEEP_VALUES = [0.01, 0.05, 0.20]


# ---------------------------------------------------------------
# Single run helper
# ---------------------------------------------------------------

def run_adaptive_single(
    config_name: str,
    seed: int,
    n_timesteps: int = DEFAULT_N_TIMESTEPS,
    learning_rate: float = 0.05,
    weight_generator=None,
    is_baseline: bool = False,
    realistic: bool = False,
) -> Tuple[List[dict], List[dict]]:
    """Run a single adaptive (or baseline) configuration.

    Args:
        config_name: Label for this configuration.
        seed: Random seed.
        n_timesteps: Total timesteps.
        learning_rate: Adaptation learning rate.
        weight_generator: Function (n_users, rng) -> (alpha, beta, gamma).
        is_baseline: If True, run static UserControlEngine (no adaptation).
        realistic: If True, enable multi-dimensional satisfaction + exposure
            decay + subjective quality.

    Returns:
        Tuple of (system_metrics_rows, weight_history_rows).
    """
    if weight_generator is None:
        weight_generator = platform_default

    sim_config = SimulationConfig(
        random_seed=seed,
        n_timesteps=n_timesteps,
        experiment_name=f"e4_{config_name}_s{seed}",
    )

    if is_baseline:
        engine = UserControlEngine(
            sim_config,
            user_weight_generator=weight_generator,
            realistic=realistic,
        )
        collector = engine.run()
        weight_history = []
    else:
        engine = AdaptiveUserEngine(
            sim_config,
            user_weight_generator=weight_generator,
            learning_rate=learning_rate,
            realistic=realistic,
        )
        collector = engine.run()
        weight_history = engine.weight_history

    df = collector.to_dataframe()

    # ---- Compute system metrics at eval timesteps ----
    eval_timesteps = list(range(0, n_timesteps, EVAL_INTERVAL))
    if (n_timesteps - 1) not in eval_timesteps:
        eval_timesteps.append(n_timesteps - 1)

    system_rows = []
    for t in eval_timesteps:
        metrics = compute_user_control_metrics(df, t)
        mr = compute_meritocracy_ratio(df, t)
        row = {
            "config": config_name,
            "seed": seed,
            "timestep": t,
            "learning_rate": learning_rate if not is_baseline else 0.0,
            "meritocracy_ratio": mr,
        }
        row.update(metrics)
        system_rows.append(row)

    # ---- Format weight history ----
    wh_rows = []
    for snap in weight_history:
        snap_row = dict(snap)
        snap_row["config"] = config_name
        snap_row["seed"] = seed
        snap_row["learning_rate"] = learning_rate
        wh_rows.append(snap_row)

    return system_rows, wh_rows


# ---------------------------------------------------------------
# Convergence diagnostics
# ---------------------------------------------------------------

def compute_convergence(weight_history_df: pd.DataFrame) -> pd.DataFrame:
    """Determine when/if the weight distribution converged for each config.

    Convergence criterion: |d(alpha_mean)/dt| < 0.001 for 20 consecutive
    timesteps. Computed on the seed-averaged alpha_mean trajectory.
    """
    rows = []

    for config_name, group in weight_history_df.groupby("config"):
        avg = group.groupby("timestep").agg(
            alpha_mean=("alpha_mean", "mean"),
            gamma_mean=("gamma_mean", "mean"),
            alpha_std=("alpha_std", "mean"),
        ).reset_index().sort_values("timestep")

        alpha_ts = avg["alpha_mean"].values
        timesteps = avg["timestep"].values

        if len(alpha_ts) < 2:
            rows.append({
                "config": config_name,
                "converged": False,
                "convergence_timestep": -1,
                "final_alpha_mean": float(alpha_ts[-1]) if len(alpha_ts) > 0 else np.nan,
                "final_gamma_mean": float(avg["gamma_mean"].values[-1]) if len(avg) > 0 else np.nan,
                "final_alpha_std": float(avg["alpha_std"].values[-1]) if len(avg) > 0 else np.nan,
                "stability": np.nan,
                "learning_rate": group["learning_rate"].iloc[0] if "learning_rate" in group.columns else np.nan,
            })
            continue

        d_alpha = np.abs(np.diff(alpha_ts))

        converged = False
        convergence_t = -1
        window = 20

        for i in range(len(d_alpha) - window + 1):
            if np.all(d_alpha[i:i + window] < 0.001):
                converged = True
                convergence_t = int(timesteps[i])
                break

        last_50 = alpha_ts[-50:] if len(alpha_ts) >= 50 else alpha_ts
        stability = float(np.std(last_50))

        rows.append({
            "config": config_name,
            "converged": converged,
            "convergence_timestep": convergence_t,
            "final_alpha_mean": float(alpha_ts[-1]),
            "final_gamma_mean": float(avg["gamma_mean"].values[-1]),
            "final_alpha_std": float(avg["alpha_std"].values[-1]),
            "stability": stability,
            "learning_rate": group["learning_rate"].iloc[0] if "learning_rate" in group.columns else np.nan,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------

def run_experiment_4(
    seeds: Optional[List[int]] = None,
    n_timesteps: int = DEFAULT_N_TIMESTEPS,
    output_dir: str = "output/data",
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the full Experiment 4: Adaptive User Behavior.

    Updated configuration groups:
        A_naive: Original model, default start, lr=0.05 (homogenisation)
        A_realistic: All 3 fixes, default start, lr=0.05
        B_realistic: All 3 fixes, random start, lr=0.05
        C_lr_*: LR sweep with realistic model
        D_baseline_default: Static (no adaptation), platform default
        D_baseline_bimodal: Static (no adaptation), bimodal distribution

    Returns:
        Tuple of (system_metrics_df, weight_history_df, convergence_df).
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS

    all_system_rows = []
    all_wh_rows = []

    # Build run list: (config_name, seed, lr, weight_gen, is_baseline, realistic)
    run_list = []

    # Config A-naive: original model, default start, lr=0.05
    for seed in seeds:
        run_list.append(("A_naive", seed, 0.05, platform_default, False, False))

    # Config A-realistic: all 3 fixes, default start, lr=0.05
    for seed in seeds:
        run_list.append(("A_realistic", seed, 0.05, platform_default, False, True))

    # Config B-realistic: all 3 fixes, random start, lr=0.05
    for seed in seeds:
        run_list.append(("B_realistic", seed, 0.05, uniform_random, False, True))

    # Config C: LR sweep with realistic model
    for lr in LR_SWEEP_VALUES:
        for seed in seeds:
            run_list.append((f"C_lr_{lr:.2f}", seed, lr, platform_default, False, True))

    # Config D: baselines (no adaptation)
    for seed in seeds:
        run_list.append(("D_baseline_default", seed, 0.0, platform_default, True, False))
    for seed in seeds:
        run_list.append(("D_baseline_bimodal", seed, 0.0, bimodal, True, False))

    total_runs = len(run_list)

    if verbose:
        print("=" * 60)
        print("EXPERIMENT 4: ADAPTIVE / DYNAMIC USER BEHAVIOR")
        print("=" * 60)
        print(f"Total runs: {total_runs}")
        print(f"Seeds: {seeds[0]}-{seeds[-1]} ({len(seeds)} seeds)")
        print(f"Timesteps per run: {n_timesteps}")
        print(f"Configs: A_naive, A_realistic, B_realistic, "
              f"C (LR sweep x{len(LR_SWEEP_VALUES)}), D (2 baselines)")
        print()

    start_time = time.time()
    run_count = 0

    for config_name, seed, lr, weight_gen, is_baseline, realistic in run_list:
        run_count += 1
        if verbose and (run_count % 20 == 1 or run_count == total_runs):
            elapsed = time.time() - start_time
            rate = run_count / elapsed if elapsed > 0 else 0
            eta = (total_runs - run_count) / rate if rate > 0 else 0
            print(f"  Run {run_count}/{total_runs}: {config_name} seed={seed} "
                  f"[{elapsed:.0f}s elapsed, ETA {eta:.0f}s]")

        sys_rows, wh_rows = run_adaptive_single(
            config_name=config_name,
            seed=seed,
            n_timesteps=n_timesteps,
            learning_rate=lr,
            weight_generator=weight_gen,
            is_baseline=is_baseline,
            realistic=realistic,
        )
        all_system_rows.extend(sys_rows)
        all_wh_rows.extend(wh_rows)

    # ---- Build DataFrames ----
    system_df = pd.DataFrame(all_system_rows)
    wh_df = pd.DataFrame(all_wh_rows) if all_wh_rows else pd.DataFrame()

    # ---- Convergence diagnostics ----
    convergence_df = pd.DataFrame()
    if len(wh_df) > 0:
        convergence_df = compute_convergence(wh_df)

    # ---- Save CSVs ----
    os.makedirs(output_dir, exist_ok=True)

    sys_path = os.path.join(output_dir, "experiment_4_system_metrics.csv")
    system_df.to_csv(sys_path, index=False)

    if len(wh_df) > 0:
        wh_path = os.path.join(output_dir, "experiment_4_weight_history.csv")
        wh_df.to_csv(wh_path, index=False)

    if len(convergence_df) > 0:
        conv_path = os.path.join(output_dir, "experiment_4_convergence.csv")
        convergence_df.to_csv(conv_path, index=False)

    if verbose:
        elapsed = time.time() - start_time
        print(f"\nExperiment 4 complete in {elapsed:.1f}s")
        print(f"  System metrics: {sys_path} ({len(system_df)} rows)")
        if len(wh_df) > 0:
            print(f"  Weight history: {wh_path} ({len(wh_df)} rows)")
        if len(convergence_df) > 0:
            print(f"  Convergence: {conv_path}")

    return system_df, wh_df, convergence_df


# ---------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("EXPERIMENT 4: ADAPTIVE USER BEHAVIOR (NAIVE + REALISTIC)")
    print("=" * 60)

    start = time.time()

    system_df, wh_df, convergence_df = run_experiment_4(
        seeds=DEFAULT_SEEDS,
        n_timesteps=DEFAULT_N_TIMESTEPS,
    )

    # ---- Print convergence summary ----
    print("\n" + "=" * 60)
    print("CONVERGENCE DIAGNOSTICS")
    print("=" * 60)
    if len(convergence_df) > 0:
        print(convergence_df.to_string(index=False))
    else:
        print("No convergence data (no adaptive runs)")

    # ---- Print final metrics comparison ----
    print("\n" + "=" * 60)
    print("FINAL METRICS (last timestep, mean across seeds)")
    print("=" * 60)

    max_t = system_df["timestep"].max()
    final = system_df[system_df["timestep"] == max_t]
    summary = final.groupby("config").agg(
        spearman_rho=("spearman_rho", "mean"),
        meritocracy_ratio=("meritocracy_ratio", "mean"),
        gini_engagement=("gini_engagement", "mean"),
        total_engagement=("total_engagement", "mean"),
        effective_catalog_size=("effective_catalog_size", "mean"),
    ).round(4)
    print(summary.to_string())

    elapsed = time.time() - start
    print(f"\nTotal time: {elapsed:.1f}s")
    print("=" * 60)
