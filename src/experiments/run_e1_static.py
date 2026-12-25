"""Experiment 1: Static Weight Distributions + Pareto Frontier.

Runs all 7 user-control weight distributions across multiple seeds to
measure how different population-level algorithm preferences affect
quality-alignment, engagement, and diversity metrics.

The key question: can user control over algorithm weights improve
quality-alignment (Spearman rho, NDCG) without destroying engagement?
The Pareto frontier reveals which distributions achieve the best
trade-offs across these competing objectives.

Each run:
1. Creates a SimulationConfig with a given seed
2. Creates a UserControlEngine with one of the 7 distributions
3. Runs for 100 timesteps (one feedback-loop iteration each)
4. Computes metrics at eval timesteps [0, 10, 25, 50, 75, 99]

Produces:
- experiment_1_static_distributions.csv (all raw results)
- experiment_1_aggregated.csv (mean/std/CI by distribution at t=99)
"""

import copy
import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.config import SimulationConfig
from src.engine.user_control import UserControlEngine
from src.experiments.weight_distributions import DISTRIBUTIONS
from src.analysis.user_control_metrics import compute_user_control_metrics
from src.analysis.ground_truth import compute_meritocracy_ratio


# Default evaluation timesteps
EVAL_TIMESTEPS = [0, 10, 25, 50, 75, 99]

# Default seeds (matching project convention)
DEFAULT_SEEDS = list(range(42, 62))  # 20 seeds


def run_single(
    dist_name: str,
    seed: int,
    n_timesteps: int = 100,
    eval_timesteps: Optional[List[int]] = None,
    config: Optional[SimulationConfig] = None,
) -> List[dict]:
    """Run a single (distribution, seed) configuration and compute metrics.

    Args:
        dist_name: Key into DISTRIBUTIONS dict.
        seed: Random seed for reproducibility.
        n_timesteps: Number of timesteps to simulate.
        eval_timesteps: Which timesteps to evaluate metrics at.
        config: Optional pre-built config. If None, uses default.

    Returns:
        List of dicts, one per eval timestep, with all metrics.
    """
    if eval_timesteps is None:
        eval_timesteps = EVAL_TIMESTEPS

    # Create config with this seed
    if config is None:
        config = SimulationConfig(
            random_seed=seed,
            n_timesteps=n_timesteps,
            experiment_name=f"e1_{dist_name}_s{seed}",
        )
    else:
        config = copy.deepcopy(config)
        config.random_seed = seed
        config.n_timesteps = n_timesteps
        config.experiment_name = f"e1_{dist_name}_s{seed}"

    # Get the weight generator
    weight_gen = DISTRIBUTIONS[dist_name]

    # Create and run the user-control engine
    engine = UserControlEngine(config, user_weight_generator=weight_gen)
    collector = engine.run()
    df = collector.to_dataframe()

    # Compute metrics at each eval timestep
    rows = []
    for t in eval_timesteps:
        if t >= n_timesteps:
            continue

        metrics = compute_user_control_metrics(df, t)
        mr = compute_meritocracy_ratio(df, t)

        row = {
            "distribution": dist_name,
            "seed": seed,
            "timestep": t,
            "meritocracy_ratio": mr,
        }
        row.update(metrics)
        rows.append(row)

    return rows


def run_experiment_1(
    seeds: Optional[List[int]] = None,
    n_timesteps: int = 100,
    output_dir: str = "output/data",
    verbose: bool = True,
    config: Optional[SimulationConfig] = None,
) -> pd.DataFrame:
    """Run all 7 distributions across multiple seeds.

    For each (distribution, seed):
      1. Create SimulationConfig with that seed
      2. Create UserControlEngine with that distribution
      3. Run simulation (100 timesteps)
      4. Compute metrics at eval_timesteps = [0, 10, 25, 50, 75, 99]
      5. Record results

    Args:
        seeds: Random seeds to use. Defaults to 42-61 (20 seeds).
        n_timesteps: Number of timesteps per run.
        output_dir: Directory for CSV output.
        verbose: Print progress.
        config: Optional base config. If None, uses default SimulationConfig.
            The seed and n_timesteps will be overridden per run.

    Returns:
        DataFrame with columns:
            distribution, seed, timestep, spearman_rho, ndcg_10, ndcg_50,
            ndcg_100, quality_recovery_10, quality_recovery_50,
            quality_recovery_100, effective_catalog_size, gini_engagement,
            gini_visibility, total_engagement, mean_engagement,
            meritocracy_ratio
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS

    dist_names = list(DISTRIBUTIONS.keys())
    total_runs = len(dist_names) * len(seeds)
    all_rows = []

    if verbose:
        print(f"Experiment 1: {len(dist_names)} distributions x {len(seeds)} seeds = {total_runs} runs")
        print(f"Distributions: {', '.join(dist_names)}")
        print(f"Seeds: {seeds[0]}-{seeds[-1]}")
        if config:
            print(f"Population: {config.population.n_creators} creators, {config.population.n_users} users")
        print(flush=True)

    start_time = time.time()
    run_count = 0

    for d_idx, dist_name in enumerate(dist_names):
        if verbose:
            print(f"[{d_idx+1}/{len(dist_names)}] Distribution: {dist_name}", flush=True)

        for s_idx, seed in enumerate(seeds):
            run_count += 1

            rows = run_single(dist_name, seed, n_timesteps, config=config)
            all_rows.extend(rows)

            if verbose and (s_idx % 5 == 0 or s_idx == len(seeds) - 1):
                final = [r for r in rows if r["timestep"] == n_timesteps - 1]
                if final:
                    rho = final[0]["spearman_rho"]
                    eng = final[0]["total_engagement"]
                    ecs = final[0]["effective_catalog_size"]
                    print(f"  s{seed} ({run_count}/{total_runs}): rho={rho:.3f} eng={eng} ecs={ecs:.1f}", flush=True)

        if verbose:
            elapsed = time.time() - start_time
            rate = run_count / elapsed
            remaining = (total_runs - run_count) / rate if rate > 0 else 0
            print(f"  [{dist_name}] done. Elapsed: {elapsed:.1f}s, ETA: {remaining:.0f}s\n", flush=True)

    results_df = pd.DataFrame(all_rows)

    # Save to CSV
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "experiment_1_static_distributions.csv")
    results_df.to_csv(csv_path, index=False)
    if verbose:
        print(f"Saved: {csv_path} ({len(results_df)} rows)")

    return results_df


def compute_pareto_front(points: np.ndarray) -> np.ndarray:
    """Find Pareto-optimal points (all objectives maximized).

    A point is Pareto-optimal if no other point is strictly better in
    all objectives. This implements the non-dominated sorting for the
    first front only.

    Args:
        points: Array of shape (n, d) where each row is a point in
            d-dimensional objective space. All objectives are maximized.

    Returns:
        Boolean mask of shape (n,) where True = Pareto-optimal.
    """
    n = points.shape[0]
    is_pareto = np.ones(n, dtype=bool)

    for i in range(n):
        if not is_pareto[i]:
            continue
        for j in range(n):
            if i == j or not is_pareto[j]:
                continue
            # Check if j dominates i (j >= i in all dims AND j > i in at least one)
            if np.all(points[j] >= points[i]) and np.any(points[j] > points[i]):
                is_pareto[i] = False
                break

    return is_pareto


def aggregate_experiment_1(
    results_df: pd.DataFrame,
    eval_timestep: int = 99,
    ci_level: float = 0.95,
) -> pd.DataFrame:
    """Aggregate results by distribution at a given timestep.

    Computes mean, std, CI lower, CI upper for each metric across seeds.

    Args:
        results_df: Full results from run_experiment_1.
        eval_timestep: Which timestep to aggregate at.
        ci_level: Confidence level for CI computation.

    Returns:
        DataFrame with one row per distribution and columns:
            distribution, {metric}_mean, {metric}_std, {metric}_ci_lo,
            {metric}_ci_hi for each metric.
    """
    # Filter to the target timestep
    sub = results_df[results_df["timestep"] == eval_timestep].copy()

    if len(sub) == 0:
        return pd.DataFrame()

    # Metric columns (everything except distribution, seed, timestep)
    metric_cols = [
        c for c in sub.columns
        if c not in ("distribution", "seed", "timestep")
    ]

    alpha = 1 - ci_level
    rows = []

    for dist_name, group in sub.groupby("distribution"):
        row = {"distribution": dist_name}
        n_seeds = len(group)
        t_crit = sp_stats.t.ppf(1 - alpha / 2, df=max(1, n_seeds - 1))

        for col in metric_cols:
            values = group[col].dropna().values
            if len(values) == 0:
                continue
            mean = np.mean(values)
            std = np.std(values, ddof=1) if len(values) > 1 else 0.0
            sem = std / np.sqrt(len(values)) if len(values) > 1 else 0.0
            ci_half = t_crit * sem

            row[f"{col}_mean"] = mean
            row[f"{col}_std"] = std
            row[f"{col}_ci_lo"] = mean - ci_half
            row[f"{col}_ci_hi"] = mean + ci_half

        rows.append(row)

    agg_df = pd.DataFrame(rows)

    return agg_df


if __name__ == "__main__":
    print("=" * 60)
    print("EXPERIMENT 1: STATIC DISTRIBUTIONS + PARETO FRONTIER")
    print("=" * 60)

    start = time.time()

    # Run full experiment
    results = run_experiment_1(seeds=DEFAULT_SEEDS, n_timesteps=100)

    # Aggregate at t=99
    agg = aggregate_experiment_1(results)
    agg.to_csv("output/data/experiment_1_aggregated.csv", index=False)

    # Print summary
    print("\n" + "=" * 60)
    print("EXPERIMENT 1 RESULTS (t=99, mean over 20 seeds)")
    print("=" * 60)
    summary_cols = [
        "distribution",
        "spearman_rho_mean",
        "ndcg_10_mean",
        "total_engagement_mean",
        "effective_catalog_size_mean",
        "meritocracy_ratio_mean",
    ]
    available = [c for c in summary_cols if c in agg.columns]
    print(agg[available].to_string(index=False))

    # Compute Pareto front
    pareto_metrics = ["spearman_rho_mean", "total_engagement_mean", "effective_catalog_size_mean"]
    pareto_points = agg[pareto_metrics].values
    is_pareto = compute_pareto_front(pareto_points)
    agg["is_pareto"] = is_pareto

    print("\nPareto-optimal distributions:")
    pareto_dists = agg[agg["is_pareto"]]["distribution"].tolist()
    for d in pareto_dists:
        print(f"  - {d}")

    non_pareto = agg[~agg["is_pareto"]]["distribution"].tolist()
    print(f"\nDominated distributions: {', '.join(non_pareto)}")

    elapsed = time.time() - start
    print(f"\nTotal time: {elapsed:.1f}s")
    print("=" * 60)
