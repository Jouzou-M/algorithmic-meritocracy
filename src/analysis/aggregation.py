"""Multi-seed aggregation and statistical testing utilities.

Provides functions to aggregate simulation results across multiple
random seeds, compute confidence intervals, and run significance tests.

This module is the foundation for publication-ready statistical reporting:
- All metrics become mean +/- 95% CI instead of point estimates
- Intervention comparisons get paired permutation test p-values
- Time series get confidence bands for plotting
"""

from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# Default seeds for multi-seed experiments
DEFAULT_SEEDS = list(range(42, 62))  # 20 seeds: 42, 43, ..., 61


def aggregate_time_series(
    seed_dfs: Dict[int, pd.DataFrame],
    value_columns: List[str],
    ci_level: float = 0.95,
) -> pd.DataFrame:
    """Aggregate time-series DataFrames across seeds.

    Each seed_df must have a 'timestep' column plus the value columns.
    Returns a DataFrame with mean, CI bounds, and std for each value column.

    Args:
        seed_dfs: Mapping seed -> DataFrame with 'timestep' + value columns.
        value_columns: Which columns to aggregate.
        ci_level: Confidence level (default 0.95 for 95% CI).

    Returns:
        DataFrame with columns: timestep, {col}_mean, {col}_ci_lo,
        {col}_ci_hi, {col}_std for each column in value_columns.
    """
    if not seed_dfs:
        return pd.DataFrame()

    # Stack all seed results with a seed column
    frames = []
    for seed, df in seed_dfs.items():
        d = df.copy()
        d["_seed"] = seed
        frames.append(d)
    combined = pd.concat(frames, ignore_index=True)

    n_seeds = len(seed_dfs)
    alpha = 1 - ci_level
    t_crit = sp_stats.t.ppf(1 - alpha / 2, df=max(1, n_seeds - 1))

    # Group by timestep, compute stats
    grouped = combined.groupby("timestep")
    rows = []
    for timestep, group in grouped:
        row = {"timestep": timestep}
        for col in value_columns:
            if col not in group.columns:
                continue
            values = group[col].dropna().values
            if len(values) == 0:
                continue
            mean = np.mean(values)
            std = np.std(values, ddof=1) if len(values) > 1 else 0.0
            sem = std / np.sqrt(len(values)) if len(values) > 1 else 0.0
            ci_half = t_crit * sem

            row[f"{col}_mean"] = mean
            row[f"{col}_ci_lo"] = mean - ci_half
            row[f"{col}_ci_hi"] = mean + ci_half
            row[f"{col}_std"] = std
        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_scalars(
    seed_values: Dict[int, Dict[str, float]],
    ci_level: float = 0.95,
) -> Dict[str, Dict[str, float]]:
    """Aggregate scalar metrics across seeds.

    Args:
        seed_values: Mapping seed -> {metric_name: value}.
        ci_level: Confidence level.

    Returns:
        Dict mapping metric_name -> {mean, ci_lo, ci_hi, std, n}.
    """
    if not seed_values:
        return {}

    # Collect all metric names
    all_metrics = set()
    for v in seed_values.values():
        all_metrics.update(v.keys())

    n_seeds = len(seed_values)
    alpha = 1 - ci_level
    t_crit = sp_stats.t.ppf(1 - alpha / 2, df=max(1, n_seeds - 1))

    result = {}
    for metric in all_metrics:
        values = [
            v[metric] for v in seed_values.values()
            if metric in v and not np.isnan(v[metric])
        ]
        if not values:
            continue
        arr = np.array(values)
        mean = np.mean(arr)
        std = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
        sem = std / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
        ci_half = t_crit * sem

        result[metric] = {
            "mean": mean,
            "ci_lo": mean - ci_half,
            "ci_hi": mean + ci_half,
            "std": std,
            "n": len(arr),
        }

    return result


def format_mean_ci(
    mean: float,
    ci_lo: float,
    ci_hi: float,
    decimals: int = 3,
) -> str:
    """Format as 'mean [ci_lo, ci_hi]' for paper text."""
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(mean)} [{fmt.format(ci_lo)}, {fmt.format(ci_hi)}]"


def format_mean_pm(
    mean: float,
    ci_lo: float,
    ci_hi: float,
    decimals: int = 3,
) -> str:
    """Format as 'mean +/- half_width' for LaTeX tables."""
    half_width = (ci_hi - ci_lo) / 2
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(mean)} $\\pm$ {fmt.format(half_width)}"


def paired_permutation_test(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_permutations: int = 10000,
    rng_seed: int = 42,
) -> float:
    """Two-sided paired permutation test.

    Tests whether the mean difference between paired observations
    (values_a[i] - values_b[i]) is significantly different from zero.

    Used for: "Is intervention X significantly different from baseline?"
    where values_a = baseline MR per seed, values_b = intervention MR per seed.

    Args:
        values_a: Metric values for condition A across seeds.
        values_b: Metric values for condition B across seeds.
        n_permutations: Number of permutations.
        rng_seed: Random seed for reproducibility.

    Returns:
        Two-sided p-value.
    """
    assert len(values_a) == len(values_b), "Arrays must be same length"
    n = len(values_a)
    if n == 0:
        return 1.0

    diffs = values_a - values_b
    observed_stat = np.abs(np.mean(diffs))

    rng = np.random.default_rng(rng_seed)
    count_extreme = 0

    for _ in range(n_permutations):
        # Randomly flip signs of differences
        signs = rng.choice([-1, 1], size=n)
        perm_stat = np.abs(np.mean(diffs * signs))
        if perm_stat >= observed_stat:
            count_extreme += 1

    return (count_extreme + 1) / (n_permutations + 1)


def significance_stars(p_value: float) -> str:
    """Convert p-value to significance stars for figures."""
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return "n.s."


def run_multi_seed(
    base_config,
    seeds: Optional[List[int]] = None,
    engine_class=None,
    engine_kwargs: Optional[dict] = None,
    verbose: bool = True,
) -> Dict[int, pd.DataFrame]:
    """Run simulation with multiple seeds, return {seed: DataFrame}.

    Args:
        base_config: SimulationConfig to use as base.
        seeds: List of random seeds. Defaults to DEFAULT_SEEDS.
        engine_class: Engine class to use. Defaults to SimulationEngine.
        engine_kwargs: Extra kwargs passed to engine constructor.
        verbose: Print progress.

    Returns:
        Dict mapping seed -> simulation DataFrame.
    """
    import copy
    from src.engine.simulation import SimulationEngine

    if seeds is None:
        seeds = DEFAULT_SEEDS
    if engine_class is None:
        engine_class = SimulationEngine
    if engine_kwargs is None:
        engine_kwargs = {}

    results = {}
    for i, seed in enumerate(seeds):
        if verbose:
            print(f"    Seed {seed} ({i+1}/{len(seeds)})...", end=" ", flush=True)

        cfg = copy.deepcopy(base_config)
        cfg.random_seed = seed

        engine = engine_class(cfg, **engine_kwargs)
        collector = engine.run()
        results[seed] = collector.to_dataframe()

        if verbose:
            print("done")

    return results
