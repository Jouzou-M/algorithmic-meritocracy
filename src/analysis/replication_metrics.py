"""Replication baseline metrics from Mansoury et al. (CIKM 2020).

This module computes the metrics needed to replicate the key findings:
1. Popularity bias amplifies over feedback iterations
2. Aggregate diversity declines
3. Engagement inequality (Gini coefficient) increases

These metrics validate the simulation framework before applying
the novel causal decomposition in Phase 4.

Reference: Mansoury et al., "Feedback Loop and Bias Amplification
in Recommender Systems" (CIKM 2020).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# ---------------------------------------------------------------
# Core metric functions (operate on a single timestep)
# ---------------------------------------------------------------

def gini_coefficient(values: np.ndarray) -> float:
    """Compute the Gini coefficient of a distribution.

    The Gini coefficient measures inequality:
    - 0.0 = perfect equality (everyone gets the same)
    - 1.0 = perfect inequality (one entity gets everything)

    In our context, we compute Gini over visibility or engagement
    distributions to measure how unequally the algorithm distributes
    attention across creators.

    Mansoury et al. showed Gini increases over feedback iterations,
    meaning the algorithm concentrates attention on fewer creators.

    Args:
        values: Array of non-negative values (e.g., engagement counts).

    Returns:
        Gini coefficient in [0, 1].
    """
    values = np.array(values, dtype=float)
    if len(values) == 0 or np.sum(values) == 0:
        return 0.0
    values = np.sort(values)
    n = len(values)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * values) / (n * np.sum(values))) - (n + 1) / n


def average_recommendation_popularity(
    df_timestep: pd.DataFrame,
) -> float:
    """Average popularity of recommended content at a timestep.

    "Popularity" is defined as the creator's cumulative past engagement.
    This metric tracks whether the algorithm increasingly recommends
    already-popular creators over time.

    Mansoury et al. showed this metric increases over feedback iterations,
    confirming that popularity bias amplifies.

    Args:
        df_timestep: DataFrame filtered to a single timestep.

    Returns:
        Mean creator_history_score weighted by visibility_allocated.
        Higher = the algorithm is favouring more popular creators.
    """
    vis = df_timestep["visibility_allocated"].values
    hist = df_timestep["creator_history_score"].values
    total_vis = vis.sum()
    if total_vis == 0:
        return 0.0
    # Weighted average: how popular are the creators being shown?
    return np.sum(vis * hist) / total_vis


def aggregate_diversity(
    df_timestep: pd.DataFrame,
    threshold_percentile: float = 50.0,
) -> float:
    """Aggregate diversity: fraction of creators receiving meaningful visibility.

    Measures how many unique creators get visibility above a threshold.
    Declining aggregate diversity means the algorithm is concentrating
    attention on fewer creators, reducing the platform's content diversity.

    Mansoury et al. showed aggregate diversity declines over iterations.

    Args:
        df_timestep: DataFrame filtered to a single timestep.
        threshold_percentile: Percentile of visibility below which a
            creator is considered "not meaningfully visible." Default 50
            means creators below the median visibility don't count.

    Returns:
        Fraction of creators above the threshold (0 to 1).
    """
    vis = df_timestep["visibility_allocated"].values
    threshold = np.percentile(vis, threshold_percentile)
    n_above = np.sum(vis > threshold)
    return n_above / len(vis) if len(vis) > 0 else 0.0


def engagement_concentration(
    df_timestep: pd.DataFrame,
    top_fraction: float = 0.01,
) -> float:
    """Share of total engagement captured by the top X% of creators.

    Measures winner-take-all dynamics. If the top 1% of creators capture
    an increasing share of engagement over time, the platform is becoming
    more concentrated.

    This connects to Strauss et al. (2025) findings that creator earnings
    follow a power law with increasing concentration.

    Args:
        df_timestep: DataFrame filtered to a single timestep.
        top_fraction: Fraction defining "top creators." Default 0.01 = top 1%.

    Returns:
        Fraction of total engagement captured by top creators (0 to 1).
    """
    eng = df_timestep["engagement_received"].values
    total = eng.sum()
    if total == 0:
        return 0.0
    n_top = max(1, int(np.ceil(len(eng) * top_fraction)))
    top_eng = np.sort(eng)[-n_top:]
    return top_eng.sum() / total


def visibility_concentration(
    df_timestep: pd.DataFrame,
    top_fraction: float = 0.01,
) -> float:
    """Share of total visibility captured by the top X% of creators.

    Similar to engagement_concentration but for visibility (impressions).

    Args:
        df_timestep: DataFrame filtered to a single timestep.
        top_fraction: Fraction defining "top creators."

    Returns:
        Fraction of total visibility captured by top creators.
    """
    vis = df_timestep["visibility_allocated"].values
    total = vis.sum()
    if total == 0:
        return 0.0
    n_top = max(1, int(np.ceil(len(vis) * top_fraction)))
    top_vis = np.sort(vis)[-n_top:]
    return top_vis.sum() / total


def fit_power_law_exponent(values: np.ndarray) -> Tuple[float, float]:
    """Fit a power law exponent to a distribution using MLE.

    Uses the Hill estimator (MLE for Pareto tail exponent).
    Strauss et al. found alpha ≈ 2 for Instagram creator earnings.

    Args:
        values: Positive values to fit (e.g., engagement or followers).

    Returns:
        Tuple of (alpha_estimate, standard_error).
    """
    values = np.array(values, dtype=float)
    values = values[values > 0]
    if len(values) < 10:
        return (0.0, 0.0)

    # Hill estimator: alpha = n / sum(log(x / x_min))
    x_min = np.min(values)
    n = len(values)
    alpha = n / np.sum(np.log(values / x_min))
    se = alpha / np.sqrt(n)  # Approximate standard error
    return (alpha, se)


# ---------------------------------------------------------------
# Time-series computation (run metric across all timesteps)
# ---------------------------------------------------------------

def compute_metrics_over_time(
    df: pd.DataFrame,
    timesteps: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Compute all replication metrics at each timestep.

    This is the main function for Phase 3 replication. It produces a
    DataFrame with one row per timestep and columns for each metric.

    Args:
        df: Full simulation DataFrame (all timesteps).
        timesteps: Which timesteps to compute. If None, uses all unique
            timesteps in the data.

    Returns:
        DataFrame with columns:
            timestep, gini_engagement, gini_visibility, avg_popularity,
            aggregate_diversity, engagement_concentration_top1pct,
            visibility_concentration_top1pct, engagement_concentration_top10pct,
            quality_engagement_corr, visibility_engagement_corr,
            meritocracy_ratio
    """
    if timesteps is None:
        timesteps = sorted(df["timestep"].unique())

    rows = []
    for t in timesteps:
        sub = df[df["timestep"] == t]

        eng = sub["engagement_received"].values
        vis = sub["visibility_allocated"].values
        quality = sub["content_quality"].values

        # Gini coefficients
        gini_eng = gini_coefficient(eng)
        gini_vis = gini_coefficient(vis)

        # Average recommendation popularity
        avg_pop = average_recommendation_popularity(sub)

        # Aggregate diversity
        agg_div = aggregate_diversity(sub)

        # Concentration
        eng_conc_1 = engagement_concentration(sub, top_fraction=0.01)
        vis_conc_1 = visibility_concentration(sub, top_fraction=0.01)
        eng_conc_10 = engagement_concentration(sub, top_fraction=0.10)

        # Correlations
        corr_qe = np.corrcoef(quality, eng)[0, 1] if len(quality) > 1 else 0.0
        corr_ve = np.corrcoef(vis, eng)[0, 1] if len(vis) > 1 else 0.0

        # Meritocracy ratio
        if abs(corr_qe) + abs(corr_ve) > 0:
            mr = abs(corr_qe) / (abs(corr_qe) + abs(corr_ve))
        else:
            mr = 0.5

        rows.append({
            "timestep": t,
            "gini_engagement": gini_eng,
            "gini_visibility": gini_vis,
            "avg_popularity": avg_pop,
            "aggregate_diversity": agg_div,
            "engagement_concentration_top1pct": eng_conc_1,
            "visibility_concentration_top1pct": vis_conc_1,
            "engagement_concentration_top10pct": eng_conc_10,
            "quality_engagement_corr": corr_qe,
            "visibility_engagement_corr": corr_ve,
            "meritocracy_ratio": mr,
        })

    return pd.DataFrame(rows)
