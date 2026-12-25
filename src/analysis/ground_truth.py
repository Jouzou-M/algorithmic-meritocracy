"""Ground truth comparison analysis.

Because this is a simulation, we have access to the true quality of
each content item — something impossible in real-world data. This
lets us directly measure how well the platform's engagement rankings
reflect actual quality.

Key metrics:
- Meritocracy Ratio: quality_correlation / (quality_correlation + visibility_correlation)
- Rank divergence: Kendall's tau between quality ranking and engagement ranking
- Quality-engagement correlation over time (should degrade as feedback loop compounds)
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


def compute_meritocracy_ratio(df: pd.DataFrame, timestep: int) -> float:
    """Compute the Meritocracy Ratio at a given timestep.

    Meritocracy Ratio = |corr(quality, engagement)| /
                        (|corr(quality, engagement)| + |corr(visibility, engagement)|)

    A ratio near 1.0 means engagement is mostly quality-driven.
    A ratio near 0.0 means engagement is mostly visibility-driven.
    The hypothesis is that this ratio declines over time.

    Note: We use absolute correlations because the direction is always
    positive (better quality → more engagement, more visibility → more
    engagement). Using absolutes prevents sign issues.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to compute the ratio for.

    Returns:
        Meritocracy ratio in [0, 1].
    """
    sub = df[df["timestep"] == timestep]
    if len(sub) < 2:
        return 0.5

    corr_qe = abs(sub["content_quality"].corr(sub["engagement_received"]))
    corr_ve = abs(sub["visibility_allocated"].corr(sub["engagement_received"]))

    denom = corr_qe + corr_ve
    if denom == 0:
        return 0.5
    return corr_qe / denom


def compute_rank_divergence(df: pd.DataFrame, timestep: int) -> float:
    """Compute rank divergence between quality and engagement rankings.

    Uses Spearman rank correlation between:
    - Creators ranked by true_quality (their fixed inherent skill)
    - Creators ranked by total engagement at this timestep

    Spearman = 1.0: perfect agreement (pure meritocracy).
    Spearman = 0.0: no relationship (algorithm ignores quality).
    Spearman < 0.0: inverse relationship (quality hurts success).

    We aggregate per-creator because true_quality is fixed per creator
    but content quality varies each timestep.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to analyse.

    Returns:
        Spearman rank correlation coefficient.
    """
    sub = df[df["timestep"] == timestep]
    if len(sub) < 3:
        return 0.0

    # Aggregate to per-creator level
    creator_data = sub.groupby("creator_id").agg({
        "creator_true_quality": "first",
        "engagement_received": "sum",
    }).reset_index()

    rho, _ = sp_stats.spearmanr(
        creator_data["creator_true_quality"],
        creator_data["engagement_received"],
    )
    return rho


def compute_quality_engagement_correlation(
    df: pd.DataFrame, timestep: int
) -> float:
    """Pearson correlation between content quality and engagement at a timestep.

    This is the most direct measure of meritocracy: does better content
    get more engagement?

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep.

    Returns:
        Pearson correlation coefficient.
    """
    sub = df[df["timestep"] == timestep]
    if len(sub) < 2:
        return 0.0
    return sub["content_quality"].corr(sub["engagement_received"])


def compute_visibility_engagement_correlation(
    df: pd.DataFrame, timestep: int
) -> float:
    """Pearson correlation between visibility and engagement at a timestep.

    Measures how much engagement is driven by algorithmic visibility
    rather than content quality.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep.

    Returns:
        Pearson correlation coefficient.
    """
    sub = df[df["timestep"] == timestep]
    if len(sub) < 2:
        return 0.0
    return sub["visibility_allocated"].corr(sub["engagement_received"])


def compute_all_ground_truth_metrics(
    df: pd.DataFrame,
    timesteps: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Compute all ground truth metrics across timesteps.

    Convenience function that runs all metrics and returns a tidy DataFrame.

    Args:
        df: Full simulation DataFrame.
        timesteps: Which timesteps. None = all.

    Returns:
        DataFrame with columns: timestep, meritocracy_ratio,
        rank_divergence, quality_engagement_corr, visibility_engagement_corr.
    """
    if timesteps is None:
        timesteps = sorted(df["timestep"].unique())

    rows = []
    for t in timesteps:
        rows.append({
            "timestep": t,
            "meritocracy_ratio": compute_meritocracy_ratio(df, t),
            "rank_divergence": compute_rank_divergence(df, t),
            "quality_engagement_corr": compute_quality_engagement_correlation(df, t),
            "visibility_engagement_corr": compute_visibility_engagement_correlation(df, t),
        })

    return pd.DataFrame(rows)
