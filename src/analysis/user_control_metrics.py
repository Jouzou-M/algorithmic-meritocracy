"""Metrics for evaluating user-controlled recommendation experiments.

Measures how well the recommendation system surfaces quality content when
users can control their own algorithm weights (alpha, beta, gamma). These
metrics complement the replication metrics (Gini, MR, etc.) by focusing on
quality-alignment and discovery:

- Spearman rank correlation (quality vs engagement)
- NDCG@K (ranking quality of engagement ordering)
- Quality Recovery@K (top-K overlap between quality and engagement rankings)
- Effective Catalog Size (diversity via Shannon entropy)

All metrics operate on the standard simulation DataFrame with columns:
    timestep, creator_id, content_id, content_quality, creator_true_quality,
    visibility_allocated, engagement_received, etc.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.analysis.replication_metrics import gini_coefficient


# ---------------------------------------------------------------
# Core metric functions (operate on a single timestep)
# ---------------------------------------------------------------

def spearman_quality_engagement(df: pd.DataFrame, timestep: int) -> float:
    """Spearman rank correlation between creator true quality and engagement.

    Groups by creator_id, sums engagement_received, then computes rank
    correlation with creator true_quality. Measures whether higher-quality
    creators receive more total engagement.

    A value of 1.0 means perfect meritocracy (quality rank = engagement rank).
    A value near 0 means engagement is unrelated to quality.
    Negative values mean the system actively suppresses quality.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to evaluate.

    Returns:
        Spearman rho in [-1, 1]. Returns 0.0 for degenerate cases
        (fewer than 3 creators or all-zero engagement).
    """
    sub = df[df["timestep"] == timestep]
    if len(sub) < 3:
        return 0.0

    # Group by creator, aggregate engagement and get true quality
    creator_stats = sub.groupby("creator_id").agg(
        total_engagement=("engagement_received", "sum"),
        true_quality=("creator_true_quality", "first"),
    ).reset_index()

    if len(creator_stats) < 3:
        return 0.0

    # All-zero engagement => no ranking possible
    if creator_stats["total_engagement"].sum() == 0:
        return 0.0

    rho, _ = sp_stats.spearmanr(
        creator_stats["true_quality"],
        creator_stats["total_engagement"],
    )

    return float(rho) if np.isfinite(rho) else 0.0


def ndcg_at_k(df: pd.DataFrame, timestep: int, k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain with quality as relevance.

    Treats the engagement ranking (system output) as the predicted ranking
    and creator true_quality as the ground-truth relevance. NDCG measures
    how well the system's top-K engaged creators match the true top-K
    by quality.

    DCG = sum_{i=1}^{K} (2^{rel_i} - 1) / log2(i + 1)
    NDCG = DCG / IDCG where IDCG is the DCG of the ideal (quality-sorted) ranking.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to evaluate.
        k: Number of top positions to consider.

    Returns:
        NDCG in [0, 1]. Returns 0.0 for degenerate cases.
    """
    sub = df[df["timestep"] == timestep]
    if len(sub) < 2:
        return 0.0

    creator_stats = sub.groupby("creator_id").agg(
        total_engagement=("engagement_received", "sum"),
        true_quality=("creator_true_quality", "first"),
    ).reset_index()

    n = len(creator_stats)
    if n < 2:
        return 0.0

    actual_k = min(k, n)

    # Engagement ranking: top-K creators by engagement (descending)
    eng_sorted = creator_stats.sort_values("total_engagement", ascending=False)
    top_k_by_eng = eng_sorted.head(actual_k)
    relevances = top_k_by_eng["true_quality"].values

    # DCG of the system ranking
    positions = np.arange(1, actual_k + 1)
    dcg = np.sum((2.0 ** relevances - 1.0) / np.log2(positions + 1.0))

    # Ideal DCG: sort all creators by quality, take top-K
    quality_sorted = creator_stats.sort_values("true_quality", ascending=False)
    ideal_relevances = quality_sorted.head(actual_k)["true_quality"].values
    idcg = np.sum((2.0 ** ideal_relevances - 1.0) / np.log2(positions + 1.0))

    if idcg == 0:
        return 0.0

    return float(dcg / idcg)


def quality_recovery_at_k(df: pd.DataFrame, timestep: int, k: int = 10) -> float:
    """Fraction of true top-K quality creators that appear in engagement top-K.

    |top_K_by_quality intersection top_K_by_engagement| / K

    A value of 1.0 means all top-K quality creators are also the top-K
    by engagement (perfect meritocracy in the top tier).
    A value near 0 means the system fails to surface quality creators.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to evaluate.
        k: Number of top positions to consider.

    Returns:
        Recovery fraction in [0, 1]. Returns 0.0 for degenerate cases.
    """
    sub = df[df["timestep"] == timestep]
    if len(sub) < 2:
        return 0.0

    creator_stats = sub.groupby("creator_id").agg(
        total_engagement=("engagement_received", "sum"),
        true_quality=("creator_true_quality", "first"),
    ).reset_index()

    n = len(creator_stats)
    if n < 2:
        return 0.0

    actual_k = min(k, n)

    # Top-K by quality
    top_quality = set(
        creator_stats.nlargest(actual_k, "true_quality")["creator_id"]
    )

    # Top-K by engagement
    top_engagement = set(
        creator_stats.nlargest(actual_k, "total_engagement")["creator_id"]
    )

    overlap = len(top_quality & top_engagement)
    return float(overlap / actual_k)


def effective_catalog_size(df: pd.DataFrame, timestep: int) -> float:
    """Effective catalog size via exponentiated Shannon entropy of visibility.

    ECS = exp(H) where H = -sum(p_i * ln(p_i))
    and p_i = visibility_i / sum(visibility)

    Measures the effective number of distinct content items users are exposed
    to. If all content gets equal visibility, ECS = n_content. If one item
    gets all visibility, ECS = 1.

    This is analogous to the "effective number of species" in ecology and
    captures diversity more meaningfully than raw counts.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to evaluate.

    Returns:
        Effective catalog size (>= 1). Returns 1.0 for degenerate cases.
    """
    sub = df[df["timestep"] == timestep]
    if len(sub) == 0:
        return 1.0

    vis = sub["visibility_allocated"].values.astype(float)
    total = vis.sum()

    if total == 0:
        return 1.0

    # Compute probabilities, filter out zeros to avoid log(0)
    p = vis / total
    p = p[p > 0]

    if len(p) <= 1:
        return 1.0

    # Shannon entropy
    h = -np.sum(p * np.log(p))

    return float(np.exp(h))


# ---------------------------------------------------------------
# Composite metric computation
# ---------------------------------------------------------------

def compute_user_control_metrics(df: pd.DataFrame, timestep: int) -> Dict[str, float]:
    """Compute all user-control metrics at a single timestep.

    This is the primary entry point for evaluating a user-control experiment
    at a specific point in time. Computes all quality-alignment and diversity
    metrics in one call.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to evaluate.

    Returns:
        Dict with keys:
            spearman_rho, ndcg_10, ndcg_50, ndcg_100,
            quality_recovery_10, quality_recovery_50, quality_recovery_100,
            effective_catalog_size, gini_engagement, gini_visibility,
            total_engagement, mean_engagement
    """
    sub = df[df["timestep"] == timestep]
    eng = sub["engagement_received"].values if len(sub) > 0 else np.array([])
    vis = sub["visibility_allocated"].values if len(sub) > 0 else np.array([])

    return {
        "spearman_rho": spearman_quality_engagement(df, timestep),
        "ndcg_10": ndcg_at_k(df, timestep, k=10),
        "ndcg_50": ndcg_at_k(df, timestep, k=50),
        "ndcg_100": ndcg_at_k(df, timestep, k=100),
        "quality_recovery_10": quality_recovery_at_k(df, timestep, k=10),
        "quality_recovery_50": quality_recovery_at_k(df, timestep, k=50),
        "quality_recovery_100": quality_recovery_at_k(df, timestep, k=100),
        "effective_catalog_size": effective_catalog_size(df, timestep),
        "gini_engagement": float(gini_coefficient(eng)),
        "gini_visibility": float(gini_coefficient(vis)),
        "total_engagement": int(eng.sum()) if len(eng) > 0 else 0,
        "mean_engagement": float(eng.mean()) if len(eng) > 0 else 0.0,
    }


def compute_user_control_metrics_over_time(
    df: pd.DataFrame,
    timesteps: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Compute all user-control metrics at each timestep.

    Produces a time-series DataFrame suitable for plotting metric evolution
    and for aggregation across random seeds.

    Args:
        df: Full simulation DataFrame (all timesteps).
        timesteps: Which timesteps to compute. If None, uses all unique
            timesteps in the data.

    Returns:
        DataFrame with one row per timestep and columns for each metric
        (timestep, spearman_rho, ndcg_10, ..., mean_engagement).
    """
    if timesteps is None:
        timesteps = sorted(df["timestep"].unique())

    rows = []
    for t in timesteps:
        metrics = compute_user_control_metrics(df, t)
        metrics["timestep"] = t
        rows.append(metrics)

    return pd.DataFrame(rows)
