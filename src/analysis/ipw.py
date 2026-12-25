"""Inverse Propensity Weighting (IPW) analysis.

Estimates the causal effect of algorithmic visibility on engagement,
accounting for confounders (creator history, follower count).

The IPW approach:
1. Estimate propensity score: P(high visibility | confounders)
2. Reweight observations to simulate randomised visibility allocation
3. Estimate ATE (Average Treatment Effect) of visibility on engagement
4. Compare IPW-adjusted rankings to actual rankings

Connects to Lecture 7 (Causal Inference): IPW uses the potential
outcomes framework. We estimate E[Y(1)] - E[Y(0)] where Y is
engagement and treatment is high visibility. The propensity score
P(T=1|X) removes confounding bias under ignorability.

We implement IPW manually using sklearn's LogisticRegression rather
than depending on DoWhy/EconML, to keep dependencies minimal and
the code fully transparent. DoWhy can be used as a robustness check.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy import stats as sp_stats


def estimate_propensity_scores(
    df: pd.DataFrame, timestep: int
) -> pd.Series:
    """Estimate P(high visibility | creator_history, follower_count).

    Binarises visibility into high/low at the median, then fits a
    logistic regression to predict high visibility from confounders.

    The propensity score is the predicted probability of receiving
    "high" visibility given the confounders. Under the ignorability
    assumption, weighting by 1/propensity removes confounding bias.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to analyse.

    Returns:
        Series of propensity scores (same index as the filtered df).
    """
    sub = df[df["timestep"] == timestep].copy()
    if len(sub) < 20:
        return pd.Series(dtype=float)

    # Binarise treatment: high visibility = above median
    median_vis = sub["visibility_allocated"].median()
    sub["high_visibility"] = (sub["visibility_allocated"] > median_vis).astype(int)

    # Confounders
    X = sub[["creator_history_score", "follower_count"]].values

    # Handle edge case: if all visibility is the same, propensity is 0.5
    if sub["high_visibility"].nunique() < 2:
        return pd.Series(0.5, index=sub.index)

    # Fit logistic regression
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X, sub["high_visibility"].values)

    # Predicted probability of high visibility
    propensity = model.predict_proba(X)[:, 1]

    # Clip to avoid extreme weights (stabilisation)
    propensity = np.clip(propensity, 0.05, 0.95)

    return pd.Series(propensity, index=sub.index)


def estimate_ate_of_visibility(
    df: pd.DataFrame, timestep: int
) -> Dict:
    """Estimate the Average Treatment Effect of visibility on engagement.

    Uses IPW: reweight observations by 1/P(T|X) for treated and
    1/(1-P(T|X)) for control, then compare mean outcomes.

    ATE = E[Y(1)] - E[Y(0)]
        = (1/n) * sum( T_i * Y_i / e_i  -  (1-T_i) * Y_i / (1-e_i) )

    where T=treatment (high vis), Y=outcome (engagement), e=propensity.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to analyse.

    Returns:
        Dict with ATE estimate, standard error, treated/control means,
        naive (unadjusted) difference, and the IPW adjustment factor.
    """
    sub = df[df["timestep"] == timestep].copy()
    if len(sub) < 20:
        return {"error": "insufficient data", "timestep": timestep}

    # Binarise treatment
    median_vis = sub["visibility_allocated"].median()
    sub["high_visibility"] = (sub["visibility_allocated"] > median_vis).astype(int)
    T = sub["high_visibility"].values
    Y = sub["engagement_received"].values

    # Get propensity scores
    propensity = estimate_propensity_scores(df, timestep)
    if len(propensity) == 0:
        return {"error": "propensity estimation failed", "timestep": timestep}
    e = propensity.values

    # Naive (unadjusted) difference
    naive_treated = Y[T == 1].mean() if T.sum() > 0 else 0
    naive_control = Y[T == 0].mean() if (1 - T).sum() > 0 else 0
    naive_ate = naive_treated - naive_control

    # IPW estimator (Horvitz-Thompson)
    n = len(Y)
    ipw_treated = np.sum(T * Y / e) / np.sum(T / e) if np.sum(T / e) > 0 else 0
    ipw_control = np.sum((1 - T) * Y / (1 - e)) / np.sum((1 - T) / (1 - e)) if np.sum((1 - T) / (1 - e)) > 0 else 0
    ate_ipw = ipw_treated - ipw_control

    # Standard error via bootstrap (re-estimating propensity each iteration)
    n_boot = 500
    rng = np.random.default_rng(42)
    boot_ates = []
    confounders = sub[["creator_history_score", "follower_count"]].values
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        Y_b = Y[idx]
        X_b = confounders[idx]
        vis_b = sub["visibility_allocated"].values[idx]

        # Re-binarize treatment at bootstrap sample's median
        median_b = np.median(vis_b)
        T_b = (vis_b > median_b).astype(int)

        # Skip degenerate samples
        if T_b.sum() == 0 or T_b.sum() == len(T_b):
            continue

        # Re-estimate propensity on bootstrap sample
        model_b = LogisticRegression(max_iter=1000, random_state=42)
        model_b.fit(X_b, T_b)
        e_b = np.clip(model_b.predict_proba(X_b)[:, 1], 0.05, 0.95)

        # IPW estimate
        t_mean = np.sum(T_b * Y_b / e_b) / np.sum(T_b / e_b) if np.sum(T_b / e_b) > 0 else 0
        c_mean = np.sum((1 - T_b) * Y_b / (1 - e_b)) / np.sum((1 - T_b) / (1 - e_b)) if np.sum((1 - T_b) / (1 - e_b)) > 0 else 0
        boot_ates.append(t_mean - c_mean)
    se = np.std(boot_ates) if boot_ates else 0.0

    return {
        "timestep": timestep,
        "ate_ipw": ate_ipw,
        "ate_naive": naive_ate,
        "se": se,
        "ipw_treated_mean": ipw_treated,
        "ipw_control_mean": ipw_control,
        "naive_treated_mean": naive_treated,
        "naive_control_mean": naive_control,
        "adjustment_factor": ate_ipw - naive_ate,
        "n_treated": int(T.sum()),
        "n_control": int((1 - T).sum()),
    }


def compute_ipw_adjusted_rankings(
    df: pd.DataFrame, timestep: int
) -> pd.DataFrame:
    """Compute IPW-adjusted engagement rankings per creator.

    Reweights each creator's engagement by inverse propensity to
    estimate what their engagement would be under random visibility.
    The divergence between actual and adjusted rankings measures
    algorithmic manufacturing of success.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to analyse.

    Returns:
        DataFrame with columns: creator_id, actual_engagement,
        ipw_adjusted_engagement, actual_rank, adjusted_rank, rank_change.
    """
    sub = df[df["timestep"] == timestep].copy()
    if len(sub) < 20:
        return pd.DataFrame()

    # Get propensity scores
    median_vis = sub["visibility_allocated"].median()
    sub["high_visibility"] = (sub["visibility_allocated"] > median_vis).astype(int)
    propensity = estimate_propensity_scores(df, timestep)
    if len(propensity) == 0:
        return pd.DataFrame()
    sub["propensity"] = propensity.values

    # IPW-adjusted engagement: reweight by inverse propensity
    # For treated (high vis): weight = 1/e (downweight those who were
    #   likely to get high visibility anyway)
    # For control (low vis): weight = 1/(1-e) (upweight those who were
    #   unlikely to get visibility but had high engagement)
    weights = np.where(
        sub["high_visibility"] == 1,
        1.0 / sub["propensity"],
        1.0 / (1.0 - sub["propensity"]),
    )

    # Normalise weights to mean 1
    weights = weights / weights.mean()

    sub["ipw_weight"] = weights
    sub["ipw_adjusted_engagement"] = sub["engagement_received"] * weights

    # Aggregate per creator
    creator_data = sub.groupby("creator_id").agg({
        "engagement_received": "sum",
        "ipw_adjusted_engagement": "sum",
        "creator_true_quality": "first",
    }).reset_index()

    # Rankings
    creator_data["actual_rank"] = creator_data["engagement_received"].rank(
        ascending=False, method="min"
    ).astype(int)
    creator_data["adjusted_rank"] = creator_data["ipw_adjusted_engagement"].rank(
        ascending=False, method="min"
    ).astype(int)
    creator_data["rank_change"] = creator_data["actual_rank"] - creator_data["adjusted_rank"]

    return creator_data


def compute_ate_over_time(
    df: pd.DataFrame,
    timesteps: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Compute IPW ATE at each timestep.

    Shows how the causal effect of visibility on engagement changes
    over time as the feedback loop compounds.

    Args:
        df: Full simulation DataFrame.
        timesteps: Which timesteps. None = every 5th timestep.

    Returns:
        DataFrame with ATE estimates over time.
    """
    if timesteps is None:
        all_t = sorted(df["timestep"].unique())
        timesteps = all_t[::5]  # every 5th to save computation

    rows = []
    for t in timesteps:
        result = estimate_ate_of_visibility(df, t)
        if "error" not in result:
            rows.append(result)

    return pd.DataFrame(rows)


def compute_ranking_divergence_ipw(
    df: pd.DataFrame, timestep: int
) -> Dict:
    """Measure how much IPW adjustment changes creator rankings.

    Computes:
    - Spearman correlation between actual and IPW-adjusted rankings
    - Mean absolute rank change
    - Rank change for top 1% / top 10% creators

    Lower Spearman = more algorithmic manufacturing (the algorithm is
    heavily distorting the "natural" engagement order).

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep.

    Returns:
        Dict with divergence metrics.
    """
    rankings = compute_ipw_adjusted_rankings(df, timestep)
    if len(rankings) == 0:
        return {"error": "insufficient data", "timestep": timestep}

    n = len(rankings)

    # Spearman between actual and adjusted rankings
    rho, p_value = sp_stats.spearmanr(
        rankings["actual_rank"], rankings["adjusted_rank"]
    )

    # Mean absolute rank change
    mean_abs_change = rankings["rank_change"].abs().mean()

    # Top creators analysis
    n_top1 = max(1, int(n * 0.01))
    n_top10 = max(1, int(n * 0.10))

    top1_actual = rankings.nsmallest(n_top1, "actual_rank")
    top10_actual = rankings.nsmallest(n_top10, "actual_rank")

    # How much do top creators' ranks change after IPW adjustment?
    top1_mean_change = top1_actual["rank_change"].abs().mean()
    top10_mean_change = top10_actual["rank_change"].abs().mean()

    # What fraction of top creators' quality is above median?
    median_quality = rankings["creator_true_quality"].median()
    top10_quality_above_median = (
        top10_actual["creator_true_quality"] > median_quality
    ).mean()

    return {
        "timestep": timestep,
        "spearman_actual_vs_adjusted": rho,
        "spearman_p_value": p_value,
        "mean_abs_rank_change": mean_abs_change,
        "top1pct_mean_rank_change": top1_mean_change,
        "top10pct_mean_rank_change": top10_mean_change,
        "top10pct_quality_above_median": top10_quality_above_median,
    }
