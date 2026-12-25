"""Alternative definitions of content quality.

The paper argues that whether a platform is "meritocratic" depends on
how you define quality. This module provides three definitions:

1. User satisfaction: engagement_rate = engagement / impressions
   (do users who see it actually like it?)

2. Diverse appeal: engagement rate normalised by category popularity
   (does this creator outperform their category's baseline?)

3. Novelty: quality deviation from current "mainstream" visibility
   (is the creator producing something different from what the
   algorithm already promotes?)

Each definition can be plugged into the causal decomposition to show
that the meritocracy gap varies by quality definition -- the gap
depends on what society values.

Connects to Lecture 7 (Causal Inference): the choice of outcome
variable Y in our causal model E[Y(1)] - E[Y(0)] changes the
estimated treatment effect. Different quality definitions give
different "meritocracy gaps."
"""

from typing import Protocol

import numpy as np
import pandas as pd


class QualityMetric(Protocol):
    """Interface for alternative definitions of quality.

    Any class with a `name` property and a `compute(df)` method
    satisfies this Protocol.
    """

    @property
    def name(self) -> str:
        """Human-readable name for this quality definition."""
        ...

    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Compute quality score for each row in the simulation data.

        Args:
            df: Full simulation DataFrame with TimeStepRecord columns.

        Returns:
            Series with same index as df, containing the quality score
            for each content item under this definition.
        """
        ...


class UserSatisfactionQuality:
    """Quality = engagement rate (engagement / impressions).

    This measures whether users who see the content actually like it.
    A creator shown to 10,000 users with 100 engaging has lower quality
    than one shown to 100 users with 50 engaging.

    This is the most intuitive quality definition, but it can be gamed
    by targeting niche audiences.
    """

    @property
    def name(self) -> str:
        return "user_satisfaction"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        vis = df["visibility_allocated"].values.astype(float)
        eng = df["engagement_received"].values.astype(float)
        # Avoid division by zero
        safe_vis = np.where(vis > 0, vis, 1.0)
        rates = eng / safe_vis
        return pd.Series(rates, index=df.index)


class DiverseAppealQuality:
    """Quality = engagement rate normalised by category popularity.

    A creator who gets high engagement rate DESPITE their category
    being less popular has broader, more diverse appeal. This rewards
    content that transcends its niche.

    Computed as:
        diverse_appeal = engagement_rate / category_median_rate

    Where category_median_rate is the median engagement rate across
    all content in the same category at that timestep.

    A score of 1.0 = exactly average for the category.
    A score > 1.0 = outperforms the category (broader appeal).
    A score < 1.0 = underperforms (narrow/niche appeal).

    This captures a different dimension than raw engagement: a comedy
    creator who gets high engagement isn't special if ALL comedy does
    well. But an education creator who matches that engagement has
    genuinely broader appeal.
    """

    @property
    def name(self) -> str:
        return "diverse_appeal"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        # Compute per-item engagement rate
        vis = df["visibility_allocated"].astype(float)
        eng = df["engagement_received"].astype(float)
        safe_vis = vis.where(vis > 0, 1.0)
        rates = eng / safe_vis

        result = pd.Series(1.0, index=df.index)

        # Group by (timestep, category) and normalise
        for (t, cat), group_df in df.groupby(["timestep", "content_category"]):
            group_rates = rates.loc[group_df.index]
            median_rate = group_rates.median()
            if median_rate > 0:
                result.loc[group_df.index] = group_rates / median_rate
            else:
                result.loc[group_df.index] = 1.0

        return result


class NoveltyQuality:
    """Quality = how different this content is from the "mainstream."

    Measures whether a creator produces content that deviates from
    what the algorithm currently promotes. High novelty = creating
    something different from the popular consensus.

    Computed as:
        novelty = |content_quality - weighted_avg_quality_of_top_visible|

    Where "top visible" = content items in the top 20% of visibility
    at that timestep. The weighted average is weighted by visibility
    (so more-shown content defines the "mainstream" more strongly).

    This captures: platforms that promote only mainstream content
    suppress novelty. A meritocratic platform would also promote
    novel/original creators even if they differ from current trends.
    """

    @property
    def name(self) -> str:
        return "novelty"

    def compute(self, df: pd.DataFrame) -> pd.Series:
        result = pd.Series(0.0, index=df.index)

        for t, group_df in df.groupby("timestep"):
            vis = group_df["visibility_allocated"].values.astype(float)
            quality = group_df["content_quality"].values

            # Define "mainstream" as visibility-weighted quality mean
            # among the top 20% most-visible content
            vis_threshold = np.percentile(vis, 80)
            top_mask = vis >= vis_threshold

            if top_mask.sum() > 0 and vis[top_mask].sum() > 0:
                top_vis = vis[top_mask]
                top_quality = quality[top_mask]
                mainstream_quality = np.average(top_quality, weights=top_vis)
            else:
                mainstream_quality = np.mean(quality)

            # Novelty = absolute deviation from mainstream
            novelty_scores = np.abs(quality - mainstream_quality)

            # Normalise to [0, 1] range within timestep
            max_novelty = novelty_scores.max()
            if max_novelty > 0:
                novelty_scores = novelty_scores / max_novelty

            result.loc[group_df.index] = novelty_scores

        return result


# Registry of all quality definitions for easy iteration
ALL_QUALITY_METRICS = [
    UserSatisfactionQuality(),
    DiverseAppealQuality(),
    NoveltyQuality(),
]


def compute_meritocracy_by_quality_definition(
    df: pd.DataFrame,
    timestep: int,
) -> dict:
    """Compute meritocracy ratio under each quality definition.

    For each definition, replaces the standard content_quality column
    with the alternative quality score, then computes correlation-based
    meritocracy ratio.

    The key finding: the meritocracy gap varies by definition. What
    society values determines whether the platform is "fair."

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to analyse.

    Returns:
        Dict mapping quality_name -> {meritocracy_ratio, corr_quality_engagement,
        corr_visibility_engagement}.
    """
    sub = df[df["timestep"] == timestep].copy()
    if len(sub) < 10:
        return {}

    results = {}
    eng = sub["engagement_received"].values.astype(float)
    vis = sub["visibility_allocated"].values.astype(float)

    for metric in ALL_QUALITY_METRICS:
        quality_scores = metric.compute(sub).values

        # Correlation between this quality definition and engagement
        if np.std(quality_scores) > 0 and np.std(eng) > 0:
            corr_qe = np.corrcoef(quality_scores, eng)[0, 1]
        else:
            corr_qe = 0.0

        # Correlation between visibility and engagement
        if np.std(vis) > 0 and np.std(eng) > 0:
            corr_ve = np.corrcoef(vis, eng)[0, 1]
        else:
            corr_ve = 0.0

        # Meritocracy ratio under this quality definition
        denom = abs(corr_qe) + abs(corr_ve)
        mr = abs(corr_qe) / denom if denom > 0 else 0.5

        results[metric.name] = {
            "meritocracy_ratio": mr,
            "quality_engagement_corr": corr_qe,
            "visibility_engagement_corr": corr_ve,
        }

    return results
