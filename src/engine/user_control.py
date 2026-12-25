"""User-controlled recommendation engine.

Extends the base SimulationEngine to allow each user to have their own
algorithm weights (alpha, beta, gamma) controlling the balance between
creator history, early engagement signals, and content quality in their
personal feed.

Key differences from the base engine:
1. Visibility is EMERGENT, not centrally allocated. Each user independently
   selects their top-K content based on personal weights. A content item's
   total visibility is the number of users who selected it.
2. Per-user scoring: scores = alpha_i * history + beta_i * early + gamma_i * quality
   This means each user sees a different feed.
3. The feedback loop still operates: engagement updates creator history scores,
   which affects future recommendations. But now the loop is mediated by
   heterogeneous user preferences for quality vs history.

Realistic model extensions (toggled via realistic=True):
- Fix 2: Exposure decay / boredom -- repeated creator exposure reduces
  engagement probability, preventing perpetual lock-in to a small set.
- Fix 3: Subjective quality -- quality perception is modulated by
  user-content category match, so quality-seekers with different tastes
  select different content, maintaining diversity.

This engine produces TimeStepRecords in the same format as the base engine,
so all existing analysis code (metrics, causal inference, plotting) works
unchanged on the output DataFrame.
"""

from typing import Callable, Optional, Tuple

import numpy as np
from numpy.random import Generator

from src.config import SimulationConfig
from src.engine.simulation import (
    SimulationEngine,
    ENGAGEMENT_BASE_RATE,
    PREFERENCE_BOOST,
)
from src.engine.state import SimulationState, TimeStepRecord
from src.logging.collector import DataCollector
from src.models.content import generate_content


class UserControlEngine(SimulationEngine):
    """Simulation engine with per-user algorithm weight control.

    Instead of a single platform-wide algorithm, each user has personal
    weights (alpha_i, beta_i, gamma_i) that determine how their feed
    is ranked. Visibility emerges from the aggregation of individual
    user choices rather than from a central allocation mechanism.

    When ``realistic=True``, two additional mechanisms are active:

    * **Exposure decay (Fix 2):** A rolling exposure counter per
      (user, creator) pair decays exponentially. Repeated exposure to
      the same creator reduces engagement probability via a penalty
      factor ``1 / (1 + decay_rate * exposure_count)``.

    * **Subjective quality (Fix 3):** The quality signal used in
      per-user scoring is modulated by the user's category preference
      for the content's category. A comedy lover perceives comedy
      content as higher quality than an education lover does.

    Args:
        config: Full simulation configuration.
        user_weight_generator: Function (n_users, rng) -> (alpha, beta, gamma).
        min_visibility_floor: Minimum visibility guaranteed per content item.
        realistic: Enable exposure decay and subjective quality (default False).
        exposure_decay_rate: Per-exposure engagement penalty rate (Fix 2).
        exposure_memory_decay: Exponential decay factor applied each timestep
            to old exposure counts (Fix 2). 0.87 gives ~5-step half-life.
    """

    def __init__(
        self,
        config: SimulationConfig,
        user_weight_generator: Callable[
            [int, np.random.Generator], Tuple[np.ndarray, np.ndarray, np.ndarray]
        ],
        min_visibility_floor: int = 0,
        realistic: bool = False,
        exposure_decay_rate: float = 0.15,
        exposure_memory_decay: float = 0.87,
    ):
        super().__init__(config)
        self._user_weight_generator = user_weight_generator
        self._min_visibility_floor = min_visibility_floor

        # Realistic model flags and parameters
        self.realistic = realistic
        self._exposure_decay_rate = exposure_decay_rate
        self._exposure_memory_decay = exposure_memory_decay

        # Per-user weight arrays, set in setup()
        self._user_alphas: Optional[np.ndarray] = None
        self._user_betas: Optional[np.ndarray] = None
        self._user_gammas: Optional[np.ndarray] = None

        # Per-timestep user engagement tracking
        self._user_shown_count: Optional[np.ndarray] = None
        self._user_engaged_count: Optional[np.ndarray] = None

        # Fix 2: Exposure tracking matrix (n_users, n_creators), float32
        self._creator_exposure: Optional[np.ndarray] = None

        # Fix 1/novelty: Previous feeds for novelty computation
        self._prev_feeds: Optional[np.ndarray] = None

        # Per-timestep novelty and preference match scores (for adaptive)
        self._user_novelty_scores: Optional[np.ndarray] = None
        self._user_pref_match_scores: Optional[np.ndarray] = None

    def setup(self) -> SimulationState:
        """Initialise populations, user weights, and pre-computed arrays.

        When realistic=True, also initialises the exposure tracking matrix
        and previous-feed buffer.

        Returns:
            The initial SimulationState.
        """
        state = super().setup()

        n_users = len(state.users)

        # Generate per-user algorithm weights
        alphas, betas, gammas = self._user_weight_generator(n_users, self.rng)

        self._user_alphas = np.asarray(alphas, dtype=np.float64)
        self._user_betas = np.asarray(betas, dtype=np.float64)
        self._user_gammas = np.asarray(gammas, dtype=np.float64)

        # Store on User objects for downstream analysis
        for i, user in enumerate(state.users):
            user.algo_alpha = float(self._user_alphas[i])
            user.algo_beta = float(self._user_betas[i])
            user.algo_gamma = float(self._user_gammas[i])

        # Realistic model: initialise exposure matrix and previous feeds
        if self.realistic:
            n_creators = len(state.creators)
            K = self.config.attention_budget_per_user
            self._creator_exposure = np.zeros(
                (n_users, n_creators), dtype=np.float32
            )
            # Previous feeds: -1 means "no item" (no previous timestep yet)
            self._prev_feeds = np.full((n_users, K), -1, dtype=np.int32)

        return state

    def run_timestep(self) -> None:
        """Execute one timestep with per-user feed selection.

        Sequence:
        1. Generate content (one per creator)
        2. Compute early engagement signals (small user sample)
        3. Compute scoring components (history, early, quality)
        3b. [Realistic] Compute subjective quality (Fix 3)
        4. Per-user scoring via broadcasting (n_users x n_content matrix)
        5. Per-user top-K feed selection
        5b. [Realistic] Compute novelty and preference match scores
        6. Compute emergent visibility from user selections
        6b. [Realistic] Decay exposure counts
        7. Simulate engagement (vectorised)
        7b. [Realistic] Apply exposure penalty (Fix 2)
        8. Track per-user engagement stats
        8b. [Realistic] Update exposure counts and previous feeds
        9. Update creator history scores
        10. Record timestep data
        11. Increment timestep
        """
        state = self.state
        t = state.timestep
        rng = self.rng

        n_users = len(state.users)
        K = self.config.attention_budget_per_user

        # ---- Step 1: Generate content ----
        content_items = generate_content(state.creators, t, rng)
        n_content = len(content_items)

        # Pre-compute content arrays
        content_appeals = np.array([c.intrinsic_appeal for c in content_items])
        content_categories = [c.category for c in content_items]
        content_ids = np.array([c.content_id for c in content_items])
        creator_ids = np.array([c.creator_id for c in content_items])
        content_cat_indices = np.array([
            self._cat_to_idx[cat] for cat in content_categories
        ])

        # ---- Step 2: Compute early engagement signals ----
        early_signals_dict = self._compute_early_signals(
            content_items, content_appeals, content_cat_indices, content_ids
        )

        # ---- Step 3: Compute scoring component vectors ----
        # history_scores: shape (n_content,)
        history_scores = np.array([
            state.creator_lookup[cid].history_score for cid in creator_ids
        ])

        # early_signals: shape (n_content,)
        early_signals = np.array([
            early_signals_dict.get(cid, 0.0) for cid in content_ids
        ])

        # quality_signals: shape (n_content,) - noisy quality estimate
        quality_noise = rng.normal(
            0, self.config.algorithm.noise_std, size=n_content
        )
        quality_signals = np.clip(content_appeals + quality_noise, 0.0, 1.0)

        # ---- Step 3b: [Realistic] Subjective quality (Fix 3) ----
        if self.realistic:
            # perceived_quality shape: (n_users, n_content)
            # Modulate base quality by user-content category preference match
            # user_category_boost[j, i] = user j's preference for content i's category
            user_category_boost = self._user_pref_matrix[:, content_cat_indices]
            # Scale: base * (0.5 + pref) so even zero-preference gives half quality
            perceived_quality = quality_signals[None, :] * (
                0.5 + user_category_boost
            )

            # Per-user scoring with subjective quality
            scores = (
                self._user_alphas[:, None] * history_scores[None, :]
                + self._user_betas[:, None] * early_signals[None, :]
                + self._user_gammas[:, None] * perceived_quality
            )
        else:
            # ---- Step 4: Per-user score matrix via broadcasting ----
            scores = (
                self._user_alphas[:, None] * history_scores[None, :]
                + self._user_betas[:, None] * early_signals[None, :]
                + self._user_gammas[:, None] * quality_signals[None, :]
            )

        # ---- Step 5: Per-user top-K feed selection ----
        actual_k = min(K, n_content)

        if actual_k >= n_content:
            # Every user sees all content
            top_k_indices = np.tile(np.arange(n_content), (n_users, 1))
        else:
            # argpartition for efficient top-K without full sort
            # Negate scores so smallest (most negative) = highest score
            top_k_indices = np.argpartition(
                -scores, actual_k, axis=1
            )[:, :actual_k]

        # ---- Step 5b: [Realistic] Compute novelty and pref match scores ----
        if self.realistic:
            # Novelty: fraction of feed items NOT in previous feed
            if self._prev_feeds is not None and self._prev_feeds[0, 0] >= 0:
                # Encode (user_id, item_id) as unique ints to enable flat
                # set membership. Offset each user's items by user_idx * n_content.
                offsets = np.arange(n_users)[:, None] * n_content
                curr_encoded = (top_k_indices + offsets).ravel()
                prev_encoded = (self._prev_feeds.astype(np.intp) + offsets).ravel()
                # Build a set from previous feed (fast O(n) lookup)
                prev_set = set(prev_encoded.tolist())
                # Check each current item
                is_repeat = np.array(
                    [x in prev_set for x in curr_encoded.tolist()],
                    dtype=bool,
                ).reshape(n_users, actual_k)
                overlap_count = is_repeat.sum(axis=1)
                novelty_scores = 1.0 - (overlap_count / actual_k)
            else:
                # First timestep: everything is novel
                novelty_scores = np.ones(n_users, dtype=np.float64)

            # Preference match: average category preference for items in feed
            feed_cat_indices = content_cat_indices[top_k_indices]  # (n_users, actual_k)
            user_idx_2d = np.arange(n_users)[:, None]  # (n_users, 1)
            feed_pref_weights = self._user_pref_matrix[
                user_idx_2d, feed_cat_indices
            ]  # (n_users, actual_k)
            pref_match_scores = feed_pref_weights.mean(axis=1)  # (n_users,)

            self._user_novelty_scores = novelty_scores
            self._user_pref_match_scores = pref_match_scores

        # ---- Step 6: Compute emergent visibility ----
        visibility = np.zeros(n_content, dtype=int)
        np.add.at(visibility, top_k_indices.ravel(), 1)

        # Apply minimum visibility floor if set
        if self._min_visibility_floor > 0:
            visibility = np.maximum(visibility, self._min_visibility_floor)

        # ---- Step 6b: [Realistic] Decay exposure counts (Fix 2) ----
        if self.realistic and self._creator_exposure is not None:
            self._creator_exposure *= self._exposure_memory_decay

        # ---- Step 7: Simulate engagement (vectorised) ----
        # Build flat arrays of (user_index, item_index) pairs
        user_indices = np.repeat(np.arange(n_users), actual_k)
        item_indices = top_k_indices.ravel()

        # Look up category indices for each shown item
        shown_cat_indices = content_cat_indices[item_indices]

        # User preference weights for the category of each shown item
        pref_weights = self._user_pref_matrix[user_indices, shown_cat_indices]

        # Content appeals for each shown item
        shown_appeals = content_appeals[item_indices]

        # User noise for each interaction
        noise = rng.normal(0, self._user_noise_array[user_indices])

        # Engagement probability
        probs = np.clip(
            self.engagement_base_rate * shown_appeals
            * (1.0 + self.preference_boost * pref_weights)
            + noise,
            0.0, 1.0,
        )

        # ---- Step 7b: [Realistic] Apply exposure penalty (Fix 2) ----
        if self.realistic and self._creator_exposure is not None:
            # Look up creator IDs for each item in each user's feed
            feed_creator_ids = creator_ids[item_indices]  # flat (n_users * actual_k,)

            # Look up exposure counts for each (user, creator) pair
            exposure_counts = self._creator_exposure[
                user_indices, feed_creator_ids
            ]  # flat

            # Penalty: higher exposure = lower engagement probability
            exposure_penalty = 1.0 / (
                1.0 + self._exposure_decay_rate * exposure_counts
            )
            probs = probs * exposure_penalty

        # Draw engagement outcomes
        engaged = (rng.random(len(probs)) < probs).astype(int)

        # Aggregate engagement per content item
        engagement_counts = np.zeros(n_content, dtype=int)
        np.add.at(engagement_counts, item_indices, engaged)

        # ---- Step 8: Per-user engagement tracking ----
        self._user_shown_count = np.full(n_users, actual_k, dtype=int)
        self._user_engaged_count = np.zeros(n_users, dtype=int)
        np.add.at(self._user_engaged_count, user_indices, engaged)

        # ---- Step 8b: [Realistic] Update exposure counts and previous feeds ----
        if self.realistic and self._creator_exposure is not None:
            feed_creator_ids_2d = creator_ids[top_k_indices]  # (n_users, actual_k)
            # Increment exposure for each (user, creator) in current feed
            np.add.at(
                self._creator_exposure,
                (
                    np.repeat(np.arange(n_users), actual_k),
                    feed_creator_ids_2d.ravel(),
                ),
                1.0,
            )
            # Store current feed as previous for novelty computation
            self._prev_feeds = top_k_indices.copy().astype(np.int32)

        # ---- Step 9: Record TimeStepRecords ----
        # Compute algorithm_score as the mean score across users for each item
        mean_scores = scores.mean(axis=0)

        records = []
        for i in range(n_content):
            creator = state.creator_lookup[creator_ids[i]]
            records.append(TimeStepRecord(
                timestep=t,
                creator_id=int(creator_ids[i]),
                content_id=int(content_ids[i]),
                content_quality=float(content_appeals[i]),
                content_category=content_categories[i],
                creator_true_quality=creator.true_quality,
                creator_history_score=creator.history_score,
                follower_count=creator.current_followers,
                visibility_allocated=int(visibility[i]),
                engagement_received=int(engagement_counts[i]),
                algorithm_score=float(mean_scores[i]),
            ))
        self.collector.add_batch(records)

        # ---- Step 10: Update creator history scores ----
        for i in range(n_content):
            creator = state.creator_lookup[creator_ids[i]]
            self.algorithm.update_creator_history(
                creator,
                engagement_received=int(engagement_counts[i]),
                visibility_allocated=int(visibility[i]),
                timestep=t,
            )

        # ---- Step 11: Increment timestep ----
        state.timestep += 1
