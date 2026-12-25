"""Simulation engine: orchestrates the feedback loop.

This is the central component that ties everything together. Each
timestep follows this sequence:

    1. Generate content (one piece per creator)
    2. Compute early engagement signal (small user sample)
    3. Algorithm computes visibility scores
    4. Allocate visibility (softmax + floor → impression counts)
    5. Users engage based on content quality + preferences
    6. Record everything in TimeStepRecord
    7. Update creator history scores (feedback loop!)
    8. Advance to next timestep

The engagement probability function is:
    P(engage) = clip(BASE_RATE * appeal * (1 + BOOST * pref_weight) + noise, 0, 1)

CRITICAL: engagement does NOT depend on follower count or visibility.
Users respond to content quality. The algorithm controls who sees what.
This separation is what makes causal identification possible.
"""

from typing import Optional

import numpy as np
from numpy.random import Generator

from src.config import SimulationConfig
from src.algorithm.base import RecommendationAlgorithm
from src.engine.state import SimulationState, TimeStepRecord
from src.logging.collector import DataCollector
from src.models.creator import generate_creator_population
from src.models.content import generate_content
from src.models.user import generate_user_population
from src.utils import create_rng

# --- Engagement model constants ---
# These define how users respond to content they are shown.
# The formula: P(engage) = clip(BASE_RATE * appeal * (1 + BOOST * pref) + noise, 0, 1)

# Default engagement model constants (can be overridden via SimulationConfig)
ENGAGEMENT_BASE_RATE = 0.3
PREFERENCE_BOOST = 2.0

MIN_IMPRESSIONS_FLOOR = 5
"""Minimum impressions per content item per timestep. Ensures every creator
gets some exposure, which is necessary for causal analysis (need nonzero
visibility for all observations). Consumes 5*1000 = 5000 of 100,000 total
impressions (5%)."""


class SimulationEngine:
    """Orchestrates the recommendation platform simulation.

    Usage:
        config = SimulationConfig.from_yaml("config/default.yaml")
        engine = SimulationEngine(config)
        collector = engine.run()
        df = collector.to_dataframe()

    The engine:
    - Creates the creator and user populations
    - Runs the feedback loop for n_timesteps
    - Returns a DataCollector containing all TimeStepRecords
    """

    def __init__(
        self,
        config: SimulationConfig,
        algorithm: Optional[RecommendationAlgorithm] = None,
    ):
        """Initialise the simulation engine.

        Args:
            config: Full simulation configuration.
            algorithm: Recommendation algorithm to use. If None, uses
                the default WeightedScoreAlgorithm with history_decay
                from config.
        """
        self.config = config
        self.rng = create_rng(config.random_seed)

        if algorithm is None:
            from src.algorithm.weighted_score import WeightedScoreAlgorithm
            self.algorithm = WeightedScoreAlgorithm(
                history_decay=config.algorithm.history_decay
            )
        else:
            self.algorithm = algorithm

        # Use config values if available, else module defaults
        self.engagement_base_rate = getattr(config, 'engagement_base_rate', ENGAGEMENT_BASE_RATE)
        self.preference_boost = getattr(config, 'preference_boost', PREFERENCE_BOOST)

        self.state: Optional[SimulationState] = None
        self.collector = DataCollector()

        # Pre-computed user arrays (set in setup())
        self._user_pref_matrix: Optional[np.ndarray] = None
        self._user_noise_array: Optional[np.ndarray] = None
        self._cat_to_idx: Optional[dict] = None

    def setup(self) -> SimulationState:
        """Initialise populations, simulation state, and pre-computed arrays.

        Creates creators and users, builds lookup tables, and pre-computes
        numpy arrays for vectorised engagement computation. The user arrays
        are computed once here and reused every timestep (users don't change).

        Returns:
            The initial SimulationState with populated creators and users.
        """
        creators = generate_creator_population(
            self.config.population, self.rng
        )
        users = generate_user_population(
            self.config.population, self.rng
        )

        self.state = SimulationState(
            timestep=0,
            creators=creators,
            users=users,
        )
        self.state.build_creator_lookup()

        # Pre-compute user preference matrix: shape (n_users, n_categories)
        # Row i = user i's preference weights in category order
        categories = self.config.population.categories
        self._cat_to_idx = {cat: idx for idx, cat in enumerate(categories)}
        self._user_pref_matrix = np.array([
            [u.preference_weights[cat] for cat in categories]
            for u in users
        ])
        self._user_noise_array = np.array([u.noise_level for u in users])

        return self.state

    def _compute_early_signals(
        self,
        content_items: list,
        content_appeals: np.ndarray,
        content_cat_indices: np.ndarray,
        content_ids: np.ndarray,
    ) -> dict:
        """Compute early engagement signal for each content item.

        Simulates the real-world process of showing content to a small
        test audience first. A random sample of users (1% by default)
        sees each content item, and the engagement rate from this sample
        becomes the "early signal" the algorithm uses.

        This gives the beta component a qualitatively different character
        from the gamma component (quality estimate): early engagement
        reflects both quality AND category-preference matching with the
        specific sample.

        Args:
            content_items: All content produced this timestep.
            content_appeals: Array of intrinsic_appeal values.
            content_cat_indices: Array of category indices.
            content_ids: Array of content IDs.

        Returns:
            Dict mapping content_id -> early_engagement_rate.
        """
        n_users = len(self.state.users)
        n_content = len(content_items)
        n_early = max(1, int(np.ceil(
            self.config.early_sample_fraction * n_users
        )))

        # Sample early users (same sample for all content in this timestep)
        early_user_indices = self.rng.choice(n_users, size=n_early, replace=False)
        early_pref_subset = self._user_pref_matrix[early_user_indices]
        early_noise_subset = self._user_noise_array[early_user_indices]

        early_signals = {}
        for i in range(n_content):
            cat_idx = content_cat_indices[i]
            pref_weights = early_pref_subset[:, cat_idx]
            noise = self.rng.normal(0, early_noise_subset)

            probs = np.clip(
                self.engagement_base_rate * content_appeals[i]
                * (1 + self.preference_boost * pref_weights)
                + noise,
                0.0, 1.0,
            )
            engagements = self.rng.binomial(1, probs)
            early_signals[content_ids[i]] = engagements.sum() / n_early

        return early_signals

    def _allocate_visibility(self, scores: np.ndarray, n_content: int) -> np.ndarray:
        """Convert raw visibility scores to integer impression counts.

        Uses softmax to convert scores to probabilities, then multinomial
        sampling to distribute the attention budget. A minimum floor ensures
        every content item gets some exposure.

        Total impressions = n_users * attention_budget_per_user (default 100,000).
        Floor = MIN_IMPRESSIONS_FLOOR per item (default 5 * 1000 = 5000 reserved).

        Args:
            scores: Raw visibility scores from the algorithm.
            n_content: Number of content items.

        Returns:
            Array of integer impression counts, one per content item.
        """
        n_users = len(self.state.users)
        total_impressions = n_users * self.config.attention_budget_per_user
        reserved = MIN_IMPRESSIONS_FLOOR * n_content
        remaining = max(0, total_impressions - reserved)

        # Softmax for numerical stability
        shifted = scores - scores.max()
        exp_scores = np.exp(shifted)
        softmax_probs = exp_scores / exp_scores.sum()

        # Distribute remaining budget via multinomial
        bonus = self.rng.multinomial(remaining, softmax_probs)
        impressions = bonus + MIN_IMPRESSIONS_FLOOR

        # Clamp: can't show to more users than exist
        impressions = np.minimum(impressions, n_users)

        return impressions

    def _simulate_engagement(
        self,
        content_appeals: np.ndarray,
        content_cat_indices: np.ndarray,
        impressions: np.ndarray,
        n_content: int,
    ) -> np.ndarray:
        """Simulate user engagement for all content items.

        For each content item, samples which users see it (random, without
        replacement), then computes engagement probability for each shown
        user and draws Bernoulli outcomes.

        P(engage) = clip(BASE_RATE * appeal * (1 + BOOST * pref) + noise, 0, 1)

        CRITICAL: No reference to follower count or visibility.
        Users respond to quality and category match only.

        Args:
            content_appeals: Array of intrinsic_appeal values.
            content_cat_indices: Array of category indices.
            impressions: Array of impression counts per content item.
            n_content: Number of content items.

        Returns:
            Array of engagement counts, one per content item.
        """
        n_users = len(self.state.users)
        engagement_counts = np.zeros(n_content, dtype=int)

        for i in range(n_content):
            n_shown = int(impressions[i])
            if n_shown == 0:
                continue

            # Sample which users see this content
            shown_users = self.rng.choice(n_users, size=n_shown, replace=False)

            # Compute engagement probabilities (vectorised)
            cat_idx = content_cat_indices[i]
            pref_weights = self._user_pref_matrix[shown_users, cat_idx]
            noise = self.rng.normal(0, self._user_noise_array[shown_users])

            probs = np.clip(
                self.engagement_base_rate * content_appeals[i]
                * (1 + self.preference_boost * pref_weights)
                + noise,
                0.0, 1.0,
            )
            engagements = self.rng.binomial(1, probs)
            engagement_counts[i] = engagements.sum()

        return engagement_counts

    def run_timestep(self) -> None:
        """Execute one timestep of the feedback loop.

        Sequence:
        1. Generate content (one per creator)
        2. Compute early engagement signal (100-user sample)
        3. Algorithm computes visibility scores
        4. Allocate visibility (softmax + floor → impressions)
        5. Simulate user engagement
        6. Create and store TimeStepRecords
        7. Update creator history scores (the feedback loop!)
        8. Increment timestep
        """
        state = self.state
        t = state.timestep
        rng = self.rng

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

        # ---- Step 2: Compute early engagement signal ----
        early_signals = self._compute_early_signals(
            content_items, content_appeals, content_cat_indices, content_ids
        )

        # ---- Step 3: Algorithm computes visibility scores ----
        self.algorithm._early_signals = early_signals
        score_tuples = self.algorithm.compute_visibility_scores(
            content_items, state.creator_lookup, self.config.algorithm, rng
        )
        scores = np.array([s for _, s in score_tuples])

        # ---- Step 4: Allocate visibility ----
        impressions = self._allocate_visibility(scores, n_content)

        # ---- Step 5: Simulate user engagement ----
        engagement_counts = self._simulate_engagement(
            content_appeals, content_cat_indices, impressions, n_content
        )

        # ---- Step 6: Create TimeStepRecords ----
        # IMPORTANT: capture creator_history_score BEFORE update (step 7)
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
                visibility_allocated=int(impressions[i]),
                engagement_received=int(engagement_counts[i]),
                algorithm_score=float(scores[i]),
            ))
        self.collector.add_batch(records)

        # ---- Step 7: Update creator history scores ----
        for i in range(n_content):
            creator = state.creator_lookup[creator_ids[i]]
            self.algorithm.update_creator_history(
                creator,
                engagement_received=int(engagement_counts[i]),
                visibility_allocated=int(impressions[i]),
                timestep=t,
            )

        # ---- Step 8: Increment timestep ----
        state.timestep += 1

    def run(self) -> DataCollector:
        """Run the full simulation for n_timesteps.

        Calls setup() to initialise populations, then runs the feedback
        loop. Returns the DataCollector containing all TimeStepRecords
        for downstream causal analysis.

        Returns:
            DataCollector with one record per content item per timestep.
            Total records = n_creators * n_timesteps (default 100,000).
        """
        self.setup()
        self.collector.clear()

        n_steps = self.config.n_timesteps

        for t in range(n_steps):
            if t % 10 == 0:
                print(f"  Timestep {t}/{n_steps}...")
            self.run_timestep()

        print(f"  Simulation complete: {self.collector.n_records} records collected.")
        return self.collector
