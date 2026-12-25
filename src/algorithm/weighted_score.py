"""Default recommendation algorithm: weighted score.

Implements the base algorithm from the research design:
    visibility_score = alpha * creator_history_score
                     + beta  * early_engagement_signal
                     + gamma * content_quality_signal
                     + noise

The three weights (alpha, beta, gamma) are the main experimental
manipulation:
- History-dominated (alpha=0.7): rich-get-richer dynamics
- Balanced (alpha=beta=gamma=0.33): neutral
- Quality-dominated (gamma=0.7): meritocratic

The algorithm CANNOT see true content quality directly. It gets a
noisy signal (intrinsic_appeal + Gaussian noise), modelling the fact
that real platforms estimate quality from proxies like watch time,
completion rate, etc.
"""

from typing import Dict, List, Tuple

import numpy as np
from numpy.random import Generator

from src.config import AlgorithmConfig
from src.models.content import Content
from src.models.creator import Creator


class WeightedScoreAlgorithm:
    """Weighted-score recommendation algorithm.

    Computes visibility scores as a weighted combination of:
    - creator_history_score: rolling average of past engagement (alpha)
    - early_engagement_signal: engagement from a small test audience (beta)
    - content_quality_signal: noisy estimate of true quality (gamma)

    The early_signals dict must be set by the simulation engine before
    calling compute_visibility_scores(). This is the two-pass approach:
    the engine shows content to a small sample, measures engagement,
    then passes those rates here.

    Args:
        history_decay: EMA decay for creator history updates. Default 0.9
            gives ~10 timestep effective memory.
    """

    def __init__(self, history_decay: float = 0.9):
        self._early_signals: Dict[int, float] = {}
        self.history_decay = history_decay

    def compute_visibility_scores(
        self,
        content_items: List[Content],
        creator_lookup: dict[int, Creator],
        config: AlgorithmConfig,
        rng: Generator,
    ) -> List[Tuple[int, float]]:
        """Compute visibility score for each content item.

        visibility_score = alpha * creator_history
                         + beta  * early_engagement_signal
                         + gamma * content_quality_signal
                         + noise

        The quality signal is a noisy estimate: the algorithm sees
        intrinsic_appeal + Normal(0, noise_std), clipped to [0,1].
        This is NOT the ground truth — it's what the platform can infer.

        Args:
            content_items: All content produced in this timestep.
            creator_lookup: Dict mapping creator_id -> Creator.
            config: AlgorithmConfig with alpha, beta, gamma, noise_std.
            rng: Seeded random number generator.

        Returns:
            List of (content_id, visibility_score) tuples.
        """
        n = len(content_items)

        # Extract arrays for vectorised computation
        content_ids = np.array([c.content_id for c in content_items])
        creator_ids = np.array([c.creator_id for c in content_items])
        appeals = np.array([c.intrinsic_appeal for c in content_items])

        # Component 1: Creator history (alpha weight)
        # This is the feedback loop signal — high past engagement means
        # higher history_score means more visibility next round
        history_scores = np.array([
            creator_lookup[cid].history_score for cid in creator_ids
        ])

        # Component 2: Early engagement signal (beta weight)
        # Set by the engine via self._early_signals before this call
        early_signals = np.array([
            self._early_signals.get(cid, 0.0) for cid in content_ids
        ])

        # Component 3: Content quality signal (gamma weight)
        # The algorithm's noisy estimate — adds Gaussian noise to the
        # actual intrinsic appeal, clipped to [0,1]
        quality_noise = rng.normal(0, config.noise_std, size=n)
        quality_signals = np.clip(appeals + quality_noise, 0.0, 1.0)

        # Combine with weights + small additive noise
        scores = (
            config.alpha * history_scores
            + config.beta * early_signals
            + config.gamma * quality_signals
            + rng.normal(0, config.noise_std * 0.5, size=n)
        )

        return [(int(content_ids[i]), float(scores[i])) for i in range(n)]

    def update_creator_history(
        self,
        creator: Creator,
        engagement_received: int,
        visibility_allocated: int,
        timestep: int,
    ) -> float:
        """Update creator's history score using exponential moving average.

        new_score = decay * old_score + (1 - decay) * engagement_rate

        If visibility is 0, decay toward zero (no new evidence, relevance
        fades). This means creators who stop getting shown will gradually
        lose their historical advantage.

        Args:
            creator: Creator object to update (mutates history_score).
            engagement_received: Users who engaged this timestep.
            visibility_allocated: Users shown this content.
            timestep: Current step (available for future time-varying decay).

        Returns:
            The updated history_score.
        """
        decay = self.history_decay

        if visibility_allocated > 0:
            engagement_rate = engagement_received / visibility_allocated
            new_score = decay * creator.history_score + (1 - decay) * engagement_rate
        else:
            new_score = decay * creator.history_score

        creator.history_score = new_score
        return new_score
