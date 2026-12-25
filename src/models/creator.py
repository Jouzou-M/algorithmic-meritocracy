"""Creator data model and population generator.

A Creator represents a content producer on the simulated platform.
Each creator has a fixed true quality (their inherent skill level),
an initial follower count (pre-existing social capital), and a
consistency parameter (how variable their content is).

Key design decisions:
- true_quality is FIXED per creator — it never changes. This is essential
  because the research question asks what proportion of engagement is
  due to quality vs algorithmic amplification. If quality changed, you
  couldn't cleanly separate the two.
- Initial followers follow a Pareto (power law) distribution. Strauss
  et al. (2025) found alpha ≈ 2 for creator earnings on Instagram,
  meaning extreme inequality is realistic.
- history_score starts at 0.0 for everyone. The algorithm discovers
  creators through the feedback loop, making the compounding effect
  visible from timestep 0.
"""

from dataclasses import dataclass
from typing import List

import numpy as np
from numpy.random import Generator

from src.config import PopulationConfig
from src.utils import sample_beta, sample_truncated_normal, sample_pareto_followers


@dataclass
class Creator:
    """A content creator on the simulated platform.

    Attributes:
        creator_id: Unique identifier.
        true_quality: Fixed inherent skill level in [0, 1]. Drawn once
            from a Beta or Normal distribution. Never changes.
        initial_followers: Starting follower count from a power-law
            distribution. Represents pre-existing social capital.
        consistency: Std dev of noise added to true_quality when generating
            content. Low = consistent output, high = variable.
        content_category: Which category this creator produces in.
        history_score: Rolling score the algorithm uses to represent this
            creator's track record. Updated each timestep. Starts at 0.
        current_followers: Current follower count. Starts equal to
            initial_followers, may change during simulation.
    """
    creator_id: int
    true_quality: float
    initial_followers: int
    consistency: float
    content_category: str
    history_score: float = 0.0
    current_followers: int = 0

    def __post_init__(self):
        if self.current_followers == 0:
            self.current_followers = self.initial_followers


def generate_creator_population(
    config: PopulationConfig, rng: Generator
) -> List[Creator]:
    """Generate the full creator population.

    Draws true_quality from either a Beta or truncated Normal distribution,
    initial followers from a Pareto distribution, consistency from a
    truncated Normal, and assigns categories uniformly at random.

    Args:
        config: Population configuration with distribution parameters.
        rng: Seeded random number generator.

    Returns:
        List of Creator objects, one per creator.

    Example:
        from src.config import PopulationConfig
        from src.utils import create_rng
        rng = create_rng(42)
        creators = generate_creator_population(PopulationConfig(), rng)
        print(f"Created {len(creators)} creators")
        print(f"Mean quality: {np.mean([c.true_quality for c in creators]):.3f}")
    """
    n = config.n_creators

    # --- Draw true quality ---
    # Beta(2, 5) gives a right-skewed distribution: most creators are
    # below-average, a few are excellent. Mean = a/(a+b) = 2/7 ≈ 0.29.
    if config.quality_distribution == "beta":
        qualities = sample_beta(
            rng, config.quality_beta_a, config.quality_beta_b, size=n
        )
    elif config.quality_distribution == "normal":
        qualities = sample_truncated_normal(
            rng, config.quality_normal_mu, config.quality_normal_sigma, size=n
        )
    else:
        raise ValueError(
            f"Unknown quality distribution: {config.quality_distribution}. "
            "Use 'beta' or 'normal'."
        )

    # --- Draw initial followers (power law) ---
    # Pareto with alpha=2, x_min=100 means most creators have ~100-300
    # followers, but a few have thousands. This matches empirical findings.
    followers = sample_pareto_followers(
        rng, config.follower_power_law_alpha, config.follower_min, size=n
    )

    # --- Draw consistency (content noise level) ---
    # Truncated Normal around 0.10 with std 0.03, clipped to [0.01, 0.5].
    # This means most creators vary by about ±10% around their true quality.
    consistencies = np.clip(
        rng.normal(config.consistency_mean, config.consistency_std, size=n),
        0.01,  # minimum: very consistent
        0.5,   # maximum: very variable
    )

    # --- Assign categories uniformly at random ---
    categories = rng.choice(config.categories, size=n)

    # --- Assemble Creator objects ---
    creators = []
    for i in range(n):
        creators.append(Creator(
            creator_id=i,
            true_quality=float(qualities[i]),
            initial_followers=int(followers[i]),
            consistency=float(consistencies[i]),
            content_category=str(categories[i]),
        ))

    return creators
