"""User data model and population generator.

Users consume content on the platform. Each user has preference weights
across content categories and a noise level controlling engagement
stochasticity.

CRITICAL DESIGN RULE: User engagement probability must NOT depend on
creator follower count or visibility. Users respond to content quality.
The recommendation algorithm controls who sees what. This separation
is what makes causal identification possible — if engagement depended
on popularity directly, we couldn't distinguish quality-driven from
visibility-driven engagement.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from numpy.random import Generator

from src.config import PopulationConfig


@dataclass
class User:
    """A user who consumes content on the platform.

    Engagement probability when shown content is:
        P(engage) = f(content.intrinsic_appeal, preference_match, noise)

    Note: NO reference to creator follower count or visibility.
    Users respond to quality; the algorithm controls visibility.

    Attributes:
        user_id: Unique identifier.
        preference_weights: Dict mapping category name to preference
            strength in [0, 1]. Higher = more likely to engage with
            that category.
        noise_level: Controls randomness in engagement decisions.
            Higher noise = more unpredictable user.
        algo_alpha: User's personal weight on creator history in the
            recommendation algorithm. Used in user-controlled experiments.
        algo_beta: User's personal weight on early engagement signal.
        algo_gamma: User's personal weight on content quality signal.
        archetype: Label for the user's weight profile (e.g., 'quality_seeker').
        satisfaction_ema: Exponential moving average of user satisfaction,
            updated each timestep in user-control experiments.
        satisfaction_type: What this user optimises for in adaptive
            experiments. One of 'engagement', 'novelty', 'niche', 'balanced'.
            Determines how satisfaction is computed and how weights adapt.
    """
    user_id: int
    preference_weights: Dict[str, float] = field(default_factory=dict)
    noise_level: float = 0.1
    algo_alpha: Optional[float] = None
    algo_beta: Optional[float] = None
    algo_gamma: Optional[float] = None
    archetype: Optional[str] = None
    satisfaction_ema: float = 0.0
    satisfaction_type: str = "engagement"


def generate_user_population(
    config: PopulationConfig, rng: Generator
) -> List[User]:
    """Generate the full user population with random preferences.

    Each user gets preference weights drawn from a Dirichlet distribution
    (which produces vectors that sum to 1, representing a probability
    distribution over categories). We then scale by a random "engagement
    intensity" factor so some users are more active than others.

    Why Dirichlet: It naturally produces categorical preference distributions.
    With a symmetric alpha of 1.0, preferences are uniformly distributed
    over the simplex — some users strongly prefer one category, others
    are generalists. Higher alpha would make everyone more generalist.

    Args:
        config: Population configuration.
        rng: Seeded random number generator.

    Returns:
        List of User objects, one per user.

    Example:
        users = generate_user_population(PopulationConfig(), rng)
        print(f"Created {len(users)} users")
        print(f"User 0 preferences: {users[0].preference_weights}")
    """
    n = config.n_users
    categories = config.categories
    n_categories = len(categories)

    # Draw preference vectors from Dirichlet(1, 1, ..., 1)
    # Each row sums to 1 — represents how much each user likes each category
    preference_matrix = rng.dirichlet(
        np.ones(n_categories), size=n
    )

    # Draw noise levels from a truncated Normal
    noise_levels = np.clip(
        rng.normal(config.user_noise_mean, config.user_noise_std, size=n),
        0.01,  # minimum noise (nearly deterministic)
        0.5,   # maximum noise (very random)
    )

    # Assemble User objects
    users = []
    for i in range(n):
        prefs = {
            cat: float(preference_matrix[i, j])
            for j, cat in enumerate(categories)
        }
        users.append(User(
            user_id=i,
            preference_weights=prefs,
            noise_level=float(noise_levels[i]),
        ))

    return users
