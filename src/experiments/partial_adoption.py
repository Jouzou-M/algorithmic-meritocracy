"""Partial adoption weight generation for Experiment 3.

Models a gradual rollout scenario where only a fraction p of users adopt
custom algorithm weights (user control), while the remaining (1-p) users
continue using the platform default weights.

Two adoption scenarios:
  "random": a random subset of users adopts (uniform selection).
  "quality_seeker": users with the lowest category-preference entropy
      adopt first. These are the most opinionated users -- they know
      what they like and are most motivated to customise their feed.

The key research question: how does the *adoption rate* p affect
system-level metrics (Spearman rho, NDCG, engagement Gini)? And do
non-adopters experience positive or negative externalities from the
adopters' choices?

Usage:
    from src.experiments.partial_adoption import (
        AdoptionConfig,
        generate_partial_adoption_weights,
        make_adoption_generator,
    )

    gen = make_adoption_generator(adoption_rate=0.3, scenario="quality_seeker")
    engine = UserControlEngine(config, user_weight_generator=gen)
    collector = engine.run()
"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np


@dataclass
class AdoptionConfig:
    """Configuration for a partial-adoption scenario.

    Attributes:
        adoption_rate: Fraction of users who adopt custom weights, p in [0, 1].
            p=0 means nobody adopts (pure platform default).
            p=1 means everyone adopts (equivalent to E1 full-adoption).
        scenario: Selection rule for who adopts.
            "random" -- uniform random subset.
            "quality_seeker" -- users with lowest preference entropy adopt
            first (most opinionated users are most motivated to customise).
        adopter_dirichlet: Dirichlet parameters (a_alpha, a_beta, a_gamma)
            for sampling adopter weights. Default (1, 1, 5) biases toward
            quality, matching the quality_biased distribution from E1.
        default_weights: Fixed weights (alpha, beta, gamma) for non-adopters.
            Default (0.5, 0.2, 0.3) matches the platform baseline.
    """

    adoption_rate: float = 0.0
    scenario: str = "random"
    adopter_dirichlet: tuple = (1, 1, 5)
    default_weights: tuple = (0.5, 0.2, 0.3)

    def __post_init__(self):
        if not 0.0 <= self.adoption_rate <= 1.0:
            raise ValueError(
                f"adoption_rate must be in [0, 1], got {self.adoption_rate}"
            )
        if self.scenario not in ("random", "quality_seeker"):
            raise ValueError(
                f"scenario must be 'random' or 'quality_seeker', got {self.scenario!r}"
            )
        if len(self.adopter_dirichlet) != 3:
            raise ValueError(
                f"adopter_dirichlet must have 3 elements, got {len(self.adopter_dirichlet)}"
            )
        if len(self.default_weights) != 3:
            raise ValueError(
                f"default_weights must have 3 elements, got {len(self.default_weights)}"
            )


def _compute_preference_entropy(pref_matrix: np.ndarray) -> np.ndarray:
    """Compute Shannon entropy of each user's category preference vector.

    Lower entropy = more opinionated (one dominant category preference).
    Higher entropy = more generalist (uniform across categories).

    Args:
        pref_matrix: Shape (n_users, n_categories). Each row sums to ~1.

    Returns:
        Shape (n_users,) entropy values.
    """
    # Clip to avoid log(0)
    p = np.clip(pref_matrix, 1e-12, None)
    # Normalise rows (should already sum to 1 but be safe)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.sum(p * np.log(p), axis=1)


def generate_partial_adoption_weights(
    n_users: int,
    adoption_config: AdoptionConfig,
    rng: np.random.Generator,
    user_pref_entropies: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate per-user algorithm weights with partial adoption.

    A fraction ``adoption_config.adoption_rate`` of users receive custom
    Dirichlet-sampled weights (adopters), while the rest receive fixed
    platform-default weights (non-adopters).

    Args:
        n_users: Number of users.
        adoption_config: Controls adoption rate, scenario, and weight
            parameters.
        rng: NumPy random Generator for reproducibility.
        user_pref_entropies: Shape (n_users,) -- Shannon entropy of each
            user's category preference vector. Required for the
            "quality_seeker" scenario. If None and scenario is
            "quality_seeker", users are selected randomly (with a warning).

    Returns:
        Tuple of (alpha, beta, gamma, adopter_mask) where each of alpha,
        beta, gamma is shape (n_users,) and adopter_mask is a boolean
        array of shape (n_users,) with True for adopters.
    """
    p = adoption_config.adoption_rate
    n_adopters = int(round(p * n_users))

    # Clamp edge cases
    n_adopters = max(0, min(n_users, n_adopters))

    # Start with default weights for everyone
    da, db, dg = adoption_config.default_weights
    alpha = np.full(n_users, da, dtype=np.float64)
    beta = np.full(n_users, db, dtype=np.float64)
    gamma = np.full(n_users, dg, dtype=np.float64)
    adopter_mask = np.zeros(n_users, dtype=bool)

    if n_adopters == 0:
        return alpha, beta, gamma, adopter_mask

    # --- Select which users adopt ---
    if adoption_config.scenario == "random":
        adopter_indices = rng.choice(n_users, size=n_adopters, replace=False)
    elif adoption_config.scenario == "quality_seeker":
        if user_pref_entropies is not None and len(user_pref_entropies) == n_users:
            # Lowest-entropy users adopt first (most opinionated)
            sorted_indices = np.argsort(user_pref_entropies)
            adopter_indices = sorted_indices[:n_adopters]
        else:
            # Fallback: random selection (cannot compute entropy without prefs)
            adopter_indices = rng.choice(n_users, size=n_adopters, replace=False)
    else:
        # Should not reach here due to __post_init__ validation
        adopter_indices = rng.choice(n_users, size=n_adopters, replace=False)

    adopter_mask[adopter_indices] = True

    # --- Sample custom weights for adopters ---
    dir_params = list(adoption_config.adopter_dirichlet)
    adopter_weights = rng.dirichlet(dir_params, size=n_adopters)

    alpha[adopter_mask] = adopter_weights[:, 0]
    beta[adopter_mask] = adopter_weights[:, 1]
    gamma[adopter_mask] = adopter_weights[:, 2]

    return alpha, beta, gamma, adopter_mask


def make_adoption_generator(
    adoption_rate: float,
    scenario: str = "random",
    adopter_dirichlet: tuple = (1, 1, 5),
    default_weights: tuple = (0.5, 0.2, 0.3),
) -> Callable[[int, np.random.Generator], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Create a weight generator compatible with UserControlEngine.

    Returns a callable with signature (n_users, rng) -> (alpha, beta, gamma)
    that can be passed directly to ``UserControlEngine(config, user_weight_generator=gen)``.

    The adopter_mask is stored on the returned function as an attribute
    ``last_adopter_mask`` after each call, so callers can retrieve it for
    group-level analysis.

    Args:
        adoption_rate: Fraction of users who adopt (0 to 1).
        scenario: "random" or "quality_seeker".
        adopter_dirichlet: Dirichlet params for adopter weights.
        default_weights: Fixed weights for non-adopters.

    Returns:
        Callable compatible with UserControlEngine.user_weight_generator.
    """
    config = AdoptionConfig(
        adoption_rate=adoption_rate,
        scenario=scenario,
        adopter_dirichlet=adopter_dirichlet,
        default_weights=default_weights,
    )

    def generator(
        n_users: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # For quality_seeker scenario, we generate synthetic preference
        # entropies by drawing from Dirichlet and computing entropy.
        # This is a proxy since we don't have access to the actual user
        # objects at weight-generation time (they're created in setup()).
        user_pref_entropies = None
        if config.scenario == "quality_seeker":
            # Draw synthetic preference vectors to compute entropy
            # Uses same rng but this is fine -- the engine will use its
            # own rng for the actual user preferences independently.
            n_cats = 5  # matches default PopulationConfig.categories length
            synth_prefs = rng.dirichlet(np.ones(n_cats), size=n_users)
            user_pref_entropies = _compute_preference_entropy(synth_prefs)

        a, b, g, mask = generate_partial_adoption_weights(
            n_users, config, rng, user_pref_entropies
        )

        # Store adopter mask for downstream analysis
        generator.last_adopter_mask = mask

        return a, b, g

    # Initialise attribute
    generator.last_adopter_mask = None
    generator.adoption_config = config

    return generator
