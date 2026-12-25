"""Weight distribution generators for user-controlled recommendation experiments.

Each generator produces per-user algorithm weights (alpha, beta, gamma) that
control the balance between creator history, early engagement signals, and
content quality in each user's personal feed.

All generators have the signature:
    (n_users: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]

The returned arrays (alpha, beta, gamma) each have shape (n_users,) and
represent the three algorithm weights. For each user, alpha + beta + gamma
should ideally sum to 1 (though the system works with unnormalized weights too).

Distributions:
    platform_default: All users get the same weights (status quo).
    all_quality: Everyone maximises quality signal.
    all_history: Everyone maximises history signal (rich-get-richer).
    uniform_random: Users choose uniformly at random over the simplex.
    quality_biased: Users tend to prefer quality but with variation.
    discovery_biased: Users prefer quality and early signals (discovery).
    bimodal: Population split between history-lovers and quality-lovers.
"""

from typing import Callable, Dict, Tuple

import numpy as np


# Type alias for weight generator functions
WeightGenerator = Callable[
    [int, np.random.Generator],
    Tuple[np.ndarray, np.ndarray, np.ndarray],
]


def platform_default(
    n_users: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All users get the standard platform weights (0.5, 0.2, 0.3).

    This is the baseline: no user control. Every user sees the same
    algorithm behaviour as the original SimulationEngine.

    Returns:
        (alpha, beta, gamma) arrays, all constant.
    """
    alpha = np.full(n_users, 0.5)
    beta = np.full(n_users, 0.2)
    gamma = np.full(n_users, 0.3)
    return alpha, beta, gamma


def all_quality(
    n_users: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All users maximise quality signal: (0.1, 0.2, 0.7).

    Represents a population that collectively values content quality
    over creator fame. Early signal weight stays at 0.2 as a useful
    discovery mechanism.

    Returns:
        (alpha, beta, gamma) arrays, all constant.
    """
    alpha = np.full(n_users, 0.1)
    beta = np.full(n_users, 0.2)
    gamma = np.full(n_users, 0.7)
    return alpha, beta, gamma


def all_history(
    n_users: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All users maximise history signal: (0.7, 0.2, 0.1).

    Represents a population that collectively prefers established
    creators. This should produce the strongest rich-get-richer
    dynamics and serve as a worst-case comparison.

    Returns:
        (alpha, beta, gamma) arrays, all constant.
    """
    alpha = np.full(n_users, 0.7)
    beta = np.full(n_users, 0.2)
    gamma = np.full(n_users, 0.1)
    return alpha, beta, gamma


def uniform_random(
    n_users: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each user draws weights uniformly from the 3-simplex.

    Uses Dirichlet([1, 1, 1]) which gives the uniform distribution
    over the probability simplex. Maximum heterogeneity: some users
    care mostly about quality, others about history, others about
    early signals.

    Returns:
        (alpha, beta, gamma) arrays from Dirichlet(1,1,1).
    """
    weights = rng.dirichlet([1, 1, 1], size=n_users)
    return weights[:, 0], weights[:, 1], weights[:, 2]


def quality_biased(
    n_users: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Users tend to prefer quality, with natural variation.

    Uses Dirichlet([1, 1, 4]) so gamma (quality) has 4x the
    concentration of the other components. Mean weights are
    approximately (1/6, 1/6, 4/6) = (0.17, 0.17, 0.67).

    Models a population where most users opt for quality-focused
    feeds but with individual variation in how strongly.

    Returns:
        (alpha, beta, gamma) arrays from Dirichlet(1,1,4).
    """
    weights = rng.dirichlet([1, 1, 4], size=n_users)
    return weights[:, 0], weights[:, 1], weights[:, 2]


def discovery_biased(
    n_users: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Users prefer quality and early signals (discovery).

    Uses Dirichlet([0.5, 2, 4]) so gamma (quality) is dominant and
    beta (early signal / discovery) is secondary. Alpha (history)
    is deprioritized.

    Mean weights: approximately (0.5/6.5, 2/6.5, 4/6.5) = (0.08, 0.31, 0.62).

    Models a discovery-oriented population that values quality but
    also wants to find new trending content.

    Returns:
        (alpha, beta, gamma) arrays from Dirichlet(0.5, 2, 4).
    """
    weights = rng.dirichlet([0.5, 2, 4], size=n_users)
    return weights[:, 0], weights[:, 1], weights[:, 2]


def bimodal(
    n_users: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Population split: 50% history-focused, 50% quality-focused.

    First half drawn from Dirichlet([5, 1, 1]) — history-dominant.
    Second half drawn from Dirichlet([1, 1, 5]) — quality-dominant.
    The combined population is shuffled to avoid ordering effects.

    Models a polarised platform where some users prefer familiar
    creators and others seek quality content.

    Returns:
        (alpha, beta, gamma) arrays with bimodal distribution.
    """
    n_history = n_users // 2
    n_quality = n_users - n_history

    # History-focused group: Dirichlet([5, 1, 1])
    # Mean: (5/7, 1/7, 1/7) ~ (0.71, 0.14, 0.14)
    history_weights = rng.dirichlet([5, 1, 1], size=n_history)

    # Quality-focused group: Dirichlet([1, 1, 5])
    # Mean: (1/7, 1/7, 5/7) ~ (0.14, 0.14, 0.71)
    quality_weights = rng.dirichlet([1, 1, 5], size=n_quality)

    # Combine and shuffle
    all_weights = np.vstack([history_weights, quality_weights])
    rng.shuffle(all_weights)

    return all_weights[:, 0], all_weights[:, 1], all_weights[:, 2]


# ---------------------------------------------------------------
# Registry of all distributions
# ---------------------------------------------------------------

DISTRIBUTIONS: Dict[str, WeightGenerator] = {
    "platform_default": platform_default,
    "all_quality": all_quality,
    "all_history": all_history,
    "uniform_random": uniform_random,
    "quality_biased": quality_biased,
    "discovery_biased": discovery_biased,
    "bimodal": bimodal,
}
