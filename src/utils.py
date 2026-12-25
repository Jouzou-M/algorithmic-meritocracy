"""Shared utility functions used across the simulation.

This module provides:
- Random number generator creation (for reproducibility)
- Value clipping
- Common distribution sampling helpers

Every function that uses randomness takes an `rng` parameter (a numpy
Generator object) rather than relying on global state. This ensures
reproducibility even when modules are imported in different orders.
"""

import numpy as np
from numpy.random import Generator


def create_rng(seed: int) -> Generator:
    """Create a seeded random number generator.

    Uses numpy's modern Generator API (not the legacy np.random.seed).
    Pass this rng to every function that needs randomness.

    Args:
        seed: Integer seed for reproducibility.

    Returns:
        A numpy Generator object.

    Example:
        rng = create_rng(42)
        values = rng.normal(0, 1, size=100)
    """
    return np.random.default_rng(seed)


def clip_01(value: float) -> float:
    """Clip a single value to the [0, 1] range.

    Args:
        value: Any float.

    Returns:
        The value clamped to [0.0, 1.0].
    """
    return max(0.0, min(1.0, value))


def clip_01_array(values: np.ndarray) -> np.ndarray:
    """Clip an array of values to the [0, 1] range.

    Args:
        values: NumPy array of floats.

    Returns:
        Array with all values clamped to [0.0, 1.0].
    """
    return np.clip(values, 0.0, 1.0)


def sample_beta(rng: Generator, a: float, b: float, size: int) -> np.ndarray:
    """Draw samples from a Beta distribution.

    We use Beta for creator quality because:
    - It's bounded to [0, 1], matching our quality scale
    - With a=2, b=5, it produces a right-skewed distribution where most
      creators are below-average quality and a few are excellent — matching
      the intuition that genuinely high-quality creators are rare
    - It's the conjugate prior for Bernoulli, which is convenient if we
      ever want to do Bayesian updating

    Args:
        rng: Seeded random number generator.
        a: Alpha parameter (shape). Higher = more weight on high values.
        b: Beta parameter (shape). Higher = more weight on low values.
        size: Number of samples to draw.

    Returns:
        Array of samples in [0, 1].
    """
    return rng.beta(a, b, size=size)


def sample_truncated_normal(
    rng: Generator, mu: float, sigma: float, size: int,
    low: float = 0.0, high: float = 1.0
) -> np.ndarray:
    """Draw samples from a truncated Normal distribution.

    Alternative to Beta for creator quality. Truncated to [low, high]
    via rejection sampling (simple and fast for our scale).

    Args:
        rng: Seeded random number generator.
        mu: Mean of the normal distribution.
        sigma: Standard deviation.
        size: Number of samples to draw.
        low: Lower bound (default 0.0).
        high: Upper bound (default 1.0).

    Returns:
        Array of samples in [low, high].
    """
    samples = np.empty(size)
    count = 0
    while count < size:
        batch = rng.normal(mu, sigma, size=size - count)
        valid = batch[(batch >= low) & (batch <= high)]
        samples[count:count + len(valid)] = valid
        count += len(valid)
    return samples


def sample_pareto_followers(
    rng: Generator, alpha: float, x_min: int, size: int
) -> np.ndarray:
    """Draw initial follower counts from a Pareto (power law) distribution.

    We use Pareto because empirical data shows creator followings follow
    a power law. Strauss et al. (2025) found alpha ≈ 2 for Instagram
    creator earnings, meaning a few creators have massive followings
    while most have very few.

    The Pareto distribution: P(X > x) = (x_min / x)^alpha for x >= x_min

    Args:
        rng: Seeded random number generator.
        alpha: Power law exponent. Lower alpha = heavier tail (more
            extreme inequality). Empirically ~2.0 for social media.
        x_min: Minimum follower count (the scale parameter).
        size: Number of samples to draw.

    Returns:
        Array of integer follower counts, each >= x_min.
    """
    # numpy's pareto gives samples from Pareto(alpha) with x_min=1,
    # so we scale by x_min and add x_min to shift
    raw = (rng.pareto(alpha, size=size) + 1) * x_min
    return raw.astype(int)
