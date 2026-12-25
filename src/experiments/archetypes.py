"""Research-informed user archetypes for heterogeneous platform populations.

Defines 5 user archetypes grounded in HCI and RecSys literature, each with
characteristic algorithm weight preferences (alpha, beta, gamma):

- passive_consumer: Accept platform defaults, scroll passively (majority)
- quality_seeker: Actively seek high-quality content
- trend_follower: Chase viral/trending content, FOMO-driven
- niche_enthusiast: Deep category specialists, resist mainstream
- novelty_seeker: Want fresh, undiscovered content

Three mixture configurations model different platform types:
- western_social_media: Instagram/TikTok-like (60% passive)
- niche_platform: Substack/Medium-like (35% passive, 35% quality seekers)
- viral_platform: Early TikTok-like (25% trend followers)

Usage:
    from src.experiments.archetypes import make_archetype_generator, MIXTURE_CONFIGS

    generator = make_archetype_generator("niche_platform")
    engine = UserControlEngine(config, user_weight_generator=generator)
    collector = engine.run()
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np


@dataclass
class ArchetypeSpec:
    """Specification for a single user archetype.

    Attributes:
        name: Unique archetype identifier.
        alpha_center: Center of truncated normal for history weight.
        beta_center: Center of truncated normal for early signal weight.
        gamma_center: Center of truncated normal for quality weight.
        description: Human-readable description of the archetype's behaviour.
    """
    name: str
    alpha_center: float  # history weight
    beta_center: float   # early signal weight
    gamma_center: float  # quality weight
    description: str


# ---------------------------------------------------------------
# 5 archetypes based on HCI/RecSys literature
# ---------------------------------------------------------------
# Weight interpretation:
#   alpha = creator history (rich-get-richer / familiarity preference)
#   beta  = early engagement signal (trending / virality)
#   gamma = content quality (meritocratic)
#
# All centers sum to 1.0.

ARCHETYPES: Dict[str, ArchetypeSpec] = {
    "passive_consumer": ArchetypeSpec(
        "passive_consumer", 0.50, 0.20, 0.30,
        "Accept platform defaults, scroll passively",
    ),
    "quality_seeker": ArchetypeSpec(
        "quality_seeker", 0.10, 0.15, 0.75,
        "Actively seek high-quality content",
    ),
    "trend_follower": ArchetypeSpec(
        "trend_follower", 0.30, 0.55, 0.15,
        "Chase viral/trending content, FOMO-driven",
    ),
    "niche_enthusiast": ArchetypeSpec(
        "niche_enthusiast", 0.05, 0.25, 0.70,
        "Deep category specialists, resist mainstream",
    ),
    "novelty_seeker": ArchetypeSpec(
        "novelty_seeker", 0.05, 0.45, 0.50,
        "Want fresh, undiscovered content",
    ),
}


# ---------------------------------------------------------------
# 3 mixture configurations representing different platform types
# ---------------------------------------------------------------
# Values are archetype proportions (must sum to 1.0).

MIXTURE_CONFIGS: Dict[str, Dict[str, float]] = {
    "western_social_media": {  # Instagram/TikTok-like
        "passive_consumer": 0.60,
        "quality_seeker": 0.20,
        "trend_follower": 0.12,
        "niche_enthusiast": 0.05,
        "novelty_seeker": 0.03,
    },
    "niche_platform": {  # Substack/Medium-like
        "passive_consumer": 0.35,
        "quality_seeker": 0.35,
        "trend_follower": 0.08,
        "niche_enthusiast": 0.15,
        "novelty_seeker": 0.07,
    },
    "viral_platform": {  # Early TikTok-like
        "passive_consumer": 0.50,
        "quality_seeker": 0.10,
        "trend_follower": 0.25,
        "niche_enthusiast": 0.05,
        "novelty_seeker": 0.10,
    },
}


def generate_archetype_weights(
    n_users: int,
    mixture_config: Dict[str, float],
    rng: np.random.Generator,
    sigma: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Generate per-user weights based on archetype mixture.

    1. Assign each user to an archetype via multinomial sampling using
       the mixture proportions.
    2. Draw weights from truncated normal around the archetype center
       with standard deviation sigma.
    3. Clip to >= 0.01 to avoid zero weights, then renormalize so
       alpha + beta + gamma = 1.0 for each user.

    Args:
        n_users: Number of users to generate weights for.
        mixture_config: Mapping archetype_name -> proportion (sums to 1).
        rng: NumPy random generator for reproducibility.
        sigma: Standard deviation for the truncated normal perturbation.
            Default 0.05 gives moderate within-archetype variation.

    Returns:
        Tuple of (alpha_array, beta_array, gamma_array, archetype_labels)
        where the first three are shape (n_users,) float arrays and
        archetype_labels is a list of n_users strings.
    """
    archetype_names = list(mixture_config.keys())
    proportions = np.array([mixture_config[name] for name in archetype_names])

    # Normalize proportions in case they don't sum exactly to 1
    proportions = proportions / proportions.sum()

    # Step 1: Assign users to archetypes via multinomial
    counts = rng.multinomial(n_users, proportions)

    # Build label array and center arrays
    archetype_labels: List[str] = []
    alpha_centers = np.empty(n_users, dtype=np.float64)
    beta_centers = np.empty(n_users, dtype=np.float64)
    gamma_centers = np.empty(n_users, dtype=np.float64)

    idx = 0
    for name, count in zip(archetype_names, counts):
        spec = ARCHETYPES[name]
        for _ in range(count):
            archetype_labels.append(name)
            alpha_centers[idx] = spec.alpha_center
            beta_centers[idx] = spec.beta_center
            gamma_centers[idx] = spec.gamma_center
            idx += 1

    # Shuffle to avoid ordering effects
    perm = rng.permutation(n_users)
    archetype_labels = [archetype_labels[i] for i in perm]
    alpha_centers = alpha_centers[perm]
    beta_centers = beta_centers[perm]
    gamma_centers = gamma_centers[perm]

    # Step 2: Draw from truncated normal around centers
    alpha = alpha_centers + rng.normal(0, sigma, size=n_users)
    beta = beta_centers + rng.normal(0, sigma, size=n_users)
    gamma = gamma_centers + rng.normal(0, sigma, size=n_users)

    # Step 3: Clip to >= 0.01 and renormalize
    alpha = np.clip(alpha, 0.01, None)
    beta = np.clip(beta, 0.01, None)
    gamma = np.clip(gamma, 0.01, None)

    total = alpha + beta + gamma
    alpha /= total
    beta /= total
    gamma /= total

    return alpha, beta, gamma, archetype_labels


def make_archetype_generator(
    mixture_name: str,
    sigma: float = 0.05,
) -> Callable[[int, np.random.Generator], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Create a weight generator compatible with UserControlEngine.

    Returns a callable with signature (n_users, rng) -> (alpha, beta, gamma)
    that generates weights from the named mixture configuration. The
    archetype labels are not returned (the callable matches the
    WeightGenerator protocol), but can be recovered by calling
    generate_archetype_weights directly.

    Args:
        mixture_name: Key into MIXTURE_CONFIGS (e.g. "niche_platform").
        sigma: Standard deviation for within-archetype variation.

    Returns:
        Callable suitable for UserControlEngine's user_weight_generator.

    Raises:
        KeyError: If mixture_name not in MIXTURE_CONFIGS.
    """
    if mixture_name not in MIXTURE_CONFIGS:
        raise KeyError(
            f"Unknown mixture config '{mixture_name}'. "
            f"Available: {list(MIXTURE_CONFIGS.keys())}"
        )

    config = MIXTURE_CONFIGS[mixture_name]

    def generator(
        n_users: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        alpha, beta, gamma, _labels = generate_archetype_weights(
            n_users, config, rng, sigma=sigma
        )
        return alpha, beta, gamma

    return generator
