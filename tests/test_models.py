"""Tests for data models and population generators."""

import numpy as np

from src.config import PopulationConfig
from src.utils import create_rng
from src.models.creator import Creator, generate_creator_population
from src.models.content import Content, generate_content
from src.models.user import User, generate_user_population


def test_creator_dataclass():
    """Creator should initialise with correct defaults."""
    c = Creator(
        creator_id=0,
        true_quality=0.5,
        initial_followers=100,
        consistency=0.1,
        content_category="comedy",
    )
    assert c.history_score == 0.0
    assert c.current_followers == 100  # Defaults to initial_followers


def test_generate_creator_population_size():
    """Should generate the configured number of creators."""
    config = PopulationConfig(n_creators=50)
    rng = create_rng(42)
    creators = generate_creator_population(config, rng)
    assert len(creators) == 50


def test_creator_quality_bounded():
    """All creator qualities should be in [0, 1]."""
    config = PopulationConfig(n_creators=500)
    rng = create_rng(42)
    creators = generate_creator_population(config, rng)
    qualities = [c.true_quality for c in creators]
    assert all(0.0 <= q <= 1.0 for q in qualities)


def test_creator_followers_positive():
    """All creators should have positive follower counts."""
    config = PopulationConfig(n_creators=500)
    rng = create_rng(42)
    creators = generate_creator_population(config, rng)
    followers = [c.initial_followers for c in creators]
    assert all(f >= config.follower_min for f in followers)


def test_creator_follower_distribution_heavy_tail():
    """Follower distribution should be heavy-tailed (max >> median)."""
    config = PopulationConfig(n_creators=1000)
    rng = create_rng(42)
    creators = generate_creator_population(config, rng)
    followers = [c.initial_followers for c in creators]
    median_f = np.median(followers)
    max_f = np.max(followers)
    # In a power law, the max should be much larger than the median
    assert max_f > 5 * median_f


def test_creator_quality_beta_right_skewed():
    """Beta(2,5) quality should have mean around 0.29."""
    config = PopulationConfig(n_creators=5000, quality_distribution="beta")
    rng = create_rng(42)
    creators = generate_creator_population(config, rng)
    mean_q = np.mean([c.true_quality for c in creators])
    # Beta(2,5) has theoretical mean = 2/7 ≈ 0.286
    assert 0.25 < mean_q < 0.33


def test_generate_content_per_creator():
    """Should generate exactly one content item per creator."""
    config = PopulationConfig(n_creators=50)
    rng = create_rng(42)
    creators = generate_creator_population(config, rng)
    contents = generate_content(creators, timestep=0, rng=rng)
    assert len(contents) == 50


def test_content_appeal_bounded():
    """Content intrinsic appeal should be in [0, 1]."""
    config = PopulationConfig(n_creators=500)
    rng = create_rng(42)
    creators = generate_creator_population(config, rng)
    contents = generate_content(creators, timestep=0, rng=rng)
    appeals = [c.intrinsic_appeal for c in contents]
    assert all(0.0 <= a <= 1.0 for a in appeals)


def test_content_inherits_creator_category():
    """Content category should match its creator's category."""
    config = PopulationConfig(n_creators=50)
    rng = create_rng(42)
    creators = generate_creator_population(config, rng)
    contents = generate_content(creators, timestep=0, rng=rng)
    creator_lookup = {c.creator_id: c for c in creators}
    for content in contents:
        assert content.category == creator_lookup[content.creator_id].content_category


def test_generate_user_population_size():
    """Should generate the configured number of users."""
    config = PopulationConfig(n_users=100)
    rng = create_rng(42)
    users = generate_user_population(config, rng)
    assert len(users) == 100


def test_user_preferences_cover_all_categories():
    """Every user should have a preference weight for every category."""
    config = PopulationConfig(n_users=50)
    rng = create_rng(42)
    users = generate_user_population(config, rng)
    for user in users:
        for cat in config.categories:
            assert cat in user.preference_weights


def test_user_preferences_sum_to_one():
    """User preference weights should approximately sum to 1.0 (Dirichlet)."""
    config = PopulationConfig(n_users=50)
    rng = create_rng(42)
    users = generate_user_population(config, rng)
    for user in users:
        total = sum(user.preference_weights.values())
        assert abs(total - 1.0) < 0.01


def test_reproducibility_with_same_seed():
    """Same seed should produce identical populations."""
    config = PopulationConfig(n_creators=50)
    rng1 = create_rng(42)
    rng2 = create_rng(42)
    creators1 = generate_creator_population(config, rng1)
    creators2 = generate_creator_population(config, rng2)
    for c1, c2 in zip(creators1, creators2):
        assert c1.true_quality == c2.true_quality
        assert c1.initial_followers == c2.initial_followers
