"""Tests for the configuration system."""

import os
import tempfile

from src.config import AlgorithmConfig, PopulationConfig, SimulationConfig


def test_default_config_creation():
    """Default SimulationConfig should have sensible values."""
    config = SimulationConfig()
    assert config.population.n_creators == 1000
    assert config.population.n_users == 10000
    assert config.n_timesteps == 100
    assert config.random_seed == 42
    assert config.algorithm.alpha == 0.5


def test_config_validation_passes():
    """Default config should pass validation."""
    config = SimulationConfig()
    config.validate()  # Should not raise


def test_config_validation_warns_on_weight_sum():
    """Weights not summing to 1.0 should produce a warning."""
    import warnings
    config = SimulationConfig()
    config.algorithm.alpha = 0.5
    config.algorithm.beta = 0.5
    config.algorithm.gamma = 0.5  # Sum = 1.5
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        config.validate()
        assert len(w) == 1
        assert "sum to" in str(w[0].message)


def test_config_yaml_round_trip():
    """Config should survive save → load round trip."""
    config = SimulationConfig(
        experiment_name="test_round_trip",
        n_timesteps=50,
    )
    config.algorithm.alpha = 0.7

    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False, mode="w") as f:
        path = f.name

    try:
        config.save_yaml(path)
        loaded = SimulationConfig.from_yaml(path)

        assert loaded.experiment_name == "test_round_trip"
        assert loaded.n_timesteps == 50
        assert loaded.algorithm.alpha == 0.7
        assert loaded.population.n_creators == 1000  # Default preserved
    finally:
        os.unlink(path)


def test_config_from_preset_yaml():
    """Loading a preset YAML should override the relevant fields."""
    config = SimulationConfig.from_yaml("config/presets/history_dominated.yaml")
    assert config.algorithm.alpha == 0.7
    assert config.algorithm.gamma == 0.1
    assert config.experiment_name == "history_dominated"


def test_algorithm_config_defaults():
    """AlgorithmConfig defaults should sum to 1.0."""
    algo = AlgorithmConfig()
    total = algo.alpha + algo.beta + algo.gamma
    assert abs(total - 1.0) < 0.01


def test_population_config_categories():
    """PopulationConfig should have 5 default categories."""
    pop = PopulationConfig()
    assert len(pop.categories) == 5
    assert "comedy" in pop.categories
