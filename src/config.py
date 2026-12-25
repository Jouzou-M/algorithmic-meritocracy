"""Configuration system for the simulation.

Three nested dataclasses define all tuneable parameters:
- AlgorithmConfig: the recommendation algorithm's weights (alpha, beta, gamma)
- PopulationConfig: creator/user population parameters (sizes, distributions)
- SimulationConfig: top-level config wrapping everything + run settings

Configs can be saved to / loaded from YAML files for experiment reproducibility.

Example usage:
    # Use defaults
    config = SimulationConfig()

    # Load from file
    config = SimulationConfig.from_yaml("config/presets/history_dominated.yaml")

    # Modify and save
    config.algorithm.alpha = 0.7
    config.save_yaml("config/my_experiment.yaml")
"""

from dataclasses import dataclass, field, asdict
from typing import List
import warnings
import yaml


@dataclass
class AlgorithmConfig:
    """Weights for the recommendation algorithm's visibility score.

    The algorithm computes:
        visibility_score = alpha * creator_history_score
                         + beta  * early_engagement_signal
                         + gamma * content_quality_signal
                         + noise

    These three weights (alpha, beta, gamma) are the primary experimental
    manipulation. The key insight: high alpha relative to gamma creates
    rich-get-richer dynamics; high gamma relative to alpha is meritocratic.

    Attributes:
        alpha: Weight on creator's historical engagement score.
            High alpha = rich-get-richer dynamics.
        beta: Weight on early engagement signal (small random sample).
            Captures viral potential detection.
        gamma: Weight on content quality signal (noisy estimate of true quality).
            High gamma = more meritocratic algorithm.
        noise_std: Standard deviation of noise added to algorithm's quality
            signal. Models the algorithm's imperfect quality detection.
        history_decay: Exponential moving average decay for creator history
            updates. Higher = slower moving average (more path dependence).
            0.9 gives ~10 timestep effective memory.
    """
    alpha: float = 0.5
    beta: float = 0.2
    gamma: float = 0.3
    noise_std: float = 0.1
    history_decay: float = 0.9


@dataclass
class PopulationConfig:
    """Parameters for generating creator and user populations.

    Attributes:
        n_creators: Number of content creators (~1,000).
        n_users: Number of platform users (~10,000).
        categories: Content categories available on the platform.
        quality_distribution: Which distribution for creator quality
            ('beta' or 'normal').
        quality_beta_a: Beta distribution alpha parameter. With a=2, b=5,
            most creators have below-average quality (right-skewed).
        quality_beta_b: Beta distribution beta parameter.
        quality_normal_mu: Normal distribution mean (if using normal).
        quality_normal_sigma: Normal distribution std (if using normal).
        follower_power_law_alpha: Exponent for Pareto distribution of
            initial followers. Empirically ~2.0 (Strauss et al. 2025).
        follower_min: Minimum follower count (Pareto x_m parameter).
        consistency_mean: Mean of creator consistency (content noise std dev).
            Lower = more consistent creator output.
        consistency_std: Std of the consistency distribution across creators.
        user_noise_mean: Mean noise level for user engagement decisions.
        user_noise_std: Std of noise levels across users.
    """
    n_creators: int = 1000
    n_users: int = 10000
    categories: List[str] = field(default_factory=lambda: [
        "comedy", "education", "music", "lifestyle", "tech"
    ])
    quality_distribution: str = "beta"
    quality_beta_a: float = 2.0
    quality_beta_b: float = 5.0
    quality_normal_mu: float = 0.4
    quality_normal_sigma: float = 0.15
    follower_power_law_alpha: float = 2.0
    follower_min: int = 100
    consistency_mean: float = 0.10
    consistency_std: float = 0.03
    user_noise_mean: float = 0.1
    user_noise_std: float = 0.02


@dataclass
class SimulationConfig:
    """Top-level configuration for the entire simulation.

    Nests AlgorithmConfig and PopulationConfig, plus run-level settings.

    Attributes:
        algorithm: Algorithm weight configuration.
        population: Population generation parameters.
        n_timesteps: Number of feedback loop iterations to run.
        random_seed: Seed for all random number generators.
        early_sample_fraction: Fraction of users used for early engagement
            signal (the beta component of the algorithm).
        attention_budget_per_user: Average number of content items shown
            to each user per timestep. Controls total visibility pool.
        experiment_name: Human-readable name for this run.
        output_dir: Where to save results.
    """
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    population: PopulationConfig = field(default_factory=PopulationConfig)
    n_timesteps: int = 100
    random_seed: int = 42
    early_sample_fraction: float = 0.01
    attention_budget_per_user: int = 10
    experiment_name: str = "default"
    output_dir: str = "output"
    # Engagement model parameters (previously hardcoded in simulation.py)
    engagement_base_rate: float = 0.3
    preference_boost: float = 2.0

    def validate(self) -> None:
        """Check config values are within sensible ranges.

        Raises AssertionError for invalid values, warns for suspicious ones.
        """
        assert self.population.n_creators > 0, "Need at least 1 creator"
        assert self.population.n_users > 0, "Need at least 1 user"
        assert self.n_timesteps > 0, "Need at least 1 timestep"
        assert 0 < self.early_sample_fraction < 1, (
            "early_sample_fraction must be between 0 and 1"
        )
        assert self.attention_budget_per_user > 0, (
            "attention_budget_per_user must be positive"
        )
        assert self.population.quality_distribution in ("beta", "normal"), (
            f"Unknown quality distribution: {self.population.quality_distribution}"
        )

        weight_sum = (
            self.algorithm.alpha
            + self.algorithm.beta
            + self.algorithm.gamma
        )
        if abs(weight_sum - 1.0) > 0.01:
            warnings.warn(
                f"Algorithm weights sum to {weight_sum:.3f}, not 1.0. "
                "Scores will be normalized but weights may be hard to interpret."
            )

    def save_yaml(self, path: str) -> None:
        """Serialize this config to a YAML file.

        Args:
            path: File path to write to.
        """
        import os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str) -> "SimulationConfig":
        """Load a config from a YAML file.

        Args:
            path: Path to the YAML file.

        Returns:
            A SimulationConfig instance with values from the file.
            Missing keys use default values.
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        if data is None:
            return cls()

        algo_data = data.pop("algorithm", {})
        pop_data = data.pop("population", {})

        return cls(
            algorithm=AlgorithmConfig(**algo_data),
            population=PopulationConfig(**pop_data),
            **data,
        )
