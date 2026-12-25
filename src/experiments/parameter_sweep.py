"""Algorithm configuration sweep experiments.

Runs the simulation across multiple (alpha, beta, gamma) configurations
to show how the meritocracy ratio differs:
- History-dominated: alpha=0.7, beta=0.2, gamma=0.1 (rich-get-richer)
- Balanced: alpha=0.33, beta=0.33, gamma=0.33
- Quality-dominated: alpha=0.1, beta=0.2, gamma=0.7 (meritocratic)

Also supports a fine-grained sweep over alpha (with beta fixed) to
produce a continuous curve of meritocracy ratio vs algorithm weight.

Connects to Lecture 7: the sweep is essentially a sensitivity analysis
over the causal model's parameters. Each (alpha, gamma) configuration
changes the causal effect of history vs quality on engagement.
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import SimulationConfig, AlgorithmConfig
from src.engine.simulation import SimulationEngine
from src.analysis.replication_metrics import gini_coefficient
from src.analysis.ground_truth import (
    compute_meritocracy_ratio,
    compute_quality_engagement_correlation,
    compute_visibility_engagement_correlation,
)
from src.analysis.regression import compute_variance_decomposition


def load_preset_configs() -> List[SimulationConfig]:
    """Load the three preset configurations for the parameter sweep.

    Returns:
        List of [history_dominated, balanced, quality_dominated] configs.
    """
    presets = [
        "config/presets/history_dominated.yaml",
        "config/presets/balanced.yaml",
        "config/presets/quality_dominated.yaml",
    ]
    configs = []
    for path in presets:
        config = SimulationConfig.from_yaml(path)
        config.validate()
        configs.append(config)
    return configs


def run_parameter_sweep(
    configs: List[SimulationConfig],
) -> Dict[str, pd.DataFrame]:
    """Run the simulation across multiple configurations.

    Args:
        configs: List of SimulationConfig objects, one per experimental
            condition. Each should have a unique experiment_name.

    Returns:
        Dict mapping experiment_name -> simulation DataFrame.
    """
    results = {}
    for config in configs:
        name = config.experiment_name
        print(f"  Running: {name} (alpha={config.algorithm.alpha}, "
              f"beta={config.algorithm.beta}, gamma={config.algorithm.gamma})")

        start = time.time()
        engine = SimulationEngine(config)
        collector = engine.run()
        df = collector.to_dataframe()
        elapsed = time.time() - start

        print(f"    -> {len(df)} records in {elapsed:.1f}s")
        results[name] = df

    return results


def generate_alpha_sweep_configs(
    alpha_values: Optional[List[float]] = None,
    beta_fixed: float = 0.2,
    n_timesteps: int = 100,
    seed: int = 42,
) -> List[SimulationConfig]:
    """Generate configs for a fine-grained sweep over alpha.

    Varies alpha from 0.0 to 0.8 (with beta fixed), setting
    gamma = 1.0 - alpha - beta to keep weights summing to 1.

    This produces a continuous trade-off curve: as alpha increases,
    more weight on history (rich-get-richer); as alpha decreases,
    more weight on quality (meritocratic).

    Args:
        alpha_values: List of alpha values to sweep. Defaults to
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8].
        beta_fixed: Fixed beta value (early engagement weight).
        n_timesteps: Number of timesteps per simulation.
        seed: Base random seed (incremented per config for variety).

    Returns:
        List of SimulationConfig objects with varying alpha.
    """
    if alpha_values is None:
        alpha_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    configs = []
    for i, alpha in enumerate(alpha_values):
        gamma = round(1.0 - alpha - beta_fixed, 2)
        if gamma < 0:
            continue

        config = SimulationConfig(
            algorithm=AlgorithmConfig(
                alpha=alpha,
                beta=beta_fixed,
                gamma=gamma,
            ),
            n_timesteps=n_timesteps,
            random_seed=seed,  # same seed for fair comparison
            experiment_name=f"alpha_{alpha:.1f}",
        )
        configs.append(config)

    return configs


def compute_sweep_summary(
    sweep_results: Dict[str, pd.DataFrame],
    timestep: int = 99,
) -> pd.DataFrame:
    """Compute summary metrics for each sweep configuration.

    For each config, computes meritocracy ratio, Gini, correlations,
    and variance decomposition at the specified timestep.

    Args:
        sweep_results: Dict mapping config name -> simulation DataFrame.
        timestep: Which timestep to evaluate.

    Returns:
        DataFrame with one row per config and summary metric columns.
    """
    rows = []
    for name, df in sweep_results.items():
        sub = df[df["timestep"] == timestep]
        if len(sub) < 10:
            continue

        # Extract alpha from config name or compute it
        mr = compute_meritocracy_ratio(df, timestep)
        corr_qe = compute_quality_engagement_correlation(df, timestep)
        corr_ve = compute_visibility_engagement_correlation(df, timestep)
        gini = gini_coefficient(sub["engagement_received"].values)

        # Variance decomposition
        decomp = compute_variance_decomposition(df, timestep)
        quality_unique = decomp.get("quality", 0)
        visibility_unique = decomp.get("visibility", 0)
        history_unique = decomp.get("history", 0)

        # Total engagement
        total_engagement = sub["engagement_received"].sum()
        mean_engagement = sub["engagement_received"].mean()

        rows.append({
            "config_name": name,
            "meritocracy_ratio": mr,
            "quality_engagement_corr": corr_qe,
            "visibility_engagement_corr": corr_ve,
            "gini_engagement": gini,
            "quality_partial_r2": quality_unique,
            "visibility_partial_r2": visibility_unique,
            "history_partial_r2": history_unique,
            "total_engagement": total_engagement,
            "mean_engagement": mean_engagement,
        })

    return pd.DataFrame(rows)
