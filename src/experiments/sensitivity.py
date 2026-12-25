"""Sensitivity analysis experiments.

Two types of sensitivity analysis:
1. 2D alpha x gamma sweep: heatmap of MR across the algorithm weight space
2. Parameter robustness: vary engagement model parameters (base_rate,
   preference_boost, history_decay) to show findings are robust

Each analysis uses multiple seeds per configuration for statistical validity.
"""

import copy
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import SimulationConfig, AlgorithmConfig
from src.engine.simulation import SimulationEngine
from src.analysis.ground_truth import (
    compute_meritocracy_ratio,
    compute_quality_engagement_correlation,
    compute_visibility_engagement_correlation,
)
from src.analysis.replication_metrics import gini_coefficient
from src.analysis.regression import compute_variance_decomposition


def run_2d_alpha_gamma_sweep(
    alpha_values: Optional[List[float]] = None,
    gamma_values: Optional[List[float]] = None,
    seeds: Optional[List[int]] = None,
    n_timesteps: int = 50,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run 2D sweep over alpha x gamma, computing MR at final timestep.

    beta = 1 - alpha - gamma. Skips configs where beta < 0.

    Args:
        alpha_values: Alpha values to sweep. Default: 0.0 to 0.8 step 0.1.
        gamma_values: Gamma values to sweep. Default: 0.0 to 0.8 step 0.1.
        seeds: Random seeds per cell. Default: 5 seeds.
        n_timesteps: Timesteps per run.
        verbose: Print progress.

    Returns:
        DataFrame with columns: alpha, gamma, beta, seed,
        meritocracy_ratio, gini_engagement, quality_partial_r2, etc.
    """
    if alpha_values is None:
        alpha_values = [round(x * 0.1, 1) for x in range(9)]  # 0.0 to 0.8
    if gamma_values is None:
        gamma_values = [round(x * 0.1, 1) for x in range(9)]
    if seeds is None:
        seeds = list(range(42, 47))  # 5 seeds for speed

    final_t = n_timesteps - 1
    rows = []
    total_cells = sum(
        1 for a in alpha_values for g in gamma_values
        if round(1.0 - a - g, 2) >= 0
    )
    cell_idx = 0

    for alpha in alpha_values:
        for gamma in gamma_values:
            beta = round(1.0 - alpha - gamma, 2)
            if beta < 0:
                continue

            cell_idx += 1
            if verbose:
                print(f"  Cell {cell_idx}/{total_cells}: "
                      f"alpha={alpha}, gamma={gamma}, beta={beta}")

            for seed in seeds:
                config = SimulationConfig(
                    algorithm=AlgorithmConfig(
                        alpha=alpha, beta=beta, gamma=gamma
                    ),
                    n_timesteps=n_timesteps,
                    random_seed=seed,
                    experiment_name=f"2d_a{alpha}_g{gamma}_s{seed}",
                )

                engine = SimulationEngine(config)
                collector = engine.run()
                df = collector.to_dataframe()

                sub = df[df["timestep"] == final_t]
                mr = compute_meritocracy_ratio(df, final_t)
                gini = gini_coefficient(sub["engagement_received"].values)
                decomp = compute_variance_decomposition(df, final_t)

                rows.append({
                    "alpha": alpha,
                    "gamma": gamma,
                    "beta": beta,
                    "seed": seed,
                    "meritocracy_ratio": mr,
                    "gini_engagement": gini,
                    "quality_partial_r2": decomp.get("quality", 0),
                    "visibility_partial_r2": decomp.get("visibility", 0),
                    "shared_r2": decomp.get("shared", 0),
                    "total_engagement": sub["engagement_received"].sum(),
                })

    return pd.DataFrame(rows)


def run_parameter_robustness(
    param_sweeps: Optional[Dict[str, List[float]]] = None,
    seeds: Optional[List[int]] = None,
    n_timesteps: int = 50,
    verbose: bool = True,
) -> pd.DataFrame:
    """Vary engagement model parameters to test robustness.

    For each parameter, varies it across a range while holding others
    at defaults. Uses the balanced config as base.

    Args:
        param_sweeps: Dict mapping parameter name -> list of values.
            Default: engagement_base_rate, preference_boost, history_decay.
        seeds: Random seeds per value. Default: 5 seeds.
        n_timesteps: Timesteps per run.
        verbose: Print progress.

    Returns:
        DataFrame with columns: param_name, param_value, seed,
        meritocracy_ratio, gini_engagement, etc.
    """
    if param_sweeps is None:
        param_sweeps = {
            "engagement_base_rate": [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45],
            "preference_boost": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            "history_decay": [0.7, 0.8, 0.85, 0.9, 0.95],
        }
    if seeds is None:
        seeds = list(range(42, 47))  # 5 seeds

    final_t = n_timesteps - 1
    rows = []

    for param_name, values in param_sweeps.items():
        if verbose:
            print(f"\n  Sweeping {param_name}: {values}")

        for val in values:
            for seed in seeds:
                # Start from balanced config
                config = SimulationConfig(
                    algorithm=AlgorithmConfig(
                        alpha=0.33, beta=0.33, gamma=0.34
                    ),
                    n_timesteps=n_timesteps,
                    random_seed=seed,
                    experiment_name=f"robust_{param_name}_{val}_s{seed}",
                )

                # Set the parameter being varied
                if param_name == "engagement_base_rate":
                    config.engagement_base_rate = val
                elif param_name == "preference_boost":
                    config.preference_boost = val
                elif param_name == "history_decay":
                    config.algorithm.history_decay = val

                engine = SimulationEngine(config)
                collector = engine.run()
                df = collector.to_dataframe()

                sub = df[df["timestep"] == final_t]
                mr = compute_meritocracy_ratio(df, final_t)
                gini = gini_coefficient(sub["engagement_received"].values)

                rows.append({
                    "param_name": param_name,
                    "param_value": val,
                    "seed": seed,
                    "meritocracy_ratio": mr,
                    "gini_engagement": gini,
                    "total_engagement": sub["engagement_received"].sum(),
                    "quality_engagement_corr": compute_quality_engagement_correlation(df, final_t),
                })

    return pd.DataFrame(rows)
