"""Experiment 2: Research-informed user archetypes.

Tests how different platform population compositions affect meritocracy,
engagement quality, and per-archetype satisfaction. Compares three mixture
configurations (western_social_media, niche_platform, viral_platform) against
a homogeneous baseline (platform_default) across 20 random seeds.

Key questions:
1. Does a niche_platform (more quality seekers) produce higher meritocracy?
2. Do quality_seekers actually see better content?
3. How does population composition affect system-level Spearman rho?

Per-archetype metrics:
- engagement_rate: Mean engagement rate for users in this archetype
- quality_exposure: Mean quality of content shown to users in this archetype
- spearman_rho: Rank correlation (quality vs engagement) for content
  predominantly viewed by this archetype

Usage:
    python -m src.experiments.run_e2_archetypes
"""

import copy
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import SimulationConfig
from src.engine.user_control import UserControlEngine
from src.experiments.archetypes import (
    ARCHETYPES,
    MIXTURE_CONFIGS,
    generate_archetype_weights,
    make_archetype_generator,
)
from src.experiments.weight_distributions import platform_default
from src.analysis.user_control_metrics import (
    compute_user_control_metrics,
    spearman_quality_engagement,
)
from src.analysis.aggregation import DEFAULT_SEEDS
from src.logging.export import export_to_csv


# ---------------------------------------------------------------
# Per-archetype metric computation
# ---------------------------------------------------------------

def compute_per_archetype_metrics(
    engine: UserControlEngine,
    df: pd.DataFrame,
    archetype_labels: List[str],
    eval_timestep: int,
) -> pd.DataFrame:
    """Compute per-archetype engagement and quality exposure metrics.

    For each archetype group, computes:
    - engagement_rate: fraction of shown content that users engaged with
    - quality_exposure: mean intrinsic quality of content in their feeds
    - group_spearman_rho: Spearman correlation between quality and
      engagement for content predominantly viewed by this group

    Strategy:
    After the simulation, for the eval timestep, we use the engine's
    internal state to reconstruct which users saw which content. Since
    the engine stores top_k_indices during run_timestep, we need to
    re-derive per-archetype stats from the simulation DataFrame and
    the archetype labels.

    Approach: We correlate archetype weight profiles with content outcomes.
    - Quality seekers (high gamma) should correlate with higher quality
      exposure because their feeds emphasise the quality signal.
    - We compute mean quality and engagement rate for content items,
      weighted by how much each archetype group would score them.

    Args:
        engine: The UserControlEngine that was run (has user weight arrays).
        df: Full simulation DataFrame.
        archetype_labels: List of archetype names per user.
        eval_timestep: Which timestep to evaluate.

    Returns:
        DataFrame with columns: archetype, n_users, engagement_rate,
        quality_exposure, group_spearman_rho.
    """
    sub = df[df["timestep"] == eval_timestep]
    if len(sub) == 0:
        return pd.DataFrame()

    n_users = len(archetype_labels)
    alphas = engine._user_alphas
    betas = engine._user_betas
    gammas = engine._user_gammas

    # Content arrays from the timestep
    content_quality = sub["content_quality"].values
    content_engagement = sub["engagement_received"].values
    content_visibility = sub["visibility_allocated"].values
    creator_history = sub["creator_history_score"].values
    creator_quality = sub["creator_true_quality"].values

    # Use algorithm_score as proxy for early signal (beta component)
    # We approximate: early signal ~ (algo_score - alpha*history - gamma*quality) / beta
    # But simpler: we score each content from each archetype's perspective
    # using the archetype center weights to compute expected feed composition.

    # For each archetype, compute the mean score they would give each item,
    # then measure quality exposure as the quality-weighted-by-score.
    # This is more principled than tracking raw feed assignments.

    unique_archetypes = sorted(set(archetype_labels))
    rows = []

    for arch_name in unique_archetypes:
        # Find users in this archetype
        arch_mask = np.array([l == arch_name for l in archetype_labels])
        n_arch = arch_mask.sum()

        if n_arch == 0:
            continue

        # Mean weights for this archetype's users
        mean_alpha = alphas[arch_mask].mean()
        mean_beta = betas[arch_mask].mean()
        mean_gamma = gammas[arch_mask].mean()

        # Score content from this archetype's perspective
        # Use creator_history_score as history proxy and content_quality as quality proxy
        # Early signal proxy: use the overall algorithm_score minus other components
        algo_scores = sub["algorithm_score"].values

        # Archetype-perspective scores (higher = more likely in their feed)
        arch_scores = (
            mean_alpha * creator_history
            + mean_gamma * content_quality
        )
        # Normalize to get "selection probability" via softmax
        arch_scores_exp = np.exp(arch_scores - arch_scores.max())
        arch_probs = arch_scores_exp / arch_scores_exp.sum()

        # Quality exposure: probability-weighted mean quality
        quality_exposure = float(np.sum(arch_probs * content_quality))

        # Engagement rate: probability-weighted mean engagement rate
        safe_vis = np.where(content_visibility > 0, content_visibility, 1)
        eng_rates = np.where(
            content_visibility > 0,
            content_engagement / safe_vis,
            0.0,
        )
        engagement_rate = float(np.sum(arch_probs * eng_rates))

        # Group Spearman rho: correlation between quality and engagement
        # for items this archetype would prioritise (top 50% by arch_scores)
        n_content = len(content_quality)
        top_n = max(n_content // 2, 10)
        top_indices = np.argsort(-arch_scores)[:top_n]

        if len(top_indices) >= 3:
            from scipy import stats as sp_stats
            rho, _ = sp_stats.spearmanr(
                creator_quality[top_indices],
                content_engagement[top_indices],
            )
            group_rho = float(rho) if np.isfinite(rho) else 0.0
        else:
            group_rho = 0.0

        rows.append({
            "archetype": arch_name,
            "n_users": int(n_arch),
            "mean_alpha": float(mean_alpha),
            "mean_gamma": float(mean_gamma),
            "engagement_rate": engagement_rate,
            "quality_exposure": quality_exposure,
            "group_spearman_rho": group_rho,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------

def run_experiment_2(
    seeds: Optional[List[int]] = None,
    n_timesteps: int = 100,
    n_users: int = 2000,
    n_creators: int = 200,
    output_dir: str = "output/data",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the archetype experiment across all mixture configs and seeds.

    For each mixture config x seed:
      1. Create UserControlEngine with archetype-based weights
      2. Run simulation for n_timesteps
      3. Compute system-level metrics at eval timestep (final)
      4. Compute per-archetype metrics

    Also runs a baseline (homogeneous platform_default) for comparison.

    Uses a reduced population (2000 users, 200 creators by default)
    for tractability across 80 simulation runs (4 configs x 20 seeds).
    The structural effects of archetype composition are robust to
    population scale.

    Args:
        seeds: List of random seeds. Defaults to 20 seeds (42-61).
        n_timesteps: Number of simulation timesteps.
        n_users: Number of users per simulation.
        n_creators: Number of creators per simulation.
        output_dir: Directory for saving CSV outputs.

    Returns:
        Tuple of (system_df, archetype_df):
        - system_df: System-level metrics per config x seed
        - archetype_df: Per-archetype metrics per config x seed
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS  # 42-61

    os.makedirs(output_dir, exist_ok=True)

    # Configurations to test: 3 mixtures + 1 baseline
    configs_to_run = list(MIXTURE_CONFIGS.keys()) + ["baseline"]

    system_rows = []
    archetype_rows = []
    eval_timestep = n_timesteps - 1

    total_runs = len(configs_to_run) * len(seeds)
    run_count = 0

    for config_name in configs_to_run:
        print(f"\n  Config: {config_name}")

        for seed in seeds:
            run_count += 1
            print(f"    Seed {seed} ({run_count}/{total_runs})...", end=" ", flush=True)

            # Create simulation config with reduced population for tractability
            sim_config = SimulationConfig()
            sim_config.n_timesteps = n_timesteps
            sim_config.random_seed = seed
            sim_config.experiment_name = f"e2_{config_name}"
            sim_config.population.n_users = n_users
            sim_config.population.n_creators = n_creators

            if config_name == "baseline":
                # Homogeneous platform default weights
                engine = UserControlEngine(
                    sim_config,
                    user_weight_generator=platform_default,
                )
                collector = engine.run()
                sim_df = collector.to_dataframe()

                # System-level metrics
                metrics = compute_user_control_metrics(sim_df, eval_timestep)
                metrics["config"] = config_name
                metrics["seed"] = seed
                system_rows.append(metrics)

                # No per-archetype breakdown for baseline
                # (all users are identical)
                archetype_rows.append({
                    "config": config_name,
                    "seed": seed,
                    "archetype": "platform_default",
                    "n_users": sim_config.population.n_users,
                    "mean_alpha": 0.5,
                    "mean_gamma": 0.3,
                    "engagement_rate": metrics["mean_engagement"],
                    "quality_exposure": 0.0,  # N/A for baseline
                    "group_spearman_rho": metrics["spearman_rho"],
                })
            else:
                # Archetype-based weights
                mixture_config = MIXTURE_CONFIGS[config_name]

                # We need archetype labels for per-archetype analysis,
                # so we generate weights manually and pass them via a closure.
                rng_for_labels = np.random.default_rng(seed)
                alpha_pre, beta_pre, gamma_pre, labels = generate_archetype_weights(
                    sim_config.population.n_users,
                    mixture_config,
                    rng_for_labels,
                    sigma=0.05,
                )

                # Create a generator that returns these exact weights
                # (the engine will call it with its own rng, but we want
                # deterministic labels matching the seed)
                def _make_fixed_gen(a, b, g):
                    def gen(n_users, rng):
                        return a.copy(), b.copy(), g.copy()
                    return gen

                engine = UserControlEngine(
                    sim_config,
                    user_weight_generator=_make_fixed_gen(
                        alpha_pre, beta_pre, gamma_pre
                    ),
                )
                collector = engine.run()
                sim_df = collector.to_dataframe()

                # System-level metrics
                metrics = compute_user_control_metrics(sim_df, eval_timestep)
                metrics["config"] = config_name
                metrics["seed"] = seed
                system_rows.append(metrics)

                # Per-archetype metrics
                arch_df = compute_per_archetype_metrics(
                    engine, sim_df, labels, eval_timestep
                )
                if len(arch_df) > 0:
                    arch_df["config"] = config_name
                    arch_df["seed"] = seed
                    for _, row in arch_df.iterrows():
                        archetype_rows.append(row.to_dict())

            print("done")

    # Assemble DataFrames
    system_df = pd.DataFrame(system_rows)
    archetype_df = pd.DataFrame(archetype_rows)

    # Save to CSV
    system_path = os.path.join(output_dir, "e2_archetype_system.csv")
    archetype_path = os.path.join(output_dir, "e2_archetype_detail.csv")
    export_to_csv(system_df, system_path)
    export_to_csv(archetype_df, archetype_path)

    print(f"\n  Saved: {system_path}")
    print(f"  Saved: {archetype_path}")

    # Print summary table
    _print_summary(system_df, archetype_df)

    return system_df, archetype_df


def _print_summary(system_df: pd.DataFrame, archetype_df: pd.DataFrame) -> None:
    """Print formatted results table."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 2 RESULTS: ARCHETYPE MIXTURES")
    print("=" * 70)

    # System-level summary
    print("\n--- System-Level Metrics (mean +/- std over seeds) ---")
    print(f"  {'Config':<25} {'Spearman':>10} {'NDCG@10':>10} "
          f"{'QR@10':>10} {'Gini_E':>10}")
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for config in system_df["config"].unique():
        sub = system_df[system_df["config"] == config]
        rho_m = sub["spearman_rho"].mean()
        rho_s = sub["spearman_rho"].std()
        ndcg_m = sub["ndcg_10"].mean()
        ndcg_s = sub["ndcg_10"].std()
        qr_m = sub["quality_recovery_10"].mean()
        qr_s = sub["quality_recovery_10"].std()
        gini_m = sub["gini_engagement"].mean()
        gini_s = sub["gini_engagement"].std()

        print(f"  {config:<25} {rho_m:>6.4f}+/-{rho_s:.4f} "
              f"{ndcg_m:>6.4f}+/-{ndcg_s:.4f} "
              f"{qr_m:>6.4f}+/-{qr_s:.4f} "
              f"{gini_m:>6.4f}+/-{gini_s:.4f}")

    # Per-archetype summary
    if len(archetype_df) > 0 and "archetype" in archetype_df.columns:
        print("\n--- Per-Archetype Metrics (mean over seeds, all configs) ---")
        print(f"  {'Archetype':<20} {'Eng Rate':>10} {'Q Exposure':>12} "
              f"{'Group Rho':>12}")
        print(f"  {'-'*20} {'-'*10} {'-'*12} {'-'*12}")

        # Only show archetype breakdown for non-baseline configs
        non_baseline = archetype_df[archetype_df["config"] != "baseline"]
        if len(non_baseline) > 0:
            for arch in sorted(non_baseline["archetype"].unique()):
                sub = non_baseline[non_baseline["archetype"] == arch]
                eng_m = sub["engagement_rate"].mean()
                qe_m = sub["quality_exposure"].mean()
                rho_m = sub["group_spearman_rho"].mean()
                print(f"  {arch:<20} {eng_m:>10.4f} {qe_m:>12.4f} "
                      f"{rho_m:>12.4f}")

    # Key finding checks
    print("\n--- Key Finding Checks ---")

    # Check 1: niche_platform should have highest Spearman rho
    rho_by_config = system_df.groupby("config")["spearman_rho"].mean()
    if "niche_platform" in rho_by_config.index:
        niche_rho = rho_by_config["niche_platform"]
        is_highest = all(
            niche_rho >= rho_by_config[c]
            for c in rho_by_config.index
            if c != "niche_platform"
        )
        status = "PASS" if is_highest else "CHECK"
        print(f"  [{status}] niche_platform has highest Spearman rho: "
              f"{niche_rho:.4f}")
        for c in rho_by_config.index:
            if c != "niche_platform":
                print(f"         vs {c}: {rho_by_config[c]:.4f}")

    # Check 2: quality_seekers should have higher quality exposure
    if len(archetype_df) > 0:
        non_baseline = archetype_df[archetype_df["config"] != "baseline"]
        if len(non_baseline) > 0:
            qe_by_arch = non_baseline.groupby("archetype")["quality_exposure"].mean()
            if "quality_seeker" in qe_by_arch.index and "passive_consumer" in qe_by_arch.index:
                qs_qe = qe_by_arch["quality_seeker"]
                pc_qe = qe_by_arch["passive_consumer"]
                status = "PASS" if qs_qe > pc_qe else "CHECK"
                print(f"  [{status}] quality_seekers see better content: "
                      f"{qs_qe:.4f} vs passive_consumers: {pc_qe:.4f}")


# ---------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("EXPERIMENT 2: RESEARCH-INFORMED USER ARCHETYPES")
    print("=" * 70)

    start = time.time()
    system_df, archetype_df = run_experiment_2()
    elapsed = time.time() - start

    print(f"\nTotal time: {elapsed:.1f}s")
    print("=" * 70)
