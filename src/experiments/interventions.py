"""Intervention testing experiments.

Tests platform design interventions to see if they improve the
meritocracy ratio without destroying total engagement:

1. Exploration bonus: epsilon-greedy random content exposure
2. Visibility floor: minimum guaranteed exposure for all content
3. History dampening: reduce alpha over time or cap creator_history_score
4. Gini constraint: cap the Gini coefficient of visibility allocation

For each intervention, we subclass SimulationEngine and override the
specific step that the intervention modifies. This keeps the code
transparent -- you can see exactly what changes and what stays the same.

For each intervention, measures:
- Meritocracy ratio improvement vs baseline
- Total engagement change (the "cost" of the intervention)
- Gini coefficient change
- Quality-engagement correlation change

Connects to Lecture 7 (Causal Inference): interventions are the do()
operator in causal language. We're asking: if we DO(modify_algorithm),
what happens to the meritocracy ratio? The simulation lets us compute
this counterfactual directly.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.config import SimulationConfig
from src.engine.simulation import SimulationEngine, MIN_IMPRESSIONS_FLOOR
from src.analysis.replication_metrics import gini_coefficient
from src.analysis.ground_truth import (
    compute_meritocracy_ratio,
    compute_quality_engagement_correlation,
)


# ---------------------------------------------------------------
# Intervention 1: Exploration bonus (epsilon-greedy)
# ---------------------------------------------------------------

class ExplorationBonusEngine(SimulationEngine):
    """SimulationEngine with epsilon-greedy exploration.

    With probability epsilon, each content item's visibility score
    is replaced with a uniform random score, effectively giving it
    random exposure regardless of the algorithm's ranking.

    This models platforms adding a "discovery" or "explore" feed
    where some fraction of recommendations are random.

    Args:
        config: Simulation configuration.
        epsilon: Probability of random exploration per content item.
            0.0 = no exploration (baseline), 1.0 = fully random.
    """

    def __init__(self, config: SimulationConfig, epsilon: float = 0.1):
        super().__init__(config)
        self.epsilon = epsilon

    def _allocate_visibility(self, scores: np.ndarray, n_content: int) -> np.ndarray:
        """Override: inject random exploration into visibility scores.

        Before softmax allocation, randomly replace some fraction of
        scores with uniform noise. This gives those items a random
        (rather than algorithm-determined) share of visibility.
        """
        # With probability epsilon, replace score with uniform random
        explore_mask = self.rng.random(n_content) < self.epsilon
        random_scores = self.rng.uniform(
            scores.min(), scores.max(), size=n_content
        )
        modified_scores = np.where(explore_mask, random_scores, scores)

        # Delegate to parent's allocation with modified scores
        return super()._allocate_visibility(modified_scores, n_content)


def run_exploration_bonus(
    config: SimulationConfig, epsilon: float = 0.1
) -> pd.DataFrame:
    """Run simulation with epsilon-greedy exploration bonus.

    With probability epsilon, show random content to users regardless
    of the algorithm's visibility score.

    Args:
        config: Base simulation config.
        epsilon: Exploration rate (0.0 to 1.0).

    Returns:
        Simulation DataFrame.
    """
    engine = ExplorationBonusEngine(config, epsilon=epsilon)
    collector = engine.run()
    return collector.to_dataframe()


# ---------------------------------------------------------------
# Intervention 2: Visibility floor (minimum exposure guarantee)
# ---------------------------------------------------------------

class VisibilityFloorEngine(SimulationEngine):
    """SimulationEngine with a higher minimum visibility floor.

    Every content item is guaranteed to be shown to at least
    min_impressions users, regardless of algorithm score. This reduces
    the algorithm's ability to suppress low-scoring content entirely.

    This models "minimum exposure" policies proposed by platform
    fairness researchers.

    Args:
        config: Simulation configuration.
        min_impressions: Minimum impressions per content item.
    """

    def __init__(self, config: SimulationConfig, min_impressions: int = 50):
        super().__init__(config)
        self.min_impressions = min_impressions

    def _allocate_visibility(self, scores: np.ndarray, n_content: int) -> np.ndarray:
        """Override: use a higher minimum floor for visibility."""
        n_users = len(self.state.users)
        total_impressions = n_users * self.config.attention_budget_per_user
        reserved = self.min_impressions * n_content
        remaining = max(0, total_impressions - reserved)

        # Softmax for numerical stability
        shifted = scores - scores.max()
        exp_scores = np.exp(shifted)
        softmax_probs = exp_scores / exp_scores.sum()

        # Distribute remaining budget via multinomial
        bonus = self.rng.multinomial(remaining, softmax_probs)
        impressions = bonus + self.min_impressions

        # Clamp: can't show to more users than exist
        impressions = np.minimum(impressions, n_users)

        return impressions


def run_visibility_floor(
    config: SimulationConfig, min_impressions: int = 50
) -> pd.DataFrame:
    """Run simulation with a minimum visibility floor.

    Every piece of content is guaranteed to be shown to at least
    min_impressions users, regardless of algorithm score.

    Args:
        config: Base simulation config.
        min_impressions: Minimum impressions per content item.

    Returns:
        Simulation DataFrame.
    """
    engine = VisibilityFloorEngine(config, min_impressions=min_impressions)
    collector = engine.run()
    return collector.to_dataframe()


# ---------------------------------------------------------------
# Intervention 3: History dampening (cap or decay alpha)
# ---------------------------------------------------------------

class HistoryDampeningEngine(SimulationEngine):
    """SimulationEngine with dampened creator history influence.

    Two dampening modes:
    1. Cap mode: creator.history_score is capped at max_history after
       each update, preventing any creator from accumulating too much
       historical advantage.
    2. Decay mode: alpha is linearly reduced over time from its initial
       value toward alpha_min, weakening the feedback loop as the
       simulation progresses.

    This models proposals to "sunset" historical advantage or impose
    diminishing returns on past success.

    Args:
        config: Simulation configuration.
        max_history: Maximum allowed history_score (cap mode).
            None = no cap (use decay mode instead).
        alpha_min: Minimum alpha value (decay mode). Alpha linearly
            decays from config.alpha to alpha_min over n_timesteps.
            None = no decay (use cap mode instead).
    """

    def __init__(
        self,
        config: SimulationConfig,
        max_history: Optional[float] = None,
        alpha_min: Optional[float] = None,
    ):
        super().__init__(config)
        self.max_history = max_history
        self.alpha_min = alpha_min
        self._initial_alpha = config.algorithm.alpha
        self._initial_gamma = config.algorithm.gamma

    def run_timestep(self) -> None:
        """Override: apply history dampening during timestep execution.

        If alpha_min is set, linearly decay alpha before running.
        Weight freed from alpha is redistributed to gamma (quality),
        keeping the total weight sum constant.
        After the standard timestep, cap history scores if max_history is set.
        """
        # Decay alpha over time, redistribute freed weight to gamma
        if self.alpha_min is not None:
            t = self.state.timestep
            n = self.config.n_timesteps
            # Linear interpolation from initial_alpha to alpha_min
            progress = t / max(1, n - 1)
            current_alpha = (
                self._initial_alpha * (1 - progress)
                + self.alpha_min * progress
            )
            weight_freed = self._initial_alpha - current_alpha
            self.config.algorithm.alpha = current_alpha
            self.config.algorithm.gamma = self._initial_gamma + weight_freed

        # Run the standard timestep
        super().run_timestep()

        # Cap history scores
        if self.max_history is not None:
            for creator in self.state.creators:
                if creator.history_score > self.max_history:
                    creator.history_score = self.max_history


def run_history_dampening(
    config: SimulationConfig,
    max_history: Optional[float] = 0.5,
    alpha_min: Optional[float] = None,
) -> pd.DataFrame:
    """Run simulation with history dampening.

    Reduce alpha over time or cap creator_history_score to limit
    the compounding feedback loop.

    Args:
        config: Base simulation config.
        max_history: Cap on creator history score. None = no cap.
        alpha_min: Minimum alpha via linear decay. None = no decay.

    Returns:
        Simulation DataFrame.
    """
    engine = HistoryDampeningEngine(
        config, max_history=max_history, alpha_min=alpha_min
    )
    collector = engine.run()
    return collector.to_dataframe()


# ---------------------------------------------------------------
# Intervention 4: Gini constraint on visibility
# ---------------------------------------------------------------

class GiniConstraintEngine(SimulationEngine):
    """SimulationEngine with a Gini coefficient cap on visibility.

    After computing visibility allocation, checks the Gini coefficient.
    If it exceeds max_gini, iteratively redistributes impressions from
    the most-visible to the least-visible until the constraint is met.

    This models "fairness-of-exposure" constraints proposed in the
    fair ranking literature (Singh & Joachims 2018).

    Args:
        config: Simulation configuration.
        max_gini: Maximum allowed Gini coefficient for visibility.
    """

    def __init__(self, config: SimulationConfig, max_gini: float = 0.5):
        super().__init__(config)
        self.max_gini = max_gini

    def _allocate_visibility(self, scores: np.ndarray, n_content: int) -> np.ndarray:
        """Override: enforce Gini constraint on visibility allocation."""
        # Get base allocation
        impressions = super()._allocate_visibility(scores, n_content)

        # Check Gini
        current_gini = gini_coefficient(impressions.astype(float))

        # Iteratively redistribute until Gini is below threshold
        max_iterations = 100
        for _ in range(max_iterations):
            if current_gini <= self.max_gini:
                break

            # Robin Hood: take from rich, give to poor
            # Transfer 5% of the gap between max and min
            sorted_idx = np.argsort(impressions)
            top_idx = sorted_idx[-1]
            bottom_idx = sorted_idx[0]

            transfer = max(1, int(0.05 * (impressions[top_idx] - impressions[bottom_idx])))
            transfer = min(transfer, impressions[top_idx] - 1)  # don't go below 1

            impressions[top_idx] -= transfer
            impressions[bottom_idx] += transfer

            current_gini = gini_coefficient(impressions.astype(float))

        return impressions


def run_gini_constraint(
    config: SimulationConfig, max_gini: float = 0.5
) -> pd.DataFrame:
    """Run simulation with a Gini coefficient constraint.

    Cap the Gini coefficient of visibility allocation per timestep.
    If the allocation exceeds the cap, redistribute from the most
    visible content to the least visible.

    Args:
        config: Base simulation config.
        max_gini: Maximum allowed Gini for visibility distribution.

    Returns:
        Simulation DataFrame.
    """
    engine = GiniConstraintEngine(config, max_gini=max_gini)
    collector = engine.run()
    return collector.to_dataframe()


# ---------------------------------------------------------------
# Intervention comparison framework
# ---------------------------------------------------------------

def run_all_interventions(
    config: SimulationConfig,
) -> Dict[str, pd.DataFrame]:
    """Run baseline + all 4 interventions and return DataFrames.

    Args:
        config: Base simulation config (used for baseline and all
            interventions apply modifications on top of it).

    Returns:
        Dict mapping intervention name -> simulation DataFrame.
        Includes "baseline" (no intervention).
    """
    results = {}

    # Baseline (no intervention)
    print("  Running: baseline (no intervention)")
    engine = SimulationEngine(config)
    collector = engine.run()
    results["baseline"] = collector.to_dataframe()

    # Intervention 1: Exploration bonus (epsilon=0.15)
    print("  Running: exploration bonus (epsilon=0.15)")
    results["exploration_bonus"] = run_exploration_bonus(config, epsilon=0.15)

    # Intervention 2: Visibility floor (min=50)
    print("  Running: visibility floor (min=50)")
    results["visibility_floor"] = run_visibility_floor(config, min_impressions=50)

    # Intervention 3: History dampening (alpha decay from initial to 0.1)
    print("  Running: history dampening (alpha decay to 0.1)")
    results["history_dampening"] = run_history_dampening(
        config, max_history=None, alpha_min=0.1
    )

    # Intervention 4: Gini constraint (max=0.2 — forces redistribution)
    print("  Running: Gini constraint (max=0.2)")
    results["gini_constraint"] = run_gini_constraint(config, max_gini=0.2)

    return results


def compute_intervention_comparison(
    intervention_results: Dict[str, pd.DataFrame],
    timestep: int = 99,
) -> pd.DataFrame:
    """Compare all interventions on key metrics at a given timestep.

    For each intervention (and the baseline), computes:
    - Meritocracy ratio
    - Quality-engagement correlation
    - Gini coefficient
    - Total and mean engagement

    Args:
        intervention_results: Dict from run_all_interventions().
        timestep: Which timestep to evaluate.

    Returns:
        DataFrame with one row per intervention and metric columns.
    """
    rows = []

    for name, df in intervention_results.items():
        sub = df[df["timestep"] == timestep]
        if len(sub) < 10:
            continue

        mr = compute_meritocracy_ratio(df, timestep)
        corr_qe = compute_quality_engagement_correlation(df, timestep)
        gini = gini_coefficient(sub["engagement_received"].values)
        gini_vis = gini_coefficient(sub["visibility_allocated"].values)
        total_eng = sub["engagement_received"].sum()
        mean_eng = sub["engagement_received"].mean()

        rows.append({
            "intervention": name,
            "meritocracy_ratio": mr,
            "quality_engagement_corr": corr_qe,
            "gini_engagement": gini,
            "gini_visibility": gini_vis,
            "total_engagement": total_eng,
            "mean_engagement": mean_eng,
        })

    comparison = pd.DataFrame(rows)

    # Compute change relative to baseline
    if "baseline" in intervention_results:
        baseline = comparison[comparison["intervention"] == "baseline"].iloc[0]
        for col in ["meritocracy_ratio", "quality_engagement_corr",
                     "gini_engagement", "total_engagement"]:
            baseline_val = baseline[col]
            if baseline_val != 0:
                comparison[f"{col}_pct_change"] = (
                    (comparison[col] - baseline_val) / abs(baseline_val) * 100
                )

    return comparison
