"""Adaptive/Dynamic User Behavior (Experiment 4).

Extends the UserControlEngine so that users dynamically adjust their
algorithm weights based on satisfaction feedback.

Two adaptation models are supported:

**Naive model** (original): All users have ``satisfaction_type="engagement"``.
Satisfaction is engagement_rate >= EMA. Unsatisfied users shift alpha->gamma.
This causes ALL users to converge to the same quality-dominated weights,
destroying diversity (the "homogenisation paradox").

**Realistic model** (new): Users have heterogeneous satisfaction types drawn
from a distribution:
- "engagement" (40%): satisfied when engagement_rate >= EMA
- "novelty" (25%): satisfied when feed novelty >= novelty EMA
- "niche" (20%): satisfied when category preference match >= pref EMA
- "balanced" (15%): weighted composite of all three signals

Each type adapts DIFFERENTLY when unsatisfied:
- Engagement types: shift alpha -> gamma (want more quality)
- Novelty types: shift gamma -> alpha (want more variety via different creators)
- Niche types: shift alpha -> gamma AND beta -> gamma (want better match)
- Balanced types: small random perturbation (explore weight space)

This is the key mechanism that maintains diversity -- different objectives
drive different adaptation directions, preventing convergence to a single point.

Key classes:
    UserSatisfactionTracker: Tracks per-user engagement EMA, outputs
        boolean satisfaction signals. (Extended for multi-dimensional.)
    AdaptiveUserEngine: Subclass of UserControlEngine that applies
        weight adaptation after each timestep.
"""

from typing import Callable, List, Optional, Tuple

import numpy as np

from src.config import SimulationConfig
from src.engine.user_control import UserControlEngine
from src.logging.collector import DataCollector


# Satisfaction type distribution for the realistic model
SATISFACTION_TYPE_DISTRIBUTION = {
    "engagement": 0.40,
    "novelty": 0.25,
    "niche": 0.20,
    "balanced": 0.15,
}


class UserSatisfactionTracker:
    """Tracks per-user satisfaction signals across multiple dimensions.

    In naive mode (realistic=False): tracks only engagement EMA.
    In realistic mode: tracks engagement, novelty, and preference-match
    EMAs separately, and computes satisfaction per user based on their
    individual satisfaction_type.

    Args:
        n_users: Number of users to track.
        decay: EMA decay rate in (0, 1). Default 0.8.
        realistic: Whether to use multi-dimensional satisfaction.
        satisfaction_types: Array of satisfaction type strings per user.
            Required when realistic=True.
    """

    def __init__(
        self,
        n_users: int,
        decay: float = 0.8,
        realistic: bool = False,
        satisfaction_types: Optional[np.ndarray] = None,
    ):
        self.n_users = n_users
        self.decay = decay
        self.realistic = realistic

        # Engagement EMA (used in both modes)
        self.ema: Optional[np.ndarray] = None

        # Additional EMAs for realistic mode
        self.novelty_ema: Optional[np.ndarray] = None
        self.pref_ema: Optional[np.ndarray] = None
        self.composite_ema: Optional[np.ndarray] = None

        # Per-user satisfaction type lookup (realistic mode)
        if satisfaction_types is not None:
            self.satisfaction_types = satisfaction_types
        else:
            self.satisfaction_types = np.full(n_users, "engagement", dtype=object)

        # Pre-compute masks for each type for vectorised operations
        self._eng_mask = (self.satisfaction_types == "engagement")
        self._nov_mask = (self.satisfaction_types == "novelty")
        self._nic_mask = (self.satisfaction_types == "niche")
        self._bal_mask = (self.satisfaction_types == "balanced")

    def update(
        self,
        engagement_rates: np.ndarray,
        novelty_scores: Optional[np.ndarray] = None,
        pref_match_scores: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Update EMAs and return satisfaction boolean array.

        In naive mode, only engagement_rates is used.
        In realistic mode, all three signals are used, with each user
        evaluated against their own satisfaction_type.

        Args:
            engagement_rates: Shape (n_users,). Per-user engagement rate.
            novelty_scores: Shape (n_users,). Per-user feed novelty score.
            pref_match_scores: Shape (n_users,). Per-user category match.

        Returns:
            Boolean array of shape (n_users,). True = satisfied.
        """
        if not self.realistic:
            return self._update_naive(engagement_rates)
        else:
            return self._update_realistic(
                engagement_rates, novelty_scores, pref_match_scores
            )

    def _update_naive(self, engagement_rates: np.ndarray) -> np.ndarray:
        """Original single-dimensional satisfaction update."""
        if self.ema is None:
            self.ema = engagement_rates.copy()
            return np.ones(self.n_users, dtype=bool)

        satisfied = engagement_rates >= self.ema
        self.ema = self.decay * self.ema + (1 - self.decay) * engagement_rates
        return satisfied

    def _update_realistic(
        self,
        engagement_rates: np.ndarray,
        novelty_scores: Optional[np.ndarray],
        pref_match_scores: Optional[np.ndarray],
    ) -> np.ndarray:
        """Multi-dimensional satisfaction update for realistic model."""
        # Default fallbacks
        if novelty_scores is None:
            novelty_scores = np.ones(self.n_users)
        if pref_match_scores is None:
            pref_match_scores = np.ones(self.n_users)

        # First call: initialise all EMAs
        if self.ema is None:
            self.ema = engagement_rates.copy()
            self.novelty_ema = novelty_scores.copy()
            self.pref_ema = pref_match_scores.copy()
            composite = (
                0.4 * engagement_rates
                + 0.3 * novelty_scores
                + 0.3 * pref_match_scores
            )
            self.composite_ema = composite.copy()
            return np.ones(self.n_users, dtype=bool)

        # Compute per-type satisfaction
        satisfied = np.ones(self.n_users, dtype=bool)

        # Engagement types: rate >= engagement EMA
        satisfied[self._eng_mask] = (
            engagement_rates[self._eng_mask] >= self.ema[self._eng_mask]
        )

        # Novelty types: novelty >= novelty EMA
        satisfied[self._nov_mask] = (
            novelty_scores[self._nov_mask] >= self.novelty_ema[self._nov_mask]
        )

        # Niche types: pref_match >= pref EMA
        satisfied[self._nic_mask] = (
            pref_match_scores[self._nic_mask] >= self.pref_ema[self._nic_mask]
        )

        # Balanced types: composite >= composite EMA
        composite = (
            0.4 * engagement_rates
            + 0.3 * novelty_scores
            + 0.3 * pref_match_scores
        )
        satisfied[self._bal_mask] = (
            composite[self._bal_mask] >= self.composite_ema[self._bal_mask]
        )

        # Update all EMAs
        d = self.decay
        self.ema = d * self.ema + (1 - d) * engagement_rates
        self.novelty_ema = d * self.novelty_ema + (1 - d) * novelty_scores
        self.pref_ema = d * self.pref_ema + (1 - d) * pref_match_scores
        self.composite_ema = d * self.composite_ema + (1 - d) * composite

        return satisfied

    def reset(self):
        """Reset tracker state (for re-use across runs)."""
        self.ema = None
        self.novelty_ema = None
        self.pref_ema = None
        self.composite_ema = None


class AdaptiveUserEngine(UserControlEngine):
    """UserControlEngine with adaptive weight updates based on satisfaction.

    Supports two modes:

    * **Naive** (realistic=False): All users optimise engagement. Unsatisfied
      users shift alpha -> gamma. Causes homogeneous convergence.

    * **Realistic** (realistic=True): Users have heterogeneous satisfaction
      types. Different types adapt differently, maintaining diversity.

    Weight snapshots are recorded at every timestep for analysis.

    Args:
        config: SimulationConfig.
        user_weight_generator: Function (n_users, rng) -> (alpha, beta, gamma).
        learning_rate: Step size for weight adaptation. Default 0.05.
        satisfaction_decay: EMA decay for satisfaction tracker. Default 0.8.
        min_visibility_floor: Passed through to UserControlEngine.
        realistic: Enable multi-dimensional satisfaction and exposure effects.
        exposure_decay_rate: Exposure penalty rate (passed to engine).
        exposure_memory_decay: Exposure memory decay factor.
    """

    def __init__(
        self,
        config: SimulationConfig,
        user_weight_generator: Callable[
            [int, np.random.Generator],
            Tuple[np.ndarray, np.ndarray, np.ndarray],
        ],
        learning_rate: float = 0.05,
        satisfaction_decay: float = 0.8,
        min_visibility_floor: int = 0,
        realistic: bool = False,
        exposure_decay_rate: float = 0.15,
        exposure_memory_decay: float = 0.87,
    ):
        super().__init__(
            config,
            user_weight_generator,
            min_visibility_floor,
            realistic=realistic,
            exposure_decay_rate=exposure_decay_rate,
            exposure_memory_decay=exposure_memory_decay,
        )
        self.learning_rate = learning_rate
        self.satisfaction_decay = satisfaction_decay
        self.tracker: Optional[UserSatisfactionTracker] = None
        self.weight_history: List[dict] = []
        self._satisfaction_types: Optional[np.ndarray] = None

    def setup(self, *args, **kwargs):
        """Initialise populations, weights, and satisfaction tracker."""
        state = super().setup(*args, **kwargs)
        n_users = len(state.users)

        # Assign satisfaction types
        if self.realistic:
            types = list(SATISFACTION_TYPE_DISTRIBUTION.keys())
            probs = list(SATISFACTION_TYPE_DISTRIBUTION.values())
            self._satisfaction_types = self.rng.choice(
                types, size=n_users, p=probs
            ).astype(object)
            # Store on User objects
            for i, user in enumerate(state.users):
                user.satisfaction_type = str(self._satisfaction_types[i])
        else:
            self._satisfaction_types = np.full(
                n_users, "engagement", dtype=object
            )

        self.tracker = UserSatisfactionTracker(
            n_users,
            decay=self.satisfaction_decay,
            realistic=self.realistic,
            satisfaction_types=self._satisfaction_types,
        )
        self.weight_history = []
        return state

    def _renormalise_weights(self, mask: np.ndarray) -> None:
        """Renormalise alpha + beta + gamma = 1 for masked users.

        Uses vectorised operations instead of a Python loop.
        """
        if not mask.any():
            return
        totals = (
            self._user_alphas[mask]
            + self._user_betas[mask]
            + self._user_gammas[mask]
        )
        # Avoid division by zero
        safe_totals = np.where(totals > 0, totals, 1.0)
        self._user_alphas[mask] /= safe_totals
        self._user_betas[mask] /= safe_totals
        self._user_gammas[mask] /= safe_totals

    def _adapt_naive(self, unsatisfied_mask: np.ndarray) -> None:
        """Original one-directional adaptation: alpha -> gamma."""
        delta = np.minimum(
            self.learning_rate,
            self._user_alphas[unsatisfied_mask],
        )
        self._user_alphas[unsatisfied_mask] -= delta
        self._user_gammas[unsatisfied_mask] += delta
        self._renormalise_weights(unsatisfied_mask)

    def _adapt_realistic(
        self, unsatisfied_mask: np.ndarray
    ) -> None:
        """Type-aware bidirectional adaptation.

        Each satisfaction type adapts differently:
        - engagement: alpha -> gamma (want more quality)
        - novelty: gamma -> alpha (want more diversity through different history)
        - niche: alpha -> gamma AND beta -> gamma (want better category match)
        - balanced: small random perturbation (explore)
        """
        lr = self.learning_rate
        types = self._satisfaction_types

        # Engagement types: shift alpha -> gamma
        eng_unsat = unsatisfied_mask & (types == "engagement")
        if eng_unsat.any():
            delta = np.minimum(lr, self._user_alphas[eng_unsat])
            self._user_alphas[eng_unsat] -= delta
            self._user_gammas[eng_unsat] += delta

        # Novelty types: shift gamma -> alpha (they want variety, not
        # more quality concentration which leads to the same top items)
        nov_unsat = unsatisfied_mask & (types == "novelty")
        if nov_unsat.any():
            delta = np.minimum(lr, self._user_gammas[nov_unsat])
            self._user_gammas[nov_unsat] -= delta
            self._user_alphas[nov_unsat] += delta

        # Niche types: shift alpha -> gamma AND beta -> gamma
        # (they want the algorithm to match their category preferences
        # better, which the quality signal with subjective modulation does)
        nic_unsat = unsatisfied_mask & (types == "niche")
        if nic_unsat.any():
            half_lr = lr * 0.5
            delta_a = np.minimum(half_lr, self._user_alphas[nic_unsat])
            delta_b = np.minimum(half_lr, self._user_betas[nic_unsat])
            self._user_alphas[nic_unsat] -= delta_a
            self._user_betas[nic_unsat] -= delta_b
            self._user_gammas[nic_unsat] += delta_a + delta_b

        # Balanced types: small random perturbation (explore weight space)
        bal_unsat = unsatisfied_mask & (types == "balanced")
        if bal_unsat.any():
            n_bal = bal_unsat.sum()
            # Random perturbation from Dirichlet noise
            noise = self.rng.dirichlet([1, 1, 1], size=n_bal) - 1.0 / 3.0
            noise *= lr * 0.5  # scale down
            self._user_alphas[bal_unsat] += noise[:, 0]
            self._user_betas[bal_unsat] += noise[:, 1]
            self._user_gammas[bal_unsat] += noise[:, 2]
            # Clip to non-negative
            self._user_alphas[bal_unsat] = np.maximum(
                0, self._user_alphas[bal_unsat]
            )
            self._user_betas[bal_unsat] = np.maximum(
                0, self._user_betas[bal_unsat]
            )
            self._user_gammas[bal_unsat] = np.maximum(
                0, self._user_gammas[bal_unsat]
            )

        # Renormalise all unsatisfied users
        self._renormalise_weights(unsatisfied_mask)

    def run_timestep(self) -> None:
        """Execute one timestep, then adapt user weights based on satisfaction.

        Sequence:
        1. Run the standard UserControlEngine timestep.
        2. Compute per-user engagement rates.
        3. Update satisfaction tracker (with novelty/pref in realistic mode).
        4. Adapt weights based on satisfaction type.
        5. Record weight distribution snapshot.
        """
        # Record current timestep BEFORE the parent increments it
        t = self.state.timestep

        # ---- Step 1: Standard UserControlEngine timestep ----
        super().run_timestep()

        # ---- Step 2: Compute per-user engagement rates ----
        shown = self._user_shown_count.astype(np.float64)
        engaged = self._user_engaged_count.astype(np.float64)

        rates = np.divide(
            engaged, shown,
            out=np.zeros_like(engaged),
            where=shown > 0,
        )

        # ---- Step 3: Update satisfaction tracker ----
        if self.realistic:
            satisfied = self.tracker.update(
                rates,
                novelty_scores=self._user_novelty_scores,
                pref_match_scores=self._user_pref_match_scores,
            )
        else:
            satisfied = self.tracker.update(rates)

        # ---- Step 4: Adapt weights for unsatisfied users ----
        unsatisfied_mask = ~satisfied
        n_unsatisfied = unsatisfied_mask.sum()

        if n_unsatisfied > 0:
            if self.realistic:
                self._adapt_realistic(unsatisfied_mask)
            else:
                self._adapt_naive(unsatisfied_mask)

        # ---- Step 5: Record weight distribution snapshot ----
        alphas = self._user_alphas
        gammas = self._user_gammas
        betas = self._user_betas

        snapshot = {
            "timestep": t,
            "alpha_mean": float(np.mean(alphas)),
            "alpha_std": float(np.std(alphas)),
            "alpha_median": float(np.median(alphas)),
            "beta_mean": float(np.mean(betas)),
            "beta_std": float(np.std(betas)),
            "gamma_mean": float(np.mean(gammas)),
            "gamma_std": float(np.std(gammas)),
            "gamma_median": float(np.median(gammas)),
            "frac_satisfied": float(np.mean(satisfied)),
            "frac_changed": float(np.mean(~satisfied)),
            "mean_engagement_rate": float(np.mean(rates)),
        }

        # In realistic mode, add per-type weight stats
        if self.realistic and self._satisfaction_types is not None:
            for stype in SATISFACTION_TYPE_DISTRIBUTION:
                mask = self._satisfaction_types == stype
                if mask.any():
                    snapshot[f"alpha_mean_{stype}"] = float(
                        np.mean(alphas[mask])
                    )
                    snapshot[f"gamma_mean_{stype}"] = float(
                        np.mean(gammas[mask])
                    )
                    snapshot[f"frac_satisfied_{stype}"] = float(
                        np.mean(satisfied[mask])
                    )

        self.weight_history.append(snapshot)

    def run(self) -> DataCollector:
        """Run the full adaptive simulation.

        Returns:
            DataCollector with all TimeStepRecords.
        """
        self.setup()
        self.collector.clear()

        n_steps = self.config.n_timesteps

        for t in range(n_steps):
            self.run_timestep()

        return self.collector
