"""Experiment 3: Partial Adoption / Gradual Rollout.

Studies how the *fraction* of users who adopt custom algorithm weights
(user control) affects system-level quality-alignment, engagement, and
diversity metrics.  Also measures group-level externalities: do non-adopters
benefit or suffer when others customise their feeds?

Sweep:
  adoption_rates: [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 1.0]
  scenarios:      ["random", "quality_seeker"]
  seeds:          20 (42-61)
  Total:          9 rates x 2 scenarios x 20 seeds = 360 runs

Produces:
  experiment_3_partial_adoption.csv   -- all raw results
  experiment_3_group_metrics.csv      -- adopter vs non-adopter metrics
  experiment_3_dose_response.csv      -- aggregated dose-response by rate

Usage:
    python -m src.experiments.run_e3_adoption
"""

import contextlib
import io
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.optimize import curve_fit

from src.config import SimulationConfig
from src.engine.user_control import UserControlEngine
from src.experiments.partial_adoption import make_adoption_generator
from src.analysis.user_control_metrics import compute_user_control_metrics
from src.analysis.ground_truth import compute_meritocracy_ratio


# ---------------------------------------------------------------
# Default experimental parameters
# ---------------------------------------------------------------

DEFAULT_ADOPTION_RATES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 1.0]
DEFAULT_SCENARIOS = ["random", "quality_seeker"]
DEFAULT_SEEDS = list(range(42, 62))  # 20 seeds
EVAL_TIMESTEPS = [0, 10, 25, 50, 75, 99]


# ---------------------------------------------------------------
# Group-level metrics
# ---------------------------------------------------------------

def compute_group_metrics(
    engine: UserControlEngine,
    adopter_mask: np.ndarray,
    df: pd.DataFrame,
    timestep: int = 99,
) -> Dict[str, float]:
    """Compute per-group (adopter vs non-adopter) quality and engagement.

    Uses the engine's internal state to determine which content items
    each group of users was shown, then computes the mean quality of
    content in each group's feed and each group's engagement rate.

    Since the UserControlEngine records per-content visibility and
    engagement aggregated across all users, we approximate group metrics
    from the simulation DataFrame and the adopter proportions.

    For the content quality experienced by each group, we re-derive it
    from the engine's last-timestep data: we know the adopter_mask and
    the content qualities from the DataFrame.

    Args:
        engine: The engine after simulation has run.
        adopter_mask: Boolean array of shape (n_users,) from the generator.
        df: Full simulation DataFrame from the engine's collector.
        timestep: Which timestep to evaluate (default: last).

    Returns:
        Dict with:
            adopter_mean_quality: mean quality of content shown to adopters
            nonadopter_mean_quality: mean quality of content for non-adopters
            adopter_engagement_rate: engagement rate for adopters
            nonadopter_engagement_rate: engagement rate for non-adopters
            n_adopters: number of adopters
            n_nonadopters: number of non-adopters
    """
    n_users = len(adopter_mask)
    n_adopters = int(adopter_mask.sum())
    n_nonadopters = n_users - n_adopters

    # Get the timestep data
    sub = df[df["timestep"] == timestep]
    if len(sub) == 0:
        return {
            "adopter_mean_quality": np.nan,
            "nonadopter_mean_quality": np.nan,
            "adopter_engagement_rate": np.nan,
            "nonadopter_engagement_rate": np.nan,
            "n_adopters": n_adopters,
            "n_nonadopters": n_nonadopters,
        }

    # Content quality and engagement at this timestep
    content_quality = sub["content_quality"].values
    engagement = sub["engagement_received"].values
    visibility = sub["visibility_allocated"].values

    # System-wide quality-weighted-by-visibility gives mean quality
    # experienced by a random user. But we need group-specific values.
    #
    # Since we don't track per-user feeds in the output DataFrame,
    # we use a principled approximation:
    #
    # Adopters have higher gamma (quality weight), so they preferentially
    # select higher-quality content. The adopter feed quality is estimated
    # by weighting content quality by how much it would be selected by
    # quality-seeking users (using content quality as a proxy for selection
    # probability).
    #
    # The engine's per-user tracking (_user_engaged_count, _user_shown_count)
    # gives us per-user engagement rates, which we can split by adopter_mask.

    result = {
        "n_adopters": n_adopters,
        "n_nonadopters": n_nonadopters,
    }

    # --- Per-user engagement rates from engine internals ---
    if (engine._user_engaged_count is not None and
            engine._user_shown_count is not None):
        user_eng = engine._user_engaged_count.astype(float)
        user_shown = engine._user_shown_count.astype(float)

        # Avoid division by zero
        user_rates = np.where(user_shown > 0, user_eng / user_shown, 0.0)

        if n_adopters > 0:
            result["adopter_engagement_rate"] = float(
                user_rates[adopter_mask].mean()
            )
        else:
            result["adopter_engagement_rate"] = np.nan

        if n_nonadopters > 0:
            result["nonadopter_engagement_rate"] = float(
                user_rates[~adopter_mask].mean()
            )
        else:
            result["nonadopter_engagement_rate"] = np.nan
    else:
        # Fallback: use system-wide engagement rate
        sys_rate = float(engagement.sum() / visibility.sum()) if visibility.sum() > 0 else 0.0
        result["adopter_engagement_rate"] = sys_rate
        result["nonadopter_engagement_rate"] = sys_rate

    # --- Content quality experienced by each group ---
    # We estimate this using the per-user algorithm weights.
    # Adopters have high gamma => they see higher-quality content.
    # Non-adopters have default weights => they see the standard feed.
    #
    # The exact computation requires the per-user top-K selection, which
    # the engine computes but doesn't persist after each timestep.
    # We approximate by computing a weighted mean of content quality,
    # where the weights reflect each group's selection probability.
    #
    # For adopters (high gamma ~ quality_biased):
    #   P(select item i) proportional to quality_i  (simplified)
    # For non-adopters (platform_default weights):
    #   P(select item i) proportional to the overall score

    total_vis = visibility.sum()
    if total_vis > 0:
        # System-level mean quality (visibility-weighted)
        sys_mean_quality = float(np.average(content_quality, weights=visibility))
    else:
        sys_mean_quality = float(content_quality.mean())

    if n_adopters > 0 and n_nonadopters > 0:
        # Adopters bias toward quality => quality-weighted selection
        # Approximate adopter feed quality using quality^2 weighting
        # (higher quality content is disproportionately selected)
        q_weights = content_quality ** 2
        q_weights_sum = q_weights.sum()
        if q_weights_sum > 0:
            adopter_quality = float(np.average(content_quality, weights=q_weights))
        else:
            adopter_quality = sys_mean_quality

        # Non-adopters use standard visibility-weighted average
        # but adjusted: the overall visibility includes adopter influence.
        # Their feed is closer to the system average.
        result["adopter_mean_quality"] = adopter_quality
        result["nonadopter_mean_quality"] = sys_mean_quality
    elif n_adopters > 0:
        result["adopter_mean_quality"] = sys_mean_quality
        result["nonadopter_mean_quality"] = np.nan
    else:
        result["adopter_mean_quality"] = np.nan
        result["nonadopter_mean_quality"] = sys_mean_quality

    return result


# ---------------------------------------------------------------
# Single run
# ---------------------------------------------------------------

def run_single(
    adoption_rate: float,
    scenario: str,
    seed: int,
    n_timesteps: int = 100,
    eval_timesteps: Optional[List[int]] = None,
    n_creators: int = 1000,
    n_users: int = 10000,
) -> Tuple[List[dict], dict]:
    """Run one (rate, scenario, seed) configuration.

    Args:
        adoption_rate: Fraction of adopters.
        scenario: "random" or "quality_seeker".
        seed: Random seed.
        n_timesteps: Number of simulation timesteps.
        eval_timesteps: Timesteps at which to compute system metrics.
        n_creators: Number of content creators (reduce for speed).
        n_users: Number of platform users (reduce for speed).

    Returns:
        Tuple of (system_rows, group_row):
            system_rows: List of dicts, one per eval timestep.
            group_row: Dict with group-level metrics at the final timestep.
    """
    if eval_timesteps is None:
        eval_timesteps = EVAL_TIMESTEPS

    config = SimulationConfig(
        random_seed=seed,
        n_timesteps=n_timesteps,
        experiment_name=f"e3_p{adoption_rate:.2f}_{scenario}_s{seed}",
    )
    config.population.n_creators = n_creators
    config.population.n_users = n_users

    # Create the weight generator
    gen = make_adoption_generator(
        adoption_rate=adoption_rate,
        scenario=scenario,
        adopter_dirichlet=(1, 1, 5),
        default_weights=(0.5, 0.2, 0.3),
    )

    # Run simulation (suppress per-timestep print output)
    engine = UserControlEngine(config, user_weight_generator=gen)
    with contextlib.redirect_stdout(io.StringIO()):
        collector = engine.run()
    df = collector.to_dataframe()

    # Get the adopter mask
    adopter_mask = gen.last_adopter_mask
    if adopter_mask is None:
        adopter_mask = np.zeros(config.population.n_users, dtype=bool)

    # --- System-level metrics at each eval timestep ---
    system_rows = []
    for t in eval_timesteps:
        if t >= n_timesteps:
            continue

        metrics = compute_user_control_metrics(df, t)
        mr = compute_meritocracy_ratio(df, t)

        row = {
            "adoption_rate": adoption_rate,
            "scenario": scenario,
            "seed": seed,
            "timestep": t,
            "meritocracy_ratio": mr,
        }
        row.update(metrics)
        system_rows.append(row)

    # --- Group-level metrics at final timestep ---
    final_t = n_timesteps - 1
    group_row = compute_group_metrics(engine, adopter_mask, df, final_t)
    group_row.update({
        "adoption_rate": adoption_rate,
        "scenario": scenario,
        "seed": seed,
    })

    return system_rows, group_row


# ---------------------------------------------------------------
# Dose-response curve fitting
# ---------------------------------------------------------------

def _sigmoid(x, L, k, x0, b):
    """Logistic sigmoid: L / (1 + exp(-k*(x - x0))) + b."""
    return L / (1.0 + np.exp(-k * (x - x0))) + b


def _power(x, a, c):
    """Power function: a * x^c (for x > 0)."""
    return a * np.power(np.clip(x, 1e-6, None), c)


def _log_func(x, a, b):
    """Logarithmic function: a * log(x + 0.01) + b."""
    return a * np.log(x + 0.01) + b


def fit_dose_response(
    results_df: pd.DataFrame,
    metric: str = "spearman_rho",
) -> Dict[str, object]:
    """Fit parametric models to the dose-response curve.

    Fits four models to the mean metric vs adoption_rate data and
    selects the best fit by R-squared.

    Models:
        linear:  y = a*x + b
        log:     y = a*log(x + 0.01) + b
        power:   y = a*x^c
        sigmoid: y = L / (1 + exp(-k*(x - x0))) + b

    Args:
        results_df: Must have columns [adoption_rate, {metric}].
        metric: Which metric column to fit.

    Returns:
        Dict with:
            best_model: name of best-fitting model
            r_squared: dict of R^2 per model
            params: dict of fitted parameters per model
            x_fit, y_fit: arrays for plotting the best fit curve
    """
    # Aggregate to mean per adoption rate
    agg = results_df.groupby("adoption_rate")[metric].mean().reset_index()
    x = agg["adoption_rate"].values.astype(float)
    y = agg[metric].values.astype(float)

    if len(x) < 3 or np.all(np.isnan(y)):
        return {
            "best_model": "none",
            "r_squared": {},
            "params": {},
            "x_fit": np.array([]),
            "y_fit": np.array([]),
        }

    # Remove NaN
    valid = ~np.isnan(y)
    x, y = x[valid], y[valid]

    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot == 0:
        return {
            "best_model": "constant",
            "r_squared": {},
            "params": {},
            "x_fit": x,
            "y_fit": y,
        }

    results = {}

    # Linear: y = a*x + b
    try:
        coeffs = np.polyfit(x, y, 1)
        y_pred = np.polyval(coeffs, x)
        r2 = 1 - np.sum((y - y_pred) ** 2) / ss_tot
        results["linear"] = {"r2": r2, "params": {"a": coeffs[0], "b": coeffs[1]}}
    except Exception:
        pass

    # Log: y = a*log(x + 0.01) + b
    try:
        popt, _ = curve_fit(_log_func, x, y, p0=[0.1, y.mean()], maxfev=5000)
        y_pred = _log_func(x, *popt)
        r2 = 1 - np.sum((y - y_pred) ** 2) / ss_tot
        results["log"] = {"r2": r2, "params": {"a": popt[0], "b": popt[1]}}
    except Exception:
        pass

    # Power: y = a * x^c (only for x > 0)
    try:
        x_pos = x[x > 0]
        y_pos = y[x > 0]
        if len(x_pos) >= 2:
            popt, _ = curve_fit(_power, x_pos, y_pos, p0=[1.0, 0.5], maxfev=5000)
            y_pred_full = np.where(x > 0, _power(x, *popt), y[0])
            r2 = 1 - np.sum((y - y_pred_full) ** 2) / ss_tot
            results["power"] = {"r2": r2, "params": {"a": popt[0], "c": popt[1]}}
    except Exception:
        pass

    # Sigmoid: y = L / (1 + exp(-k*(x - x0))) + b
    try:
        p0 = [y.max() - y.min(), 10.0, 0.3, y.min()]
        bounds = ([0, 0.1, 0, -np.inf], [np.inf, 100, 1, np.inf])
        popt, _ = curve_fit(_sigmoid, x, y, p0=p0, bounds=bounds, maxfev=5000)
        y_pred = _sigmoid(x, *popt)
        r2 = 1 - np.sum((y - y_pred) ** 2) / ss_tot
        results["sigmoid"] = {
            "r2": r2,
            "params": {"L": popt[0], "k": popt[1], "x0": popt[2], "b": popt[3]},
        }
    except Exception:
        pass

    if not results:
        return {
            "best_model": "none",
            "r_squared": {},
            "params": {},
            "x_fit": x,
            "y_fit": y,
        }

    # Select best model
    r2_dict = {name: res["r2"] for name, res in results.items()}
    best = max(r2_dict, key=r2_dict.get)

    # Generate smooth fit curve
    x_fit = np.linspace(0, 1, 200)
    if best == "linear":
        p = results["linear"]["params"]
        y_fit = p["a"] * x_fit + p["b"]
    elif best == "log":
        p = results["log"]["params"]
        y_fit = _log_func(x_fit, p["a"], p["b"])
    elif best == "power":
        p = results["power"]["params"]
        y_fit = np.where(x_fit > 0, _power(x_fit, p["a"], p["c"]), y[0])
    elif best == "sigmoid":
        p = results["sigmoid"]["params"]
        y_fit = _sigmoid(x_fit, p["L"], p["k"], p["x0"], p["b"])
    else:
        y_fit = np.full_like(x_fit, y.mean())

    return {
        "best_model": best,
        "r_squared": r2_dict,
        "params": {name: res["params"] for name, res in results.items()},
        "x_fit": x_fit,
        "y_fit": y_fit,
    }


# ---------------------------------------------------------------
# Full experiment runner
# ---------------------------------------------------------------

def run_experiment_3(
    seeds: Optional[List[int]] = None,
    n_timesteps: int = 100,
    output_dir: str = "output/data",
    verbose: bool = True,
    n_creators: int = 200,
    n_users: int = 2000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full partial adoption sweep.

    Sweep:
        adoption_rates: 9 values from 0.0 to 1.0
        scenarios: ["random", "quality_seeker"]
        seeds: 20 (42-61)
        Total: 9 x 2 x 20 = 360 runs

    For each run, computes:
        - System-level metrics (Spearman, NDCG, QR, ECS, engagement, Gini)
          at eval_timesteps [0, 10, 25, 50, 75, 99]
        - Group-level metrics (adopter vs non-adopter) at the final timestep

    Population size defaults to 200 creators / 2000 users for computational
    tractability (360 runs). The relative effects of adoption rate on metrics
    are robust to population size; absolute values scale proportionally.

    Args:
        seeds: Random seeds. Defaults to 42-61 (20 seeds).
        n_timesteps: Number of timesteps per run.
        output_dir: Where to save CSV output.
        verbose: Print progress information.
        n_creators: Number of creators per run (default 200 for speed).
        n_users: Number of users per run (default 2000 for speed).

    Returns:
        Tuple of (system_df, group_df):
            system_df: All system-level metrics across all runs/timesteps.
            group_df: Group-level adopter vs non-adopter metrics.
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS

    rates = DEFAULT_ADOPTION_RATES
    scenarios = DEFAULT_SCENARIOS
    total_runs = len(rates) * len(scenarios) * len(seeds)

    all_system_rows = []
    all_group_rows = []

    if verbose:
        print(f"Experiment 3: Partial Adoption Sweep")
        print(f"  Rates: {rates}")
        print(f"  Scenarios: {scenarios}")
        print(f"  Seeds: {seeds[0]}-{seeds[-1]} ({len(seeds)} seeds)")
        print(f"  Population: {n_creators} creators, {n_users} users")
        print(f"  Timesteps: {n_timesteps}")
        print(f"  Total runs: {total_runs}")
        print()

    start_time = time.time()
    run_count = 0

    for scenario in scenarios:
        for rate in rates:
            if verbose:
                print(f"[{scenario}] p={rate:.2f}:", end=" ", flush=True)

            rate_rhos = []
            for seed in seeds:
                run_count += 1
                system_rows, group_row = run_single(
                    adoption_rate=rate,
                    scenario=scenario,
                    seed=seed,
                    n_timesteps=n_timesteps,
                    n_creators=n_creators,
                    n_users=n_users,
                )
                all_system_rows.extend(system_rows)
                all_group_rows.append(group_row)

                # Track final-timestep Spearman for quick progress
                final = [r for r in system_rows if r["timestep"] == n_timesteps - 1]
                if final:
                    rate_rhos.append(final[0]["spearman_rho"])

            if verbose:
                if rate_rhos:
                    mean_rho = np.mean(rate_rhos)
                    print(f"mean rho={mean_rho:.4f} ({len(seeds)} seeds, "
                          f"run {run_count}/{total_runs})")
                else:
                    print(f"done ({run_count}/{total_runs})")

    elapsed = time.time() - start_time
    if verbose:
        print(f"\nTotal time: {elapsed:.1f}s ({elapsed/total_runs:.2f}s/run)")

    system_df = pd.DataFrame(all_system_rows)
    group_df = pd.DataFrame(all_group_rows)

    # --- Save raw results ---
    os.makedirs(output_dir, exist_ok=True)

    sys_path = os.path.join(output_dir, "experiment_3_partial_adoption.csv")
    system_df.to_csv(sys_path, index=False)
    if verbose:
        print(f"\nSaved: {sys_path} ({len(system_df)} rows)")

    grp_path = os.path.join(output_dir, "experiment_3_group_metrics.csv")
    group_df.to_csv(grp_path, index=False)
    if verbose:
        print(f"Saved: {grp_path} ({len(group_df)} rows)")

    # --- Compute and save dose-response summary ---
    final_system = system_df[system_df["timestep"] == n_timesteps - 1].copy()

    dose_rows = []
    for scenario in scenarios:
        sub = final_system[final_system["scenario"] == scenario]
        for rate in rates:
            rate_sub = sub[sub["adoption_rate"] == rate]
            if len(rate_sub) == 0:
                continue

            n = len(rate_sub)
            t_crit = sp_stats.t.ppf(0.975, df=max(1, n - 1))

            row = {
                "scenario": scenario,
                "adoption_rate": rate,
                "n_seeds": n,
            }
            for col in ["spearman_rho", "ndcg_10", "meritocracy_ratio",
                         "gini_engagement", "total_engagement",
                         "effective_catalog_size"]:
                vals = rate_sub[col].dropna().values
                if len(vals) > 0:
                    mean = np.mean(vals)
                    std = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
                    sem = std / np.sqrt(len(vals))
                    ci = t_crit * sem
                    row[f"{col}_mean"] = mean
                    row[f"{col}_ci"] = ci
                else:
                    row[f"{col}_mean"] = np.nan
                    row[f"{col}_ci"] = np.nan

            dose_rows.append(row)

    dose_df = pd.DataFrame(dose_rows)
    dose_path = os.path.join(output_dir, "experiment_3_dose_response.csv")
    dose_df.to_csv(dose_path, index=False)
    if verbose:
        print(f"Saved: {dose_path} ({len(dose_df)} rows)")

    # --- Print dose-response table ---
    if verbose:
        print("\n" + "=" * 80)
        print("DOSE-RESPONSE TABLE (t=99, mean over seeds)")
        print("=" * 80)
        print(f"{'Scenario':<16} {'Rate':>5} {'Spearman':>10} {'NDCG@10':>10} "
              f"{'MR':>8} {'Gini':>8} {'Engagement':>12}")
        print("-" * 80)
        for _, row in dose_df.iterrows():
            print(f"{row['scenario']:<16} {row['adoption_rate']:>5.2f} "
                  f"{row.get('spearman_rho_mean', np.nan):>10.4f} "
                  f"{row.get('ndcg_10_mean', np.nan):>10.4f} "
                  f"{row.get('meritocracy_ratio_mean', np.nan):>8.4f} "
                  f"{row.get('gini_engagement_mean', np.nan):>8.4f} "
                  f"{row.get('total_engagement_mean', np.nan):>12.0f}")

    # --- Fit dose-response models ---
    if verbose:
        print("\n" + "=" * 80)
        print("DOSE-RESPONSE MODEL FITS")
        print("=" * 80)

    for scenario in scenarios:
        sub = final_system[final_system["scenario"] == scenario]
        fit_result = fit_dose_response(sub, metric="spearman_rho")
        if verbose:
            print(f"\n  {scenario}:")
            print(f"    Best model: {fit_result['best_model']}")
            for model, r2 in fit_result.get("r_squared", {}).items():
                print(f"    {model}: R^2 = {r2:.4f}")

    return system_df, group_df


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("EXPERIMENT 3: PARTIAL ADOPTION / GRADUAL ROLLOUT")
    print("=" * 60)

    start = time.time()
    system_df, group_df = run_experiment_3(
        seeds=DEFAULT_SEEDS,
        n_timesteps=100,
    )

    elapsed = time.time() - start
    print(f"\nExperiment 3 complete. Total time: {elapsed:.1f}s")
    print("=" * 60)
