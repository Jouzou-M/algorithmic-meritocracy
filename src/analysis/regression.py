"""Covariate adjustment analysis via regression.

Trains a regression model:
    engagement = f(content_quality, visibility, creator_history)

Then decomposes the variance explained by each predictor using:
1. Partial R-squared: drop each predictor, measure R-squared loss
2. Standardised coefficients: magnitude of effect per predictor

The key finding should be that visibility explains increasingly more
variance over time while quality explains less, as the feedback loop
compounds.

Connects to Lecture 7 (Causal Inference): covariate adjustment is one
of the standard methods for estimating causal effects when you can
identify and measure the relevant confounders. By controlling for
creator_history (the confounder), we can separate the direct effect
of quality from the indirect effect via visibility.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold


# The three predictors in our causal model
PREDICTORS = ["content_quality", "visibility_allocated", "creator_history_score"]
PREDICTOR_LABELS = {
    "content_quality": "Quality",
    "visibility_allocated": "Visibility",
    "creator_history_score": "History",
}


def fit_engagement_model(df: pd.DataFrame, timestep: int) -> dict:
    """Fit a regression model: engagement ~ quality + visibility + history.

    Returns a dict with model info:
    - coefficients: raw and standardised
    - r_squared: full model R-squared
    - partial_r_squared: for each predictor (unique contribution)
    - n_samples: number of observations

    We use OLS (linear regression) because:
    - Interpretable coefficients
    - Partial R-squared has a clean definition
    - The relationship is approximately linear in our simulation
    - More complex models (GBM, RF) would be harder to decompose

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to fit.

    Returns:
        Dict with model coefficients, R-squared, partial R-squared.
    """
    sub = df[df["timestep"] == timestep].copy()
    if len(sub) < 10:
        return {"error": "insufficient data", "timestep": timestep}

    X = sub[PREDICTORS].values
    y = sub["engagement_received"].values

    # Fit full model
    model = LinearRegression()
    model.fit(X, y)
    r2_full = model.score(X, y)

    # Standardised coefficients (effect per std dev change)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model_std = LinearRegression()
    model_std.fit(X_scaled, y)

    # Partial R-squared: for each predictor, measure how much R-squared
    # drops when we remove it. This is the UNIQUE variance explained.
    partial_r2 = {}
    for i, pred in enumerate(PREDICTORS):
        X_reduced = np.delete(X, i, axis=1)
        model_reduced = LinearRegression()
        model_reduced.fit(X_reduced, y)
        r2_reduced = model_reduced.score(X_reduced, y)
        partial_r2[pred] = max(0.0, r2_full - r2_reduced)

    return {
        "timestep": timestep,
        "n_samples": len(sub),
        "r_squared": r2_full,
        "coefficients": {
            pred: float(model.coef_[i]) for i, pred in enumerate(PREDICTORS)
        },
        "intercept": float(model.intercept_),
        "standardised_coefficients": {
            pred: float(model_std.coef_[i]) for i, pred in enumerate(PREDICTORS)
        },
        "partial_r_squared": partial_r2,
    }


def compute_variance_decomposition(df: pd.DataFrame, timestep: int) -> dict:
    """Decompose engagement variance into quality, visibility, and history.

    Uses partial R-squared: for each predictor, compute R-squared of the full
    model minus R-squared of the model without that predictor.

    The result shows what fraction of engagement variance each predictor
    UNIQUELY explains. Note: partial R-squared values may not sum to the
    full R-squared because of shared variance (multicollinearity).

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to analyse.

    Returns:
        Dict with keys 'quality', 'visibility', 'history', each mapping
        to the fraction of variance uniquely explained.
    """
    result = fit_engagement_model(df, timestep)
    if "error" in result:
        return {"quality": 0, "visibility": 0, "history": 0, "shared": 0}

    pr2 = result["partial_r_squared"]
    total_unique = sum(pr2.values())
    r2_full = result["r_squared"]
    shared = max(0.0, r2_full - total_unique)

    return {
        "quality": pr2["content_quality"],
        "visibility": pr2["visibility_allocated"],
        "history": pr2["creator_history_score"],
        "shared": shared,
        "r_squared_full": r2_full,
        "unexplained": max(0.0, 1.0 - r2_full),
    }


def compute_variance_decomposition_over_time(
    df: pd.DataFrame,
    timesteps: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Compute variance decomposition at each timestep.

    This is the key result for the paper: shows how the balance
    between quality, visibility, and history shifts over time.

    Args:
        df: Full simulation DataFrame.
        timesteps: Which timesteps. None = all.

    Returns:
        DataFrame with columns: timestep, quality, visibility, history,
        shared, r_squared_full, unexplained.
    """
    if timesteps is None:
        timesteps = sorted(df["timestep"].unique())

    rows = []
    for t in timesteps:
        decomp = compute_variance_decomposition(df, t)
        decomp["timestep"] = t
        rows.append(decomp)

    return pd.DataFrame(rows)


def compute_coefficient_trajectories(
    df: pd.DataFrame,
    timesteps: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Track standardised regression coefficients over time.

    Standardised coefficients show the relative importance of each
    predictor in standard deviation units, making them comparable.

    Args:
        df: Full simulation DataFrame.
        timesteps: Which timesteps. None = all.

    Returns:
        DataFrame with columns: timestep, quality_coef, visibility_coef,
        history_coef, r_squared.
    """
    if timesteps is None:
        timesteps = sorted(df["timestep"].unique())

    rows = []
    for t in timesteps:
        result = fit_engagement_model(df, t)
        if "error" in result:
            continue
        std_coefs = result["standardised_coefficients"]
        rows.append({
            "timestep": t,
            "quality_coef": std_coefs["content_quality"],
            "visibility_coef": std_coefs["visibility_allocated"],
            "history_coef": std_coefs["creator_history_score"],
            "r_squared": result["r_squared"],
        })

    return pd.DataFrame(rows)


def fit_engagement_model_cv(
    df: pd.DataFrame,
    timestep: int,
    n_folds: int = 5,
) -> dict:
    """Fit engagement model with k-fold cross-validation.

    Reports out-of-sample R-squared alongside in-sample, confirming
    the model isn't overfitting.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to fit.
        n_folds: Number of CV folds.

    Returns:
        Dict with cv_r2_mean, cv_r2_std, train_r2_mean, partial_r2_cv.
    """
    sub = df[df["timestep"] == timestep].copy()
    if len(sub) < n_folds * 2:
        return {"error": "insufficient data", "timestep": timestep}

    X = sub[PREDICTORS].values
    y = sub["engagement_received"].values

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    test_r2s = []
    train_r2s = []

    for train_idx, test_idx in kf.split(X):
        model = LinearRegression()
        model.fit(X[train_idx], y[train_idx])
        train_r2s.append(model.score(X[train_idx], y[train_idx]))
        test_r2s.append(model.score(X[test_idx], y[test_idx]))

    # Cross-validated partial R-squared
    partial_r2_cv = {}
    for i, pred in enumerate(PREDICTORS):
        X_reduced = np.delete(X, i, axis=1)
        test_r2s_reduced = []
        for train_idx, test_idx in kf.split(X):
            model_r = LinearRegression()
            model_r.fit(X_reduced[train_idx], y[train_idx])
            test_r2s_reduced.append(model_r.score(X_reduced[test_idx], y[test_idx]))
        partial_r2_cv[pred] = max(0.0, np.mean(test_r2s) - np.mean(test_r2s_reduced))

    return {
        "timestep": timestep,
        "cv_r2_mean": np.mean(test_r2s),
        "cv_r2_std": np.std(test_r2s),
        "train_r2_mean": np.mean(train_r2s),
        "partial_r2_cv": partial_r2_cv,
    }


def fit_engagement_model_glm(
    df: pd.DataFrame,
    timestep: int,
    family: str = "poisson",
) -> dict:
    """Fit engagement model using GLM (Poisson or Negative Binomial).

    Robustness check against OLS assumptions. Engagement is count data.

    Args:
        df: Full simulation DataFrame.
        timestep: Which timestep to fit.
        family: 'poisson' or 'negative_binomial'.

    Returns:
        Dict with coefficients, AIC, pseudo_r2, deviance.
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        return {"error": "statsmodels not installed", "timestep": timestep}

    sub = df[df["timestep"] == timestep].copy()
    if len(sub) < 10:
        return {"error": "insufficient data", "timestep": timestep}

    X = sub[PREDICTORS].values
    y = sub["engagement_received"].values.astype(float)

    X_const = sm.add_constant(X)

    try:
        if family == "poisson":
            model = sm.GLM(y, X_const, family=sm.families.Poisson())
        elif family == "negative_binomial":
            model = sm.GLM(y, X_const, family=sm.families.NegativeBinomial())
        else:
            return {"error": f"Unknown family: {family}", "timestep": timestep}

        result = model.fit(disp=False)
        coefs = {pred: float(result.params[i + 1]) for i, pred in enumerate(PREDICTORS)}

        null_model = sm.GLM(y, np.ones_like(y), family=model.family)
        null_result = null_model.fit(disp=False)
        pseudo_r2 = 1 - (result.llf / null_result.llf) if null_result.llf != 0 else 0

        return {
            "timestep": timestep,
            "family": family,
            "coefficients": coefs,
            "aic": result.aic,
            "bic": result.bic,
            "pseudo_r2": pseudo_r2,
            "deviance": result.deviance,
            "pearson_chi2": result.pearson_chi2,
            "df_resid": result.df_resid,
        }
    except Exception as e:
        return {"error": str(e), "timestep": timestep}
