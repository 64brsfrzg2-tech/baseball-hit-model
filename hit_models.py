import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def logistic_hit_probability(df):
    """Rule-based logistic style hit probability."""
    df = df.copy()
    q = df.get('quality_score', pd.Series(0, index=df.index)).fillna(0)
    ev = df.get('exit_velocity', pd.Series(0, index=df.index)).fillna(0)
    xba = df.get('xba', pd.Series(0, index=df.index)).fillna(0)

    raw = -1.10 + 2.4 * q + 1.5 * xba + 0.008 * (ev - 88)
    df['hit_prob_model'] = 1 / (1 + np.exp(-raw))
    df['hit_prob_model'] = df['hit_prob_model'].clip(0.05, 0.78)
    return df


def poisson_hit_model(df):
    """Estimate chance of at least one hit using Poisson approximation."""
    df = df.copy()
    p = df.get('hit_prob_model', pd.Series(0.25, index=df.index)).fillna(0.25)
    expected_ab = 4.0
    lam = (p * expected_ab).clip(0.05, 3.0)
    df['expected_hits_poisson'] = lam
    df['poisson_1plus_hit_prob'] = 1 - np.exp(-lam)
    df['poisson_1plus_hit_prob'] = df['poisson_1plus_hit_prob'].clip(0.05, 0.95)
    return df


def monte_carlo_model(df, sims=5000, seed=42):
    """Simulate at least one hit over estimated 4 at-bats."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    p = df.get('hit_prob_model', pd.Series(0.25, index=df.index)).fillna(0.25).clip(0.01, 0.85)
    results = []
    for prob in p:
        hits = rng.binomial(n=4, p=float(prob), size=sims)
        results.append((hits >= 1).mean())
    df['monte_carlo_1plus_hit_prob'] = results
    return df


def regression_model(df):
    """Small internal regression blend using engineered features as predictors."""
    df = df.copy()
    feature_cols = ['quality_score', 'xba', 'bat_speed_proxy', 'hard_hit', 'barrel']
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0

    # Synthetic target from the same feature family. This keeps the app usable without labeled training data.
    y = (
        0.22 +
        0.48 * df['quality_score'].fillna(0) +
        0.20 * df['xba'].fillna(0) +
        0.06 * df['bat_speed_proxy'].fillna(0)
    ).clip(0.05, 0.80)

    X = df[feature_cols].fillna(0)
    model = LinearRegression()
    model.fit(X, y)
    df['linear_regression_hit_prob'] = model.predict(X).clip(0.05, 0.80)
    return df


def combined_engine(df):
    """Blend all model outputs into one final ranking score."""
    df = df.copy()
    needed = {
        'hit_prob_model': 0.25,
        'poisson_1plus_hit_prob': 0.55,
        'monte_carlo_1plus_hit_prob': 0.55,
        'linear_regression_hit_prob': 0.25,
    }
    for col, default in needed.items():
        if col not in df.columns:
            df[col] = default

    df['combined_hit_score'] = (
        0.30 * df['hit_prob_model'] +
        0.25 * df['poisson_1plus_hit_prob'] +
        0.25 * df['monte_carlo_1plus_hit_prob'] +
        0.20 * df['linear_regression_hit_prob']
    ).clip(0, 1)

    df['rank'] = df['combined_hit_score'].rank(ascending=False, method='dense').astype(int)
    return df.sort_values('combined_hit_score', ascending=False)
