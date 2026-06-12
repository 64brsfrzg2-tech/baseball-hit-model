import numpy as np
import pandas as pd


def safe_col(df, names, default=0):
    for name in names:
        if name in df.columns:
            return pd.to_numeric(df[name], errors='coerce').fillna(default)
    return pd.Series(default, index=df.index)


def build_features(df):
    """Create model features from Baseball Savant-style columns when available."""
    df = df.copy()

    df['exit_velocity'] = safe_col(df, ['launch_speed', 'exit_velocity', 'avg_exit_velocity'])
    df['launch_angle'] = safe_col(df, ['launch_angle'])
    df['hard_hit'] = safe_col(df, ['hard_hit', 'hard_hit_percent', 'hardhit_percent'])
    df['barrel'] = safe_col(df, ['barrel', 'barrel_percent', 'barrel_batted_rate'])
    df['xba'] = safe_col(df, ['estimated_ba_using_speedangle', 'xba', 'est_ba'])
    df['woba'] = safe_col(df, ['woba_value', 'woba'])
    df['bat_speed_proxy'] = (df['exit_velocity'] / 100).clip(0, 1.25)

    # Simple contact-quality score from available columns.
    df['quality_score'] = (
        0.35 * df['xba'].clip(0, 1) +
        0.20 * df['bat_speed_proxy'].clip(0, 1) +
        0.15 * (df['hard_hit'] / 100).clip(0, 1) +
        0.15 * (df['barrel'] / 100).clip(0, 1) +
        0.15 * df['woba'].clip(0, 1)
    )

    df['quality_score'] = df['quality_score'].replace([np.inf, -np.inf], 0).fillna(0)
    return df
