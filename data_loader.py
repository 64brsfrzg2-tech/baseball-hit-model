import pandas as pd


def load_csv(uploaded_file):
    """Load uploaded CSV safely."""
    return pd.read_csv(uploaded_file)


def clean_columns(df):
    """Normalize column names for easier matching."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(' ', '_') for c in df.columns]
    return df
