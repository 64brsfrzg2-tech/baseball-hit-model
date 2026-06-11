import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="MLB Hit Prediction Model",
    page_icon="⚾",
    layout="wide"
)

st.title("⚾ MLB Hit Prediction Model")
st.caption("Upload a Baseball Savant CSV, review hitter data, and rank players by estimated hit probability.")

# -----------------------------
# Helper Functions
# -----------------------------

@st.cache_data
def load_csv(file):
    return pd.read_csv(file)


def safe_column(df, possible_names):
    """Return the first matching column name from a list of possible names."""
    lower_map = {c.lower().strip(): c for c in df.columns}
    for name in possible_names:
        key = name.lower().strip()
        if key in lower_map:
            return lower_map[key]
    return None


def build_hit_score(df):
    """
    Simple beginner-friendly model.
    Uses available Baseball Savant-style columns if present.
    Missing columns are skipped automatically.
    """
    scored = df.copy()

    # Common possible column names from Baseball Savant exports or user-created sheets
    player_col = safe_column(scored, ["player_name", "batter_name", "name", "player"])
    ba_col = safe_column(scored, ["ba", "batting_avg", "avg", "hit_rate"])
    xba_col = safe_column(scored, ["xba", "estimated_ba", "expected_ba"])
    hard_hit_col = safe_column(scored, ["hard_hit_percent", "hard_hit%", "hard_hit_rate"])
    ev_col = safe_column(scored, ["launch_speed", "avg_exit_velocity", "exit_velocity", "ev"])
    k_col = safe_column(scored, ["k_percent", "k%", "strikeout_percent", "strikeout_rate"])

    # Start with a neutral baseline
    scored["model_score"] = 0.50

    # Add positive signals
    if ba_col:
        scored["model_score"] += pd.to_numeric(scored[ba_col], errors="coerce").fillna(0) * 0.80
    if xba_col:
        scored["model_score"] += pd.to_numeric(scored[xba_col], errors="coerce").fillna(0) * 1.00
    if hard_hit_col:
        hh = pd.to_numeric(scored[hard_hit_col], errors="coerce").fillna(0)
        if hh.max() > 1:
            hh = hh / 100
        scored["model_score"] += hh * 0.20
    if ev_col:
        ev = pd.to_numeric(scored[ev_col], errors="coerce").fillna(scored[ev_col].median() if pd.api.types.is_numeric_dtype(scored[ev_col]) else 88)
        scored["model_score"] += ((ev - 88) / 20).clip(-0.20, 0.20)

    # Subtract strikeout risk
    if k_col:
        k = pd.to_numeric(scored[k_col], errors="coerce").fillna(0)
        if k.max() > 1:
            k = k / 100
        scored["model_score"] -= k * 0.25

    # Convert score into a rough probability range
    scored["hit_probability"] = scored["model_score"].clip(0.05, 0.85)
    scored["hit_probability_%"] = (scored["hit_probability"] * 100).round(1)

    if player_col:
        scored = scored.rename(columns={player_col: "Player"})
    else:
        scored["Player"] = scored.index.astype(str)

    return scored.sort_values("hit_probability", ascending=False)


# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.header("Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload Baseball Savant CSV", type=["csv"])

st.sidebar.header("Filters")
top_n = st.sidebar.slider("Show Top N Players", min_value=5, max_value=100, value=25, step=5)

st.sidebar.header("Model Notes")
st.sidebar.write(
    "This starter version uses available Savant-style stats such as AVG, xBA, hard-hit rate, "
    "exit velocity, and strikeout rate. It safely skips columns that are missing."
)

# -----------------------------
# Main App
# -----------------------------

if uploaded_file is None:
    st.info("Upload a Baseball Savant CSV from the sidebar to begin.")

    st.subheader("Expected GitHub files")
    st.code(
        """baseball-hit-model/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── sample.csv""",
        language="text"
    )

else:
    try:
        df = load_csv(uploaded_file)
        st.success("CSV loaded successfully.")

        tab1, tab2, tab3 = st.tabs(["Rankings", "Data Preview", "Columns"])

        with tab1:
            ranked = build_hit_score(df)

            st.subheader("Top Hit Probability Rankings")
            show_cols = ["Player", "hit_probability_%"]
            optional_cols = [
                "ba", "xba", "hard_hit_percent", "hard_hit%", "launch_speed",
                "avg_exit_velocity", "k_percent", "k%"
            ]
            for col in ranked.columns:
                if col.lower() in [c.lower() for c in optional_cols] and col not in show_cols:
                    show_cols.append(col)

            st.dataframe(ranked[show_cols].head(top_n), use_container_width=True)

            csv = ranked.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Rankings CSV",
                data=csv,
                file_name="mlb_hit_rankings.csv",
                mime="text/csv"
            )

        with tab2:
            st.subheader("Uploaded Data Preview")
            st.dataframe(df.head(100), use_container_width=True)

        with tab3:
            st.subheader("Columns Detected")
            st.write(list(df.columns))

    except Exception as e:
        st.error("Something went wrong loading or scoring the CSV.")
        st.exception(e)
