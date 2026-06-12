import streamlit as st
import pandas as pd
import plotly.express as px

from models.data_loader import load_csv, clean_columns
from models.feature_engineering import build_features
from models.hit_models import (
    logistic_hit_probability,
    poisson_hit_model,
    monte_carlo_model,
    regression_model,
    combined_engine,
)

st.set_page_config(page_title='MLB Hit Engine', page_icon='⚾', layout='wide')

st.title('⚾ MLB Hit Engine')
st.caption('Upload a Baseball Savant/statcast CSV and rank hitters by hit probability.')

with st.expander('How to use this app', expanded=True):
    st.write('1. Export a CSV from Baseball Savant or your MLB data source.')
    st.write('2. Upload it below.')
    st.write('3. The app builds model scores and ranks players.')
    st.write('4. Use the dashboard on your phone to compare players quickly.')

uploaded_file = st.file_uploader('Upload Baseball Savant CSV', type=['csv'])

if uploaded_file is None:
    st.info('Upload a CSV to start. Required columns are flexible, but Savant columns like player_name, launch_speed, launch_angle, xba, woba_value, hard_hit_percent, or barrel_percent help.')
    st.stop()

try:
    df = load_csv(uploaded_file)
    df = clean_columns(df)
except Exception as e:
    st.error(f'Could not read CSV: {e}')
    st.stop()

if df.empty:
    st.warning('Your CSV loaded, but it has no rows.')
    st.stop()

# Let user choose player column.
possible_name_cols = [c for c in df.columns if c in ['player_name', 'batter_name', 'name', 'player', 'batter']]
default_name = possible_name_cols[0] if possible_name_cols else df.columns[0]
player_col = st.selectbox('Player/name column', options=list(df.columns), index=list(df.columns).index(default_name))

# Build and run models.
model_df = build_features(df)
model_df = logistic_hit_probability(model_df)
model_df = poisson_hit_model(model_df)
model_df = monte_carlo_model(model_df)
model_df = regression_model(model_df)
model_df = combined_engine(model_df)
model_df['player_display'] = model_df[player_col].astype(str)

# If many rows per player, aggregate to player level.
agg = model_df.groupby('player_display', as_index=False).agg({
    'combined_hit_score': 'mean',
    'hit_prob_model': 'mean',
    'poisson_1plus_hit_prob': 'mean',
    'monte_carlo_1plus_hit_prob': 'mean',
    'linear_regression_hit_prob': 'mean',
    'quality_score': 'mean',
})
agg = agg.sort_values('combined_hit_score', ascending=False).reset_index(drop=True)
agg['rank'] = agg.index + 1

st.subheader('Top Hit Rankings')
col1, col2, col3 = st.columns(3)
col1.metric('Players/Rows Ranked', len(agg))
col2.metric('Best Score', f"{agg['combined_hit_score'].max():.1%}")
col3.metric('Average Score', f"{agg['combined_hit_score'].mean():.1%}")

top_n = st.slider('Show top players', 5, min(100, len(agg)), min(25, len(agg)))
show = agg.head(top_n).copy()

st.dataframe(
    show[[
        'rank', 'player_display', 'combined_hit_score', 'hit_prob_model',
        'poisson_1plus_hit_prob', 'monte_carlo_1plus_hit_prob',
        'linear_regression_hit_prob', 'quality_score'
    ]].style.format({
        'combined_hit_score': '{:.1%}',
        'hit_prob_model': '{:.1%}',
        'poisson_1plus_hit_prob': '{:.1%}',
        'monte_carlo_1plus_hit_prob': '{:.1%}',
        'linear_regression_hit_prob': '{:.1%}',
        'quality_score': '{:.3f}',
    }),
    use_container_width=True,
)

fig = px.bar(
    show.sort_values('combined_hit_score'),
    x='combined_hit_score',
    y='player_display',
    orientation='h',
    title='Top Combined Hit Scores',
    labels={'combined_hit_score': 'Combined Hit Score', 'player_display': 'Player'}
)
st.plotly_chart(fig, use_container_width=True)

st.subheader('Betting Engine View')
st.write('This does not guarantee wins. It is a ranking tool to help compare players and avoid guessing.')

edge_threshold = st.slider('Minimum score to show as a candidate', 0.40, 0.90, 0.62, 0.01)
candidates = agg[agg['combined_hit_score'] >= edge_threshold].copy()

if candidates.empty:
    st.warning('No players meet that threshold. Lower the threshold or upload stronger data.')
else:
    st.success(f'{len(candidates)} players meet your threshold.')
    st.dataframe(
        candidates[['rank', 'player_display', 'combined_hit_score', 'poisson_1plus_hit_prob', 'monte_carlo_1plus_hit_prob']].style.format({
            'combined_hit_score': '{:.1%}',
            'poisson_1plus_hit_prob': '{:.1%}',
            'monte_carlo_1plus_hit_prob': '{:.1%}',
        }),
        use_container_width=True,
    )

csv = agg.to_csv(index=False).encode('utf-8')
st.download_button(
    'Download rankings as CSV',
    data=csv,
    file_name='mlb_hit_rankings.csv',
    mime='text/csv',
)

st.subheader('Raw Uploaded Data Preview')
st.dataframe(df.head(50), use_container_width=True)
