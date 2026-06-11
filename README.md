# MLB Hit Prediction Model

A simple GitHub-ready Streamlit app for uploading Baseball Savant CSV files and ranking hitters by estimated hit probability.

## Files

```text
baseball-hit-model/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── sample.csv
```

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## How to Deploy on Streamlit Cloud

1. Create a GitHub repository.
2. Upload these files.
3. Go to Streamlit Community Cloud.
4. Connect your GitHub account.
5. Select this repository.
6. Set the main file path to:

```text
app.py
```

7. Deploy.

## How to Use

1. Export a CSV from Baseball Savant.
2. Upload it inside the app sidebar.
3. Review the rankings dashboard.
4. Download the ranked output CSV.

## Model Notes

This starter model looks for common columns such as:

- player_name
- ba / avg
- xba
- hard_hit_percent / hard_hit%
- launch_speed / avg_exit_velocity
- k_percent / k%

Missing columns are skipped automatically so the app does not crash.
