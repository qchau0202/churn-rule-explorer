# Churn Rule Explorer

A small Streamlit demo for the project "Selecting Short, Non-Redundant and Reliable Association-Rule Lists for Customer Churn Targeting".
It fits the rule-selection methods (PSG-M and baselines) on the chosen dataset and shows the resulting contact list.

Github repository: 

## Run

    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Streamlit 1.42 or newer is required (tested on 1.42 and 1.68). Use the virtual environment above rather than a global Python, so the pinned versions are used.

The first fit on Telco takes about 8 seconds; results are cached afterwards.

## Structure

    app.py                 user interface
    src/engine.py          FP-Growth, productivity and stability filters, selection methods (from the notebook)
    src/data.py            dataset loading and preparation
    src/charts.py          Plotly figures
    data/                  the three datasets as CSV
    assets/                precomputed cross-validation results from the notebook
    tests/test_engine.py   checks that the notebook's held-out result is reproduced

## Test

    pytest -q

## Notes

- Live results use a stratified 80/20 split (seed 42); all fitting happens on the 80% part.
- The trade-off, cost and evidence panels use cross-validation results exported by the notebook.
- Telco is a fictional provider, mlc_churn is artificial, and the Bank data has unverified origin.
