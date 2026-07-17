# S&P 500 ML Trading Pipeline

## Overview
This repository implements an end-to-end, reproducible machine-learning pipeline that builds a Buy/Hold/Sell policy for the S&P 500, using SPY as a tradable market proxy. The pipeline covers data acquisition, validation, storage, feature engineering, analysis, model training, and evaluation with saved artifacts.

## Quickstart
1. Create the environment: `conda env create -f environment.yml`
2. Activate it: `conda activate daps-final`
3. Run the pipeline: `python main.py`

## Outputs
Artifacts are written under `artifacts/`:
- `artifacts/data/marketdata.sqlite`: SQLite DB with raw and clean tables
- `artifacts/data/raw/`: cached raw snapshots
- `artifacts/data/clean/`: cleaned CSVs
- `artifacts/data/datasets/`: train/val/test NPZ datasets + summaries
- `artifacts/figures/`: plots (missingness, correlations, ablations, backtests)
- `artifacts/metrics/`: metrics + reports (validation, training history, test results)
- `artifacts/models/`: model checkpoint + selected config
- `artifacts/logs/`: pipeline logs

## Project layout
```
main.py
src/
  config.py
  utils.py
  pipeline.py
  data/
    acquisition.py
    storage.py
    features.py
  analysis/
    feature_analysis.py
  models/
    training.py
    evaluation.py
artifacts/
```

## Pipeline stages
- **Acquisition**: SPY OHLCV from Stooq; macro series from FRED; cached raw snapshots + provenance.
- **Validation + storage**: schema checks, cleaning, alignment; stored in SQLite (raw + clean).
- **Dataset**: feature frame, labels, sequence windows, and time-based train/val/test splits.
- **Analysis**: missingness, distributions, correlations, and ablations with plots.
- **Training**: time-budgeted LSTM policy model selection + checkpointing.
- **Evaluation**: test metrics, baselines, and a long-only backtest.

## Notes
- Single entrypoint: `main.py`.
- Configuration lives in `src/config.py`.
- SPY is used as a liquid, tradable proxy for the S&P 500 index.
- This project is for research and educational purposes and is not financial advice.
