# Day 29 — Gradient Boosting & Ensemble Learning

## Overview

Trained and evaluated LightGBM and XGBoost models to predict Bitcoin price direction using one year of real BTC/USDT 1-minute market data.

## Technologies

- Python
- Pandas / NumPy
- LightGBM
- XGBoost
- Scikit-learn
- Matplotlib

## Dataset

- Source: Binance via CCXT
- Asset: BTC/USDT
- Timeframe: 1 minute
- Historical period: approximately one year
- Features: 9 engineered market features
- Prediction horizons: 5, 15, and 30 minutes

## Models

1. LightGBM
2. XGBoost
3. 50/50 LightGBM + XGBoost ensemble

## Validation Results

| Horizon | Model | Accuracy | ROC AUC |
|---|---|---:|---:|
| 5m | LightGBM | 52.16% | 0.5285 |
| 5m | XGBoost | 52.15% | 0.5280 |
| 15m | LightGBM | 51.29% | 0.5319 |
| 15m | XGBoost | 52.29% | 0.5336 |
| 30m | LightGBM | 52.39% | 0.5309 |
| 30m | XGBoost | 52.28% | 0.5304 |

## Ensemble Results

| Horizon | Ensemble ROC AUC | Brier Score |
|---|---:|---:|
| 5m | 0.5284 | 0.2494 |
| 15m | 0.5336 | 0.2496 |
| 30m | 0.5310 | 0.2493 |

The ensemble provided no meaningful improvement over the individual models.

## Final Test Evaluation

LightGBM test results:

- 5m ROC AUC: 0.526
- 15m ROC AUC: 0.523
- 30m ROC AUC: 0.512

The results demonstrate weak predictive performance and limited generalization.

## Key Lessons

- Gradient boosting for time-series classification.
- LightGBM and XGBoost training.
- Chronological train/validation/test splits.
- Purging overlapping future-label periods.
- Early stopping and feature importance.
- Probability evaluation using ROC AUC, Brier score, and log loss.
- Comparing models against historical baselines.
- Why ensemble learning does not always improve predictions.
- Why small validation improvements do not necessarily generalize.

## Conclusion

LightGBM and XGBoost showed marginal predictive signals, but neither model demonstrated sufficiently reliable performance for trading.

The next step is investigating market microstructure, including order book imbalance, bid-ask spread, and trade flow.

**Status:** Completed