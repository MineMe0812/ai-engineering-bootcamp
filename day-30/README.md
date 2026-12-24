# Day 30 — BTC Market Microstructure Engineering & Forecasting

## Overview

Day 30 focused on building an end-to-end Bitcoin (BTC/USDT) market microstructure forecasting pipeline using real Binance market data.

The project collects individual market trades and order book snapshots, stores them in PostgreSQL, synchronizes the data into 10-second observations, engineers microstructure features, generates future-return labels, and trains LightGBM forecasting models.

The objective was to investigate whether short-term order flow and liquidity information contains predictive information about BTC price movements.

**Important:** The initial results are promising but do not establish a profitable trading strategy. The model is not production-ready for live trading.

## Learning Objectives

- Collect real-time cryptocurrency trades using CCXT.
- Retrieve and persist order book snapshots.
- Build reliable incremental trade ingestion.
- Store market microstructure data in PostgreSQL.
- Synchronize trades and order book observations.
- Engineer time-aware microstructure features.
- Generate future-return classification labels.
- Create chronological train/validation/test datasets.
- Train and evaluate LightGBM models.
- Analyze out-of-sample performance and prediction stability.

## Technology Stack

- Python 3.10
- CCXT
- Binance public market data
- PostgreSQL 17
- SQLAlchemy
- Alembic
- Pandas
- NumPy
- LightGBM
- Scikit-learn
- Joblib

## System Architecture

```text
Binance BTC/USDT
       |
       +------------------+
       |                  |
   Market Trades      Order Book
       |                  |
       v                  v
  CCXT Trade         CCXT Order Book
  Collector           Collector
       |                  |
       v                  v
       PostgreSQL Database
               |
               v
     Synchronized 10s Dataset
               |
               v
       Feature Engineering
               |
               v
       Future Return Labels
               |
               v
     Chronological Data Split
               |
               v
        LightGBM Training
               |
               v
      Out-of-Sample Evaluation
               |
               v
       Stability Analysis
```

## 1. Market Data Collection

Collected real BTC/USDT market data from Binance using CCXT.

### Individual trades

Implemented incremental trade ingestion using Binance trade IDs.

Features:
- Sequential trade ID tracking.
- Incremental fetching using `fromId`.
- Duplicate prevention through PostgreSQL constraints.
- Batch insertion to avoid database parameter limits.
- Transaction handling and error management.

### Order book snapshots

Collected order book information and calculated:

- Best bid.
- Best ask.
- Mid-price.
- Bid-ask spread.
- Spread in basis points.
- Bid volume.
- Ask volume.
- Order book imbalance.

### PostgreSQL persistence

Created the `market_trades` and `order_book_snapshots` tables.

Added indexes for timestamp-based queries and symbol filtering.

## 2. Synchronized Microstructure Dataset

Combined trade aggregations and order book snapshots into 10-second observations.

Order book matching used backward `merge_asof` with a maximum snapshot age of five seconds.

### Final collection results

| Metric | Result |
|---|---:|
| Total intervals | 10,615 |
| Matched observations | 10,264 |
| Unmatched observations | 351 |
| Match rate | 96.69% |
| Duplicate timestamps | 0 |
| Expected 10-second intervals | 10,614 |
| Unexpected intervals | 0 |
| Maximum snapshot age | 4.74 seconds |
| Average snapshot age | 0.752 seconds |

Data coverage was approximately 29.5 hours.

Unmatched observations were preserved for auditing and excluded from the initial modeling dataset.

## 3. Feature Engineering

Created microstructure features using exact timestamp matching rather than assuming every row represents consecutive 10-second intervals.

### Model features

1. `trade_count`
2. `total_volume`
3. `trade_imbalance`
4. `order_book_imbalance`
5. `spread_bps`
6. `bid_volume`
7. `ask_volume`
8. `snapshot_age_seconds`
9. `return_10s`
10. `return_20s`
11. `return_30s`
12. `volatility_1m`
13. `volume_change`
14. `trade_count_change`
15. `trade_book_difference`

The feature engineering pipeline handles timestamp gaps, rolling-window warm-up periods, missing values, and invalid numerical values.

Future returns were calculated using exact future timestamps at 10, 30, and 60 seconds.

## 4. Target Engineering

Created three binary classification targets:

- `target_10s`
- `target_30s`
- `target_60s`

Label definitions:

- Positive future mid-price return = UP (1).
- Negative future mid-price return = DOWN (0).
- Zero future return = NEUTRAL.
- Missing future observation = UNAVAILABLE.

Neutral and unavailable observations were excluded from binary model training.

### Label distribution

| Horizon | UP | DOWN | Neutral | Unavailable | Valid |
|---|---:|---:|---:|---:|---:|
| 10s | 4,643 | 4,661 | 947 | 13 | 9,304 |
| 30s | 5,105 | 5,061 | 72 | 26 | 10,166 |
| 60s | 5,113 | 5,088 | 20 | 43 | 10,201 |

## 5. Chronological Dataset Splitting

Used chronological train/validation/test separation to avoid random splitting and reduce future information leakage.

Applied target-horizon purging at the train/validation boundaries.

| Horizon | Training | Validation | Test |
|---|---:|---:|---:|
| 10s | 6,427 | 1,375 | 1,426 |
| 30s | 7,087 | 1,483 | 1,514 |
| 60s | 7,109 | 1,490 | 1,514 |

The final test period was kept separate from model selection.

## 6. LightGBM Training

Trained independent LightGBM binary classification models for the three prediction horizons.

Configuration:

- Estimators: 500 maximum.
- Learning rate: 0.03.
- Number of leaves: 15.
- Minimum child samples: 50.
- Subsample: 0.8.
- Column sampling: 0.8.
- L1 regularization: 1.0.
- Random state: 42.
- Early stopping: 50 rounds.

### Validation results

| Horizon | Accuracy | ROC AUC | Brier | Log Loss | Best Iteration |
|---|---:|---:|---:|---:|---:|
| 10s | 57.60% | 0.6100 | 0.2449 | 0.6829 | 12 |
| 30s | 48.75% | 0.5402 | 0.2502 | 0.6935 | 2 |
| 60s | 47.11% | 0.5108 | 0.2507 | 0.6945 | 1 |

The 10-second horizon showed the strongest preliminary signal.

The 30-second and 60-second models did not demonstrate convincing predictive performance.

## 7. Final 10-Second Out-of-Sample Test

Selected the 10-second LightGBM model based on validation performance.

Retrained using the combined training and validation datasets with 12 boosting iterations.

Evaluated once on the held-out test dataset.

<|OPENAI|73184|> 

| Metric | Baseline | Model |
|---|---:|---:|
| Accuracy | 49.72% | **56.38%** |
| Balanced accuracy | — | **56.36%** |
| ROC AUC | — | **0.6016** |
| Brier score | 0.2500 | **0.2453** |
| Log loss | 0.6932 | **0.6837** |

Test observations: 1,426.

The model outperformed the majority-class baseline on the evaluated test period.

These results represent an encouraging