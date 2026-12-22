# Day 28 — Real Crypto Market Data Engineering

## Overview

Day 28 focused on collecting, validating, processing, and storing real cryptocurrency market data for future AI prediction systems.

## Technologies

- Python
- CCXT
- Binance public market data API
- Pandas
- SQLAlchemy
- PostgreSQL 17
- Alembic
- PyTorch
- Scikit-learn

## 1. Market Data Collection

Used CCXT to retrieve real OHLCV market data from Binance without requiring API credentials.

Collected:
- BTC/USDT
- ETH/USDT
- SOL/USDT
- 1-hour candles
- BTC/USDT 5-minute historical candles

## 2. Data Validation

Implemented market data validation:

- Missing values
- Duplicate timestamps
- Chronological ordering
- Invalid OHLC prices
- Negative trading volume
- Missing 5-minute intervals

The one-year BTC dataset passed validation.

## 3. PostgreSQL Integration

Created an `ohlcv_candles` table with:

- Exchange
- Trading symbol
- Timeframe
- Timestamp
- Open
- High
- Low
- Close
- Volume

Added:
- Unique constraint to prevent duplicate candles
- Composite index on symbol and timestamp
- Alembic migration
- PostgreSQL UPSERT functionality

## 4. One-Year BTC Dataset

Collected and stored:

- **105,120 BTC/USDT candles**
- **5-minute timeframe**
- Approximately one year of historical data
- December 22, 2025 – December 22, 2026

Stored the historical dataset in PostgreSQL and CSV format.

## 5. Feature Engineering

Developed three feature-engineering experiments.

### V2 Features

- Volume ratio
- Price return
- 3-hour volatility
- SMA 12 distance
- SMA 36 distance

### V3 Features

Added:
- RSI 14
- EMA 12 and EMA 26 distances
- MACD normalized values
- ATR 14 normalized

V2 remained the stronger benchmark in validation.

## 6. Neural Network Experiments

Trained PyTorch binary classification models to predict the direction of the next five-minute candle.

Evaluated:
- Accuracy
- ROC AUC
- Brier Score
- Log Loss
- Early stopping
- Training batch sizes

The results showed weak predictive performance, demonstrating the importance of rigorous validation.

## 7. Walk-Forward Validation

Compared:
- Logistic Regression
- PyTorch neural network

The one-year walk-forward experiments showed only a small advantage for the neural network.

The results were not strong enough for real trading.

## 8. Engineering Lessons

- Collecting real market data with CCXT
- Historical OHLCV pagination
- Data validation and integrity
- PostgreSQL time-series storage
- SQLAlchemy models and Alembic migrations
- UPSERT and duplicate prevention
- Feature engineering for financial time series
- Chronological train/validation/test splits
- Walk-forward validation
- Avoiding data leakage

## Next Steps

Day 29 begins a new experiment:

**Bitcoin Pattern Recognition with KNN**

The objective is to find historical price patterns similar to the current BTC market and analyze their subsequent price movements over multiple forecast horizons.

Future work will explore Siamese Neural Networks and 1D CNN architectures for learning price-pattern similarity.

---

**Project:** AI Engineering Bootcamp  
**GitHub:** https://github.com/MineMe0812/ai-engineering-bootcamp