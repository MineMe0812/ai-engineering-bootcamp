
import pandas as pd
import torch
import joblib

from pathlib import Path
from sqlalchemy import select
from sklearn.preprocessing import StandardScaler

from database import SessionLocal
from market_models import OHLCVCandle


def prepare_dataset():

    # 1. Load market data
    with SessionLocal() as session:
        statement = (
            select(OHLCVCandle)
            .where(
                OHLCVCandle.symbol == "BTC/USDT"
            )
            .order_by(
                OHLCVCandle.symbol,
                OHLCVCandle.timestamp,
            )
        )

        candles = session.scalars(statement).all()

        data = [
            {
                "symbol": candle.symbol,
                "timestamp": candle.timestamp,
                "close": candle.close,
                "volume": candle.volume,
            }
            for candle in candles
        ]

    df = pd.DataFrame(data)

    # 2. Feature engineering
    df["price_return"] = (
        df.groupby("symbol")["close"].pct_change()
    )

    df["volatility_3h"] = (
        df.groupby("symbol")["price_return"]
        .transform(lambda s: s.rolling(window=3).std())
    )

    df["sma_3"] = (
        df.groupby("symbol")["close"]
        .transform(lambda s: s.rolling(window=3).mean())
    )

    df["sma_5"] = (
        df.groupby("symbol")["close"]
        .transform(lambda s: s.rolling(window=5).mean())
    )

    # 3. Create target
    df["next_close"] = (
        df.groupby("symbol")["close"].shift(-1)
    )

    df["target"] = (
        df["next_close"] > df["close"]
    ).astype(int)

    df = df.dropna().copy()

    # 4. Save features
    output_path = Path("data/market_features.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    # 5. Select model features
    feature_columns = [
        "volume",
        "price_return",
        "volatility_3h",
        "sma_3",
        "sma_5",
    ]

    # 6. Chronological split
    df = df.sort_values(
        ["timestamp", "symbol"]
    ).reset_index(drop=True)

    timestamps = sorted(df["timestamp"].unique())

    train_end = int(len(timestamps) * 0.70)
    val_end = int(len(timestamps) * 0.85)

    train_times = timestamps[:train_end]
    val_times = timestamps[train_end:val_end]
    test_times = timestamps[val_end:]

    train_df = df[df["timestamp"].isin(train_times)].copy()
    val_df = df[df["timestamp"].isin(val_times)].copy()
    test_df = df[df["timestamp"].isin(test_times)].copy()

    X_train = train_df[feature_columns]
    y_train = train_df["target"]

    X_val = val_df[feature_columns]
    y_val = val_df["target"]

    X_test = test_df[feature_columns]
    y_test = test_df["target"]

    # 7. Scale features (fit only on training data)
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, "scaler.pkl")

    # 8. Convert to PyTorch tensors
    X_train_tensor = torch.tensor(
        X_train_scaled, dtype=torch.float32
    )

    X_val_tensor = torch.tensor(
        X_val_scaled, dtype=torch.float32
    )

    X_test_tensor = torch.tensor(
        X_test_scaled, dtype=torch.float32
    )

    y_train_tensor = torch.tensor(
        y_train.to_numpy(), dtype=torch.long
    )

    y_val_tensor = torch.tensor(
        y_val.to_numpy(), dtype=torch.long
    )

    y_test_tensor = torch.tensor(
        y_test.to_numpy(), dtype=torch.long
    )

    print("Dataset split:")
    print("Training:", len(X_train_tensor))
    print("Validation:", len(X_val_tensor))
    print("Testing:", len(X_test_tensor))

    print("\nScaled feature means:")
    print(X_train_scaled.mean(axis=0).round(4))

    print("\nScaled feature standard deviations:")
    print(X_train_scaled.std(axis=0).round(4))

    return (
        X_train_tensor,
        X_val_tensor,
        X_test_tensor,
        y_train_tensor,
        y_val_tensor,
        y_test_tensor,
        feature_columns,
    )
