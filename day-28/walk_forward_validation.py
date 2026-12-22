
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


FEATURES = [
    "volume",
    "price_return",
    "volatility_3h",
    "sma_12_distance",
    "sma_36_distance",
    "volume_ratio",
]

N_SPLITS = 4
TEST_SIZE = 1500
GAP = 1

# Load raw features, not previously scaled tensors.
df = pd.read_csv("data/btc_5m_features_v2.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

df = df.sort_values("timestamp").reset_index(drop=True)

# Keep the original first 70% training period.
train_end = int(len(df) * 0.70)

development_df = df.iloc[:train_end].copy()

X = development_df[FEATURES]
y = development_df["target"]

splitter = TimeSeriesSplit(
    n_splits=N_SPLITS,
    test_size=TEST_SIZE,
    gap=GAP
)

results = []

print("BTC 5-minute Walk-Forward Validation")
print("=" * 50)

for fold, (train_idx, val_idx) in enumerate(
    splitter.split(X), start=1
):

    # Purge one sample at each boundary.

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_val = X.iloc[val_idx]
    y_val = y.iloc[val_idx]

    # Dummy baseline.
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)

    dummy_prob = dummy.predict_proba(X_val)[:, 1]
    dummy_pred = dummy.predict(X_val)

    # Scale inside each fold to avoid leakage.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = model.predict(X_val)

    result = {
        "fold": fold,
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "train_start": development_df.iloc[train_idx[0]]["timestamp"],
        "train_end": development_df.iloc[train_idx[-1]]["timestamp"],
        "val_start": development_df.iloc[val_idx[0]]["timestamp"],
        "val_end": development_df.iloc[val_idx[-1]]["timestamp"],
        "dummy_auc": roc_auc_score(y_val, dummy_prob),
        "model_auc": roc_auc_score(y_val, probabilities),
        "dummy_brier": brier_score_loss(y_val, dummy_prob),
        "model_brier": brier_score_loss(y_val, probabilities),
        "dummy_log_loss": log_loss(y_val, dummy_prob, labels=[0, 1]),
        "model_log_loss": log_loss(y_val, probabilities, labels=[0, 1]),
        "model_accuracy": accuracy_score(y_val, predictions),
        "dummy_accuracy": accuracy_score(y_val, dummy_pred),
    }

    results.append(result)

    print(f"\nFold {fold}")
    print("-" * 40)
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Validation period:", result["val_start"], "->", result["val_end"])
    print("Dummy ROC AUC:", round(result["dummy_auc"], 4))
    print("Model ROC AUC:", round(result["model_auc"], 4))
    print("Model Brier:", round(result["model_brier"], 4))
    print("Model Log Loss:", round(result["model_log_loss"], 4))
    print("Model Accuracy:", round(result["model_accuracy"], 4))


results_df = pd.DataFrame(results)

print("\nAverage Results Across Five Folds")
print("=" * 50)

for metric in [
    "dummy_auc",
    "model_auc",
    "dummy_brier",
    "model_brier",
    "dummy_log_loss",
    "model_log_loss",
    "model_accuracy",
]:
    print(
        f"{metric}: "
        f"{results_df[metric].mean():.4f}"
    )
