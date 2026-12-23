
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/btc_knn_walk_forward_results.csv")

horizons = ["5m", "15m", "30m"]

print("KNN Walk-Forward Diagnostics")
print("=" * 60)
print("Prediction points:", len(df))

for h in horizons:
    actual = df[f"{h}_actual"]
    knn_prob = df[f"{h}_probability"]
    baseline_prob = df[f"{h}_baseline"]

    knn_pred = (knn_prob >= 0.5).astype(int)
    baseline_pred = (baseline_prob >= 0.5).astype(int)

    majority_pred = int(actual.mean() >= 0.5)

    print(f"\n{h} Horizon")
    print("-" * 45)

    print(f"Actual UP rate: {actual.mean():.2%}")
    print(f"KNN predicts UP: {knn_pred.mean():.2%}")
    print(f"Baseline predicts UP: {baseline_pred.mean():.2%}")

    print(f"Average KNN probability: {knn_prob.mean():.4f}")
    print(f"Average baseline probability: {baseline_prob.mean():.4f}")

    print(
        "Majority-class accuracy:",
        f"{accuracy_score(actual, np.full(len(actual), majority_pred)):.4f}"
    )

    print("KNN correct:", int((knn_pred == actual).sum()))
    print("Baseline correct:", int((baseline_pred == actual).sum()))
