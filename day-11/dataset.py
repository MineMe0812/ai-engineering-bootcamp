import pandas as pd
import numpy as np

from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=1200,
    n_features=5,
    n_informative=4,
    n_redundant=0,
    n_classes=3,
    n_clusters_per_class=1,
    random_state=42
)

# Create a DataFrame
df = pd.DataFrame(
    X,
    columns=["price_change", "volume_change", "volatility", "price_volume_interaction", "absolute_price_change"]
)

label_map = {
    0: "UP",
    1: "DOWN",
    2: "SIDEWAYS"
}

df["label"] = [label_map[value] for value in y]

df.to_csv("crypto_trend_data.csv", index=False)

# Inspect the dataset
print(df.head())
print("\nDataset shape:")
print(df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nDataset information:")
print(df.info())
