
import pandas as pd
from sklearn.datasets import make_classification

# Generate 1,000 synthetic records
X, y = make_classification(
    n_samples=1000,
    n_features=3,
    n_informative=3,
    n_redundant=0,
    n_classes=2,
    random_state=42
)

# Create a DataFrame
df = pd.DataFrame(
    X,
    columns=["price_change", "volume_change", "volatility"]
)

# Convert numeric labels into UP and DOWN
df["label"] = ["UP" if value == 1 else "DOWN" for value in y]

df.to_csv("crypto_market_data.csv", index=False)

# Inspect the dataset
print(df.head())
print("\nDataset shape:")
print(df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nDataset information:")
print(df.info())
