import pandas as pd

df = pd.read_csv("data/btc_5m_features_v2.csv")

feature_columns = [
    "volume",
    "price_return",
    "volatility_3h",
    "sma_12_distance",
    "sma_36_distance",
    "volume_ratio",
]

correlation = df[feature_columns].corr()

print("Feature Correlation Matrix")
print(correlation.round(3))

print("\nHighly Correlated Feature Pairs")

for i in range(len(feature_columns)):
    for j in range(i + 1, len(feature_columns)):
        value = correlation.iloc[i, j]

        if abs(value) > 0.8:
            print(
                f"{feature_columns[i]} <-> "
                f"{feature_columns[j]}: {value:.3f}"
            )