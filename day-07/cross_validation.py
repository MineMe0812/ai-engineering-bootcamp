import pandas as pd

from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("crypto_market_data.csv")

df['price_volume_interaction'] = df["price_change"] * df["volume_change"]
df['absolute_price_change'] = df["price_change"].abs()
X = df[["price_change", "volume_change", "volatility", "price_volume_interaction", "absolute_price_change"]]
y = df["label"]

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("Fold scores:", scores)
print("Average accuracy:", scores.mean())