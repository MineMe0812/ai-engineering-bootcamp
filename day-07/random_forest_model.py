import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("crypto_market_data.csv")
df['price_volume_interaction'] = df["price_change"] * df["volume_change"]
df['absolute_price_change'] = df["price_change"].abs()
X = df[["price_change", "volume_change", "volatility", "price_volume_interaction", "absolute_price_change"]]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

print("Classification Report:")
print(classification_report(y_test, predictions, zero_division=0))