import pandas as pd
from sklearn.model_selection import train_test_split

data = {
    "price": [90000, 92000, 91000, 95000, 94000],
    "volume": [1200, 1500, 1800, 2000, 1700],
    "change_24h": [2.0, -1.0, 3.0, -2.0, 1.5],
    "label": ["UP", "DOWN", "UP", "DOWN", "UP"]
}

df = pd.DataFrame(data)

X = df[["price", "volume", "change_24h"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training features:")
print(X_train)

print("Testing features:")
print(X_test)

print("Training labels:")
print(y_train)

print("Testing labels:")
print(y_test)