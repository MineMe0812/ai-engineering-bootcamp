
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = {
    "price": [90000, 92000, 91000, 95000, 94000,
              88000, 97000, 93000, 96000, 89000],
    "volume": [1200, 1500, 1800, 2000, 1700,
               2200, 1900, 1600, 2100, 1400],
    "change_24h": [2.0, -1.0, 3.0, -2.0, 1.5,
                   -3.0, 2.5, 1.0, -1.5, -2.5],
    "label": ["UP", "DOWN", "UP", "DOWN", "UP",
              "DOWN", "UP", "UP", "DOWN", "DOWN"]
}

df = pd.DataFrame(data)

X = df[["price", "volume", "change_24h"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Actual labels:")
print(y_test.tolist())

print("Predictions:")
print(predictions)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("Classification Report:")
print(classification_report(y_test, predictions, zero_division=0))
