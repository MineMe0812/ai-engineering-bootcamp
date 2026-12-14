import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

df = pd.read_csv("crypto_market_data.csv")

df["price_volume_interaction"] = (
    df["price_change"] * df["volume_change"]
)

df["absolute_price_change"] = df["price_change"].abs()

X = df[
    [
        "price_change",
        "volume_change",
        "volatility",
        "price_volume_interaction",
        "absolute_price_change"
    ]
]

y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=1500,
    random_state=42
)

model.fit(X_train_scaled, y_train)

plt.plot(model.loss_curve_)
plt.xlabel("Iterations")
plt.ylabel("Training Loss")
plt.title("Neural Network Learning Curve")
plt.grid(True)

plt.savefig(
    "neural_network_loss.png",
    dpi=300,
    bbox_inches="tight"
)

predictions = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

print("Classification Report:")
print(classification_report(y_test, predictions))
