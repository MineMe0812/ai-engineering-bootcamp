
import torch

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)
from sklearn.ensemble import RandomForestClassifier


data = torch.load("btc_5m_tensors_v2.pt", weights_only=False)

X_train = data["X_train"].numpy()
y_train = data["y_train"].numpy()

X_val = data["X_val"].numpy()
y_val = data["y_val"].numpy()


models = {
    "Dummy Baseline": DummyClassifier(strategy="prior"),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=30,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    ),
}

for name, model in models.items():
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = model.predict(X_val)

    print(f"\n{name}")
    print("-" * 35)

    print("Accuracy:", round(accuracy_score(y_val, predictions), 4))
    print("ROC AUC:", round(roc_auc_score(y_val, probabilities), 4))
    print("Brier Score:", round(brier_score_loss(y_val, probabilities), 4))
    print("Log Loss:", round(log_loss(y_val, probabilities), 4))
    print("Average UP probability:", round(probabilities.mean(), 4))

rf_model = models["Random Forest"]

feature_names = [
    "volume",
    "price_return",
    "volatility_3h",
    "sma_12_distance",
    "sma_36_distance",
    "volume_ratio",
]

print("\nRandom Forest Feature Importance")
print("-" * 35)

for name, importance in sorted(
    zip(feature_names, rf_model.feature_importances_),
    key=lambda item: item[1],
    reverse=True,
):
    print(f"{name}: {importance:.4f}")


from sklearn.base import clone

feature_sets = {
    "All Features": list(range(5)),
    "Without SMA Features": [0, 1, 2],
}

print("\nFeature Ablation Experiment")
print("-" * 40)

for name, indices in feature_sets.items():
    model = LogisticRegression(max_iter=1000, random_state=42)

    model.fit(X_train[:, indices], y_train)

    probabilities = model.predict_proba(X_val[:, indices])[:, 1]
    predictions = model.predict(X_val[:, indices])

    print(f"\n{name}")
    print("Accuracy:", round(accuracy_score(y_val, predictions), 4))
    print("ROC AUC:", round(roc_auc_score(y_val, probabilities), 4))
    print("Brier Score:", round(brier_score_loss(y_val, probabilities), 4))
    print("Log Loss:", round(log_loss(y_val, probabilities), 4))