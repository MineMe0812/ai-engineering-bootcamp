
import torch

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

data = torch.load(
    "btc_5m_tensors_v2.pt",
    weights_only=False
)

X_train = data["X_train"].numpy()
y_train = data["y_train"].numpy()

X_val = data["X_val"].numpy()
y_val = data["y_val"].numpy()

models = {
    "Dummy": DummyClassifier(strategy="prior"),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
}

for name, model in models.items():

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = model.predict(X_val)

    print(f"\n{name}")
    print("-" * 40)

    print("Accuracy:", round(
        accuracy_score(y_val, predictions), 4
    ))

    print("ROC AUC:", round(
        roc_auc_score(y_val, probabilities), 4
    ))

    print("Brier:", round(
        brier_score_loss(y_val, probabilities), 4
    ))

    print("Log Loss:", round(
        log_loss(y_val, probabilities), 4
    ))
