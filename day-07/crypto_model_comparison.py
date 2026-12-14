import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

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

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr_model = LogisticRegression()
lr_model.fit(X_train_scaled, y_train)
lr_predictions = lr_model.predict(X_test_scaled)

dt_model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)
dt_model.fit(X_train, y_train)
dt_predictions = dt_model.predict(X_test)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

def evaluate_model(y_true, predictions):
    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(y_true, predictions, average="weighted", zero_division=0)
    recall = recall_score(y_true, predictions, average="weighted", zero_division=0)
    f1 = f1_score(y_true, predictions, average="weighted", zero_division=0)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

lr_results = evaluate_model(y_test, lr_predictions)
dt_results = evaluate_model(y_test, dt_predictions)
rf_results = evaluate_model(y_test, rf_predictions)

comparison = pd.DataFrame([
    {
        "model": "Logistic Regression",
        "accuracy": lr_results["accuracy"],
        "precision": lr_results["precision"],
        "recall": lr_results["recall"],
        "f1_score": lr_results["f1_score"]
    },
    {
        "model": "Decision Tree",
        "accuracy": dt_results["accuracy"],
        "precision": dt_results["precision"],
        "recall": dt_results["recall"],
        "f1_score": dt_results["f1_score"]
    },
    {
        "model": "Random Forest",
        "accuracy": rf_results["accuracy"],
        "precision": rf_results["precision"],
        "recall": rf_results["recall"],
        "f1_score": rf_results["f1_score"]
    }
])

comparison = comparison.sort_values(
    by="accuracy",
    ascending=False
)

# print("\nMODEL COMPARISON")
# print(comparison)

lr_cv_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

lr_cv_scores = cross_val_score(
    lr_cv_model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

dt_cv_scores = cross_val_score(
    dt_model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

rf_cv_scores = cross_val_score(
    rf_model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

ml_comparison = pd.DataFrame([
    {
        "model": "Logistic Regression",
        "test_accuracy": lr_results["accuracy"],
        "cv_accuracy": lr_cv_scores.mean()
    },
    {
        "model": "Decision Tree",
        "test_accuracy": dt_results["accuracy"],
        "cv_accuracy": dt_cv_scores.mean()
    },
    {
        "model": "Random Forest",
        "test_accuracy": rf_results["accuracy"],
        "cv_accuracy": rf_cv_scores.mean()
    }
])

ml_comparison = ml_comparison.sort_values(
    by="cv_accuracy",
    ascending=False
)

print("\nMODEL COMPARISON")
print(ml_comparison)