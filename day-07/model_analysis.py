import pandas as pd

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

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

cm = confusion_matrix(y_test, predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
print("Confusion matrix saved successfully!")

importance = model.feature_importances_
for feature, score in zip(X.columns, importance):
    print(feature, score)