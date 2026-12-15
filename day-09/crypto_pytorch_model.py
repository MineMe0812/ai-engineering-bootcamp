import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix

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

y = df["label"].map({
    "DOWN": 0,
    "UP": 1
})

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

X_train_tensor = torch.tensor(
    X_train_scaled,
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test_scaled,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train.values,
    dtype=torch.float32
).view(-1, 1)

y_test_tensor = torch.tensor(
    y_test.values,
    dtype=torch.float32
).view(-1, 1)

model = nn.Sequential(
    nn.Linear(5, 16),
    nn.ReLU(),
    nn.Linear(16, 1),
    nn.Sigmoid()
)

predictions = model(X_train_tensor)

loss_function = nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 100

for epoch in range(epochs):

    # 1. Forward propagation
    predictions = model(X_train_tensor)

    # 2. Calculate loss
    loss = loss_function(predictions, y_train_tensor)

    # 3. Clear previous gradients
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Update model parameters
    optimizer.step()

    # if (epoch + 1) % 10 == 0:
    #     print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

model.eval()

with torch.no_grad():
    test_predictions = model(X_test_tensor)
    predicted_labels = (test_predictions >= 0.5).float()

y_true = y_test_tensor.numpy()
y_pred = predicted_labels.numpy()

cm = confusion_matrix(y_true, y_pred)

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Confusion Matrix:")
print(cm)

print("Classification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["DOWN", "UP"],
    zero_division=0
))