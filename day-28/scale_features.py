
from sklearn.preprocessing import StandardScaler

from prepare_dataset import prepare_dataset

(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    feature_columns,
) = prepare_dataset()

# Fit only on training data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("Scaled dataset shapes:")
print("Training:", X_train_scaled.shape)
print("Validation:", X_val_scaled.shape)
print("Testing:", X_test_scaled.shape)

print("\nTraining feature means:")
print(X_train_scaled.mean(axis=0).round(4))

print("\nTraining feature standard deviations:")
print(X_train_scaled.std(axis=0).round(4))
