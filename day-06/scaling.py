
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

df = pd.read_csv("crypto_market_data.csv")

# Select features
X = df[["price_change", "volume_change", "volatility"]]

# StandardScaler
standard_scaler = StandardScaler()
X_standard = standard_scaler.fit_transform(X)

# MinMaxScaler
minmax_scaler = MinMaxScaler()
X_minmax = minmax_scaler.fit_transform(X)

# Convert results into DataFrames
standard_df = pd.DataFrame(X_standard, columns=X.columns)
minmax_df = pd.DataFrame(X_minmax, columns=X.columns)

print("Original data:")
print(X.head())

print("\nStandardScaler:")
print(standard_df.head())

print("\nMinMaxScaler:")
print(minmax_df.head())
