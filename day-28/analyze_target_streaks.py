
import pandas as pd

# Load dataset
df = pd.read_csv("data/btc_5m_features_v2.csv")

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Find target column
target_col = "target"

if target_col not in df.columns:
    if "taget" in df.columns:
        target_col = "taget"
    else:
        raise ValueError("Target column not found. Check column names.")

# Keep target sequence in original chronological order
target = df[target_col].dropna()

# Identify consecutive runs
groups = target.ne(target.shift()).cumsum()

runs = (
    target.groupby(groups)
    .agg(["first", "size"])
    .reset_index(drop=True)
)

runs.columns = ["target", "run_length"]

# Group identical patterns
pattern_counts = (
    runs.assign(
        pattern=runs.apply(
            lambda row: str(int(row["target"])) * int(row["run_length"]),
            axis=1
        )
    )
    .groupby(["target", "run_length", "pattern"])
    .size()
    .reset_index(name="occurrences")
    .sort_values(
        ["target", "run_length"],
        ascending=[False, True]
    )
)

print("\nGROUPED TARGET PATTERNS")
print("=" * 50)

print(pattern_counts.to_string(index=False))

# Save results
pattern_counts.to_csv("data/target_pattern_counts.csv", index=False)
