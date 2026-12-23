
import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


# ============================================================
# 1. Configuration
# ============================================================

DATA_PATH = "data/btc_1m_pattern_dataset_v2.npz"

OUTPUT_PATH = "data/btc_knn_v3_walk_forward_results.csv"

K = 50
CANDIDATE_STEP = 5
MIN_SEPARATION = 90

QUERY_INTERVAL = 30
TEST_DAYS = 60

VOLATILITY_TOLERANCE = 0.25
MAX_NEIGHBOR_SEARCH = 2000

HORIZONS = ["5m", "15m", "30m"]


# ============================================================
# 2. Load dataset
# ============================================================

print("Loading V2 pattern dataset...")

data = np.load(DATA_PATH)

X = data["X"]
returns = data["y"]
timestamps = pd.to_datetime(data["timestamps"], utc=True)

volatility = data["volatility_60m"]

# Convert future returns into binary direction labels.
# 1 = UP, 0 = DOWN or unchanged.
direction = (returns > 0).astype(np.int8)

print("\nDataset")
print("=" * 50)
print("Patterns:", X.shape)
print("Returns:", returns.shape)
print("Direction labels:", direction.shape)
print("Volatility:", volatility.shape)
print("First timestamp:", timestamps[0])
print("Last timestamp:", timestamps[-1])

if not (
    len(X) == len(returns) == len(timestamps) == len(volatility)
):
    raise ValueError("Dataset arrays have inconsistent lengths.")

if not np.isfinite(X).all():
    raise ValueError("Pattern dataset contains NaN or infinity.")

if not np.isfinite(returns).all():
    raise ValueError("Future returns contain NaN or infinity.")

if not np.isfinite(volatility).all():
    raise ValueError("Volatility contains NaN or infinity.")


# ============================================================
# 3. Prepare walk-forward queries
# ============================================================

start_time = timestamps[-1] - pd.Timedelta(days=TEST_DAYS)

query_indices = np.where(timestamps >= start_time)[0]
query_indices = query_indices[::QUERY_INTERVAL]

candidate_pool = np.arange(
    0,
    len(X),
    CANDIDATE_STEP,
)

print("\nWalk-forward configuration")
print("=" * 50)
print("Test period:", TEST_DAYS, "days")
print("Queries:", len(query_indices))
print("Query interval:", QUERY_INTERVAL, "minutes")
print("Candidate step:", CANDIDATE_STEP, "minutes")
print("Minimum separation:", MIN_SEPARATION, "minutes")
print("K:", K)
print("Volatility tolerance:", VOLATILITY_TOLERANCE)


# ============================================================
# 4. Walk-forward evaluation
# ============================================================

results = []

for query_number, query_idx in enumerate(
    query_indices,
    start=1,
):

    query_time = timestamps[query_idx]

    query_pattern = X[query_idx].reshape(1, -1)

    current_volatility = volatility[query_idx]

    # Only use candidates whose future labels have matured.
    cutoff_time = query_time - pd.Timedelta(
        minutes=MIN_SEPARATION
    )

    eligible_mask = timestamps <= cutoff_time

    eligible_indices = np.flatnonzero(eligible_mask)

    if len(eligible_indices) == 0:
        continue

    # --------------------------------------------------------
    # Volatility regime filtering
    # --------------------------------------------------------

    historical_volatility = volatility[eligible_indices]

    denominator = max(abs(current_volatility), 1e-12)

    relative_difference = (
        np.abs(historical_volatility - current_volatility)
        / denominator
    )

    regime_mask = (
        relative_difference <= VOLATILITY_TOLERANCE
    )

    regime_indices = eligible_indices[regime_mask]

    sampled_candidates = np.intersect1d(
        candidate_pool,
        regime_indices,
        assume_unique=True,
    )

    if len(sampled_candidates) < K:
        continue

    # --------------------------------------------------------
    # Find nearest historical price shapes
    # --------------------------------------------------------

    search_size = min(
        MAX_NEIGHBOR_SEARCH,
        len(sampled_candidates),
    )

    knn = NearestNeighbors(
        n_neighbors=search_size,
        metric="euclidean",
        algorithm="brute",
    )

    knn.fit(X[sampled_candidates])

    distances, positions = knn.kneighbors(
        query_pattern
    )

    ordered_neighbors = sampled_candidates[positions[0]]

    # --------------------------------------------------------
    # Enforce temporal separation
    # --------------------------------------------------------

    selected_neighbors = []

    for candidate_idx in ordered_neighbors:

        candidate_time = timestamps[candidate_idx]

        separated = all(
            abs(
                (
                    candidate_time
                    - timestamps[previous_idx]
                ).total_seconds()
            ) >= MIN_SEPARATION * 60
            for previous_idx in selected_neighbors
        )

        if separated:
            selected_neighbors.append(candidate_idx)

        if len(selected_neighbors) == K:
            break

    if len(selected_neighbors) < K:
        continue

    # --------------------------------------------------------
    # Calculate UP probabilities
    # --------------------------------------------------------

    # KNN: probability of UP among selected neighbors.
    knn_probability = direction[
        selected_neighbors
    ].mean(axis=0)

    # Global historical UP probability.
    global_baseline = direction[
        eligible_indices
    ].mean(axis=0)

    # Historical UP probability within the same
    # volatility regime.
    regime_baseline = direction[
        regime_indices
    ].mean(axis=0)

    # Actual future direction.
    actual = direction[query_idx]

    # --------------------------------------------------------
    # Save one record per horizon
    # --------------------------------------------------------

    for horizon_idx, horizon in enumerate(HORIZONS):

        results.append({
            "timestamp": query_time,
            "horizon": horizon,
            "actual": int(actual[horizon_idx]),
            "knn_probability": float(
                knn_probability[horizon_idx]
            ),
            "global_baseline": float(
                global_baseline[horizon_idx]
            ),
            "regime_baseline": float(
                regime_baseline[horizon_idx]
            ),
            "current_volatility": float(
                current_volatility
            ),
            "candidate_count": len(sampled_candidates),
            "regime_count": len(regime_indices),
            "neighbor_count": len(selected_neighbors),
        })

    if query_number % 200 == 0:
        print(
            f"Processed {query_number}/"
            f"{len(query_indices)} queries"
        )


# ============================================================
# 5. Save results
# ============================================================

results_df = pd.DataFrame(results)

if results_df.empty:
    raise RuntimeError(
        "No predictions generated. "
        "Check volatility tolerance and candidate filtering."
    )

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\nResults saved:", OUTPUT_PATH)
print("Total prediction records:", len(results_df))

print(
    "Unique query timestamps:",
    results_df["timestamp"].nunique(),
)


# ============================================================
# 6. Evaluation
# ============================================================

def evaluate_predictions(actual, probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    actual = np.asarray(
        actual,
        dtype=int,
    )

    # Ensure valid probabilities.
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite predicted probabilities.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Predicted probabilities outside [0, 1].")

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        actual,
        predictions,
    )

    brier = brier_score_loss(
        actual,
        probabilities,
    )

    clipped = np.clip(
        probabilities,
        1e-7,
        1 - 1e-7,
    )

    loss = log_loss(
        actual,
        clipped,
        labels=[0, 1],
    )

    auc = (
        roc_auc_score(actual, probabilities)
        if len(np.unique(actual)) == 2
        else float("nan")
    )

    return accuracy, auc, brier, loss


print("\nV3 Walk-Forward Results")
print("=" * 65)

for horizon in HORIZONS:

    subset = results_df[
        results_df["horizon"] == horizon
    ]

    actual = subset["actual"].to_numpy()

    print(f"\n{horizon} Horizon")
    print("-" * 55)

    methods = [
        ("KNN", "knn_probability"),
        ("Global baseline", "global_baseline"),
        ("Regime baseline", "regime_baseline"),
    ]

    for name, column in methods:

        probabilities = subset[column].to_numpy()

        accuracy, auc, brier, loss = evaluate_predictions(
            actual,
            probabilities,
        )

        print(f"\n{name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC AUC:  {auc:.4f}")
        print(f"Brier:    {brier:.4f}")
        print(f"Log Loss: {loss:.4f}")

    print(
        "\nAverage regime candidates:",
        round(subset["regime_count"].mean()),
    )

    print(
        "Average sampled candidates:",
        round(subset["candidate_count"].mean()),
    )

print("\nV3 evaluation complete.")
