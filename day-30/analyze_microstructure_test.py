
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


INPUT_FILE = (
    "models/microstructure/test_predictions_10s.csv"
)


def main():

    print("=" * 65)
    print("BTC MICROSTRUCTURE — TEST STABILITY ANALYSIS")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    df["interval_end"] = pd.to_datetime(
        df["interval_end"],
        utc=True
    )

    df = df.sort_values(
        "interval_end"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # OVERALL PERFORMANCE
    # --------------------------------------------------------

    print("\nOVERALL TEST PERFORMANCE")
    print("-" * 50)

    actual = df["actual"].astype(int)
    predicted = df["predicted"].astype(int)
    probabilities = df["probability_up"]

    print(f"Observations: {len(df):,}")
    print(
        f"Accuracy: {accuracy_score(actual, predicted):.4f}"
    )
    print(
        f"ROC AUC: {roc_auc_score(actual, probabilities):.4f}"
    )
    print(
        f"Brier: {brier_score_loss(actual, probabilities):.4f}"
    )
    print(
        f"Log loss: {log_loss(actual, probabilities):.4f}"
    )

    # --------------------------------------------------------
    # TIME-BASED PERFORMANCE
    # --------------------------------------------------------

    print("\n30-MINUTE PERFORMANCE BLOCKS")
    print("-" * 65)

    df["time_block"] = (
        df["interval_end"].dt.floor("30min")
    )

    block_results = []

    for timestamp, group in df.groupby("time_block"):

        y = group["actual"].astype(int)
        p = group["predicted"].astype(int)
        prob = group["probability_up"]

        result = {
            "time_block": timestamp,
            "samples": len(group),
            "accuracy": accuracy_score(y, p),
            "actual_up_pct": y.mean(),
            "predicted_up_pct": p.mean(),
            "mean_probability_up": prob.mean(),
            "brier": brier_score_loss(y, prob),
        }

        if y.nunique() == 2:
            result["auc"] = roc_auc_score(y, prob)
        else:
            result["auc"] = np.nan

        block_results.append(result)

    blocks = pd.DataFrame(block_results)

    print(
        blocks.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nBLOCK SUMMARY")
    print("-" * 50)

    print(
        f"Blocks: {len(blocks)}"
    )

    print(
        f"Blocks above 50% accuracy: "
        f"{(blocks['accuracy'] > 0.50).sum()}"
    )

    print(
        f"Best block accuracy: "
        f"{blocks['accuracy'].max():.4f}"
    )

    print(
        f"Worst block accuracy: "
        f"{blocks['accuracy'].min():.4f}"
    )

    print(
        f"Mean block accuracy: "
        f"{blocks['accuracy'].mean():.4f}"
    )

    # --------------------------------------------------------
    # PROBABILITY CALIBRATION
    # --------------------------------------------------------

    print("\nPROBABILITY CALIBRATION")
    print("-" * 65)

    df["probability_bucket"] = pd.cut(
        df["probability_up"],
        bins=[
            0.0,
            0.45,
            0.475,
            0.50,
            0.525,
            0.55,
            1.0,
        ],
        include_lowest=True
    )

    calibration = (
        df.groupby(
            "probability_bucket",
            observed=False
        )
        .agg(
            samples=("actual", "size"),
            mean_probability=("probability_up", "mean"),
            actual_up_rate=("actual", "mean"),
        )
        .reset_index()
    )

    print(
        calibration.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------------------------
    # SAVE DIAGNOSTICS
    # --------------------------------------------------------

    blocks.to_csv(
        "models/microstructure/test_time_blocks_10s.csv",
        index=False
    )

    calibration.to_csv(
        "models/microstructure/test_calibration_10s.csv",
        index=False
    )

    print("\nDiagnostics saved.")
    print("Original model and test predictions unchanged.")


if __name__ == "__main__":
    main()
