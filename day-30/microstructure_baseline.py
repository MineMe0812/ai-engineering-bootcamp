
import pandas as pd

INPUT_FILE = "data/btc_microstructure_labeled.csv"

TARGETS = [
    "target_10s",
    "target_30s",
    "target_60s",
]


def evaluate_baseline():

    df = pd.read_csv(INPUT_FILE)

    print("=" * 55)
    print("MICROSTRUCTURE BASELINE")
    print("=" * 55)

    for target in TARGETS:

        dataset = df[[target]].dropna()

        y = dataset[target].astype(int)

        majority_class = y.value_counts().idxmax()

        baseline_accuracy = (y == majority_class).mean()

        print(f"\nHorizon: {target}")

        print("Samples:", len(y))
        print("Majority class:", majority_class)
        print(
            "Baseline accuracy:",
            round(baseline_accuracy, 4)
        )


if __name__ == "__main__":
    evaluate_baseline()
