
import pandas as pd

FILE = "data/btc_synchronized_microstructure.csv"
TARGET = 10_000


def main():
    df = pd.read_csv(FILE)

    total = len(df)
    matched = int(df["order_book_matched"].sum())
    unmatched = total - matched

    remaining = max(TARGET - matched, 0)
    progress = matched / TARGET * 100
    match_rate = matched / total * 100 if total else 0

    print("=" * 55)
    print("MICROSTRUCTURE COLLECTION PROGRESS")
    print("=" * 55)

    print(f"Total intervals:       {total:,}")
    print(f"Matched observations:  {matched:,}")
    print(f"Unmatched observations:{unmatched:,}")
    print(f"Match rate:            {match_rate:.2f}%")

    print("-" * 55)

    print(f"Target:                {TARGET:,}")
    print(f"Remaining:             {remaining:,}")
    print(f"Progress:              {progress:.2f}%")

    print("=" * 55)

    if matched >= TARGET:
        print("TARGET REACHED!")
    else:
        print("Continue collecting market data.")


if __name__ == "__main__":
    main()
