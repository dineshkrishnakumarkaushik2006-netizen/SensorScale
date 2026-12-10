"""Run Day 3 sensor signal-quality validation on the real dataset."""

import json
from pathlib import Path

import pandas as pd

from src.sensorscale.signal_validation import validate_signal_quality


DATASET_PATH = Path("data/processed/xsens_imu.parquet")
REPORT_DIR = Path("reports")


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}. Complete Day 1 first."
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("SENSORSCALE — DAY 3 SIGNAL QUALITY VALIDATION")
    print("=" * 65)

    df = pd.read_parquet(DATASET_PATH)
    print(f"Loaded records: {len(df):,}")

    result = validate_signal_quality(
        df,
        frozen_window=100,
        spike_z_threshold=10.0,
        quaternion_tolerance=0.05,
    )

    summary = result["summary"]
    groups = result["groups"]
    events = result["events"]

    summary_path = REPORT_DIR / "day03_signal_quality.json"
    groups_path = REPORT_DIR / "day03_signal_quality_groups.csv"
    events_path = REPORT_DIR / "day03_signal_quality_events.csv"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    groups.to_csv(groups_path, index=False)
    events.to_csv(events_path, index=False)

    print("\nVALIDATION SUMMARY")
    print("-" * 65)

    for key, value in summary.items():
        print(f"{key.replace('_', ' ').title():35} {value}")

    print("\nGROUP STATUS")
    print("-" * 65)
    print(groups["status"].value_counts().to_string())

    if not events.empty:
        print("\nFIRST 10 DETECTED EVENTS")
        print("-" * 65)
        print(events.head(10).to_string(index=False))
    else:
        print("\nNo signal-quality anomalies detected in the real dataset.")

    print("\nREPORTS CREATED")
    print("-" * 65)
    print(summary_path)
    print(groups_path)
    print(events_path)


if __name__ == "__main__":
    main()
