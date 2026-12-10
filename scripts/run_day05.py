"""Day 5: combine timestamp and signal validation into reliability decisions."""

import json
from pathlib import Path

import pandas as pd

from src.sensorscale.timestamp_validation import validate_timestamps
from src.sensorscale.signal_validation import validate_signal_quality
from src.sensorscale.reliability_scoring import score_sensor_reliability


DATA_PATH = Path("data/processed/xsens_imu.parquet")
REPORT_DIR = Path("reports")

SUMMARY_PATH = REPORT_DIR / "day05_reliability_summary.json"
GROUPS_PATH = REPORT_DIR / "day05_reliability_decisions.csv"


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}"
        )

    print("=" * 62)
    print("SENSORSCALE — DAY 5 RELIABILITY SCORING")
    print("=" * 62)

    print("\nLoading processed sensor dataset...")
    dataframe = pd.read_parquet(DATA_PATH)

    print(f"Loaded records: {len(dataframe):,}")

    print("\nRunning timestamp validation...")
    timestamp_result = validate_timestamps(dataframe)

    print("Running signal-quality validation...")
    signal_result = validate_signal_quality(dataframe)

    print("Combining validation results...")
    result = score_sensor_reliability(
        timestamp_result["per_sensor_recording"],
        signal_result["groups"],
    )

    groups = result["groups"]
    summary = result["summary"]

    groups.to_csv(GROUPS_PATH, index=False)

    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)

    print("\nRELIABILITY RESULTS")
    print("=" * 62)
    print(f"Groups scored: {summary['groups_scored']}")
    print(
        "Average reliability score: "
        f"{summary['average_reliability_score']:.2f}/100"
    )

    for decision, count in summary["decision_counts"].items():
        print(f"{decision:12s}: {count}")

    print("\nLOWEST SCORING GROUPS")
    print("-" * 62)

    display_columns = [
        "source_file",
        "sensor_name",
        "reliability_score",
        "decision",
        "reasons",
    ]

    if len(groups):
        print(
            groups.sort_values("reliability_score")
            [display_columns]
            .head(10)
            .to_string(index=False)
        )

    print("\nREPORTS GENERATED")
    print(SUMMARY_PATH)
    print(GROUPS_PATH)
    print("\nDay 5 reliability scoring completed.")


if __name__ == "__main__":
    main()