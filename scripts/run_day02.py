import json
from pathlib import Path

import pandas as pd

from src.sensorscale.timestamp_validation import validate_timestamps


INPUT_PATH = Path("data/processed/xsens_imu.parquet")
REPORT_DIR = Path("reports")


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Day 1 Parquet dataset not found: {INPUT_PATH}. "
            "Run Day 1 first."
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SENSORSCALE — DAY 2 TIMESTAMP INTEGRITY VALIDATION")
    print("=" * 70)

    df = pd.read_parquet(INPUT_PATH)

    print(f"\nLoaded records: {len(df):,}")
    print(f"Recordings: {df['source_file'].nunique()}")
    print(f"Sensors: {df['sensor_name'].nunique()}")

    result = validate_timestamps(
        df,
        expected_interval_s=0.01,
        tolerance_s=0.002,
    )

    report_path = REPORT_DIR / "day02_timestamp_validation.json"
    events_path = REPORT_DIR / "day02_timestamp_events.csv"

    with report_path.open("w") as file:
        json.dump(result, file, indent=2, allow_nan=False)

    event_columns = [
        "source_file",
        "sensor_name",
        "event_type",
        "row_index",
        "previous_timestamp_s",
        "timestamp_s",
        "interval_s",
    ]

    events_df = pd.DataFrame(
        result["events"],
        columns=event_columns,
    )
    events_df.to_csv(events_path, index=False)

    print("\nVALIDATION CONFIGURATION")
    print("-" * 70)
    print(f"Expected interval: {result['expected_interval_s']} seconds")
    print(f"Expected frequency: {result['expected_frequency_hz']} Hz")
    print(f"Tolerance: +/- {result['tolerance_s']} seconds")

    print("\nDATASET VALIDATION RESULTS")
    print("-" * 70)

    for key, value in result["totals"].items():
        print(f"{key}: {value:,}")

    print("\nPER-SENSOR RECORDING STATUS")
    print("-" * 70)

    for item in result["per_sensor_recording"]:
        print(
            f"{item['source_file']:30} "
            f"{item['sensor_name']:12} "
            f"status={item['status']:5} "
            f"gaps={item['sampling_gaps']:4} "
            f"duplicates={item['duplicate_timestamps']:4} "
            f"missing={item['missing_timestamps']:4}"
        )

    print("\nOUTPUT FILES")
    print("-" * 70)
    print(report_path)
    print(events_path)
    print(f"\nDetected events: {len(events_df):,}")
    print("\nDay 2 timestamp validation completed.")


if __name__ == "__main__":
    main()
