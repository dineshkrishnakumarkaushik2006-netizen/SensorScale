from collections import defaultdict

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "source_file",
    "sensor_name",
    "timestamp_s",
}


def validate_timestamps(
    df,
    expected_interval_s=0.01,
    tolerance_s=0.002,
):
    """
    Validate timestamp integrity independently for each recording and sensor.

    The input DataFrame is never modified.
    Row order is preserved for monotonicity and interval checks.
    """
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if expected_interval_s <= 0:
        raise ValueError("expected_interval_s must be greater than zero")

    if tolerance_s < 0:
        raise ValueError("tolerance_s cannot be negative")

    summaries = []
    events = []

    grouped = df.groupby(
        ["source_file", "sensor_name"],
        sort=True,
        dropna=False,
    )

    for (source_file, sensor_name), group in grouped:
        timestamps = pd.to_numeric(
            group["timestamp_s"],
            errors="coerce",
        ).to_numpy(dtype=float)

        finite = np.isfinite(timestamps)
        missing_count = int((~finite).sum())

        seen = set()
        duplicate_count = 0

        for row_index, timestamp in enumerate(timestamps):
            if not np.isfinite(timestamp):
                events.append({
                    "source_file": str(source_file),
                    "sensor_name": str(sensor_name),
                    "event_type": "missing_timestamp",
                    "row_index": row_index,
                    "previous_timestamp_s": None,
                    "timestamp_s": None,
                    "interval_s": None,
                })
                continue

            if timestamp in seen:
                duplicate_count += 1
                events.append({
                    "source_file": str(source_file),
                    "sensor_name": str(sensor_name),
                    "event_type": "duplicate_timestamp",
                    "row_index": row_index,
                    "previous_timestamp_s": None,
                    "timestamp_s": float(timestamp),
                    "interval_s": None,
                })
            else:
                seen.add(timestamp)

        intervals = []
        non_monotonic_count = 0
        gap_count = 0
        short_interval_count = 0
        irregular_count = 0

        for index in range(1, len(timestamps)):
            previous = timestamps[index - 1]
            current = timestamps[index]

            if not np.isfinite(previous) or not np.isfinite(current):
                continue

            interval = float(current - previous)
            intervals.append(interval)

            common_event = {
                "source_file": str(source_file),
                "sensor_name": str(sensor_name),
                "row_index": index,
                "previous_timestamp_s": float(previous),
                "timestamp_s": float(current),
                "interval_s": interval,
            }

            if interval < 0:
                non_monotonic_count += 1
                events.append({
                    **common_event,
                    "event_type": "non_monotonic_timestamp",
                })
                continue

            if interval == 0:
                continue

            if interval > expected_interval_s + tolerance_s:
                gap_count += 1
                events.append({
                    **common_event,
                    "event_type": "sampling_gap",
                })

            elif interval < expected_interval_s - tolerance_s:
                short_interval_count += 1
                events.append({
                    **common_event,
                    "event_type": "short_interval",
                })

            if abs(interval - expected_interval_s) > tolerance_s:
                irregular_count += 1

        positive_intervals = [
            interval for interval in intervals if interval > 0
        ]

        median_interval = (
            float(np.median(positive_intervals))
            if positive_intervals else None
        )

        frequency = (
            1.0 / median_interval
            if median_interval is not None else None
        )

        flagged = any([
            missing_count,
            duplicate_count,
            non_monotonic_count,
            gap_count,
            short_interval_count,
        ])

        summaries.append({
            "source_file": str(source_file),
            "sensor_name": str(sensor_name),
            "records": int(len(group)),
            "missing_timestamps": missing_count,
            "duplicate_timestamps": duplicate_count,
            "non_monotonic_intervals": non_monotonic_count,
            "sampling_gaps": gap_count,
            "short_intervals": short_interval_count,
            "irregular_intervals": irregular_count,
            "median_interval_s": median_interval,
            "estimated_frequency_hz": frequency,
            "timestamps_monotonic": non_monotonic_count == 0,
            "status": "FLAG" if flagged else "PASS",
        })

    totals = {
        "recording_sensor_groups": len(summaries),
        "total_records": int(len(df)),
        "missing_timestamps": sum(
            item["missing_timestamps"] for item in summaries
        ),
        "duplicate_timestamps": sum(
            item["duplicate_timestamps"] for item in summaries
        ),
        "non_monotonic_intervals": sum(
            item["non_monotonic_intervals"] for item in summaries
        ),
        "sampling_gaps": sum(
            item["sampling_gaps"] for item in summaries
        ),
        "short_intervals": sum(
            item["short_intervals"] for item in summaries
        ),
        "irregular_intervals": sum(
            item["irregular_intervals"] for item in summaries
        ),
        "flagged_groups": sum(
            item["status"] == "FLAG" for item in summaries
        ),
        "passed_groups": sum(
            item["status"] == "PASS" for item in summaries
        ),
    }

    return {
        "validation": "timestamp_integrity",
        "expected_interval_s": float(expected_interval_s),
        "tolerance_s": float(tolerance_s),
        "expected_frequency_hz": float(1.0 / expected_interval_s),
        "totals": totals,
        "per_sensor_recording": summaries,
        "events": events,
    }
