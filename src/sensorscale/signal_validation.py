"""Signal-quality checks for multi-sensor time-series data."""

import re

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"source_file", "sensor_name", "timestamp_s"}


def _find_quaternion_columns(columns):
    """Find quaternion/orientation components named with w, x, y and z."""
    found = {}

    for column in columns:
        name = str(column).lower()
        if "quaternion" not in name and "orientation" not in name:
            continue

        match = re.search(r"(?:^|[_\s])(w|x|y|z)$", name)
        if match:
            found[match.group(1)] = column

    if set(found) == {"w", "x", "y", "z"}:
        return [found[axis] for axis in ("w", "x", "y", "z")]

    return []


def _longest_identical_run(values):
    """Return the longest run of exactly identical consecutive sensor rows."""
    if len(values) == 0:
        return 0

    same_as_previous = np.all(values[1:] == values[:-1], axis=1)

    longest = 1
    current = 1

    for same in same_as_previous:
        if same:
            current += 1
            longest = max(longest, current)
        else:
            current = 1

    return longest


def validate_signal_quality(
    df,
    frozen_window=100,
    spike_z_threshold=10.0,
    quaternion_tolerance=0.05,
):
    """
    Validate numerical sensor signals independently per recording and sensor.

    Spike detection uses robust statistics on consecutive differences.
    Frozen detection requires the entire sensor measurement row to repeat
    exactly for at least frozen_window consecutive samples.
    Quaternion validation checks whether the quaternion norm is near 1.

    The input DataFrame is never modified.
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if frozen_window < 2:
        raise ValueError("frozen_window must be at least 2")

    if spike_z_threshold <= 0:
        raise ValueError("spike_z_threshold must be positive")

    if quaternion_tolerance <= 0:
        raise ValueError("quaternion_tolerance must be positive")

    measurement_columns = [
        column
        for column in df.select_dtypes(include=[np.number]).columns
        if column != "timestamp_s"
    ]

    if not measurement_columns:
        raise ValueError("No numeric sensor measurement columns found")

    quaternion_columns = _find_quaternion_columns(measurement_columns)

    groups = []
    events = []

    for (source_file, sensor_name), group in df.groupby(
        ["source_file", "sensor_name"], dropna=False
    ):
        group = group.sort_values("timestamp_s", kind="stable")

        values = group[measurement_columns].to_numpy(dtype=float)
        finite_mask = np.isfinite(values)

        nonfinite_values = int((~finite_mask).sum())

        # Replace non-finite values only in this temporary analysis array.
        # The source DataFrame and stored dataset remain unchanged.
        analysis_values = values.copy()
        analysis_values[~finite_mask] = np.nan

        spike_count = 0

        # Detect unusually large changes between consecutive samples.
        for column_index, column_name in enumerate(measurement_columns):
            signal = analysis_values[:, column_index]
            differences = np.diff(signal)
            differences = differences[np.isfinite(differences)]

            if len(differences) < 10:
                continue

            median_difference = float(np.median(differences))
            mad = float(np.median(np.abs(differences - median_difference)))
            robust_scale = 1.4826 * mad

            # If the signal has effectively no variation, do not invent
            # a scale or produce unreliable spike detections.
            if not np.isfinite(robust_scale) or robust_scale <= 1e-12:
                continue

            robust_z = np.abs(differences - median_difference) / robust_scale
            spike_positions = np.flatnonzero(
                robust_z > spike_z_threshold
            )

            for position in spike_positions:
                spike_count += 1
                events.append({
                    "source_file": str(source_file),
                    "sensor_name": str(sensor_name),
                    "event_type": "signal_spike",
                    "channel": str(column_name),
                    "row_position": int(position + 1),
                    "measured_value": float(signal[position + 1])
                    if np.isfinite(signal[position + 1]) else None,
                    "score": float(robust_z[position]),
                })

        # A frozen sensor is flagged only when its complete measurement
        # vector repeats exactly for a long consecutive run.
        longest_frozen_run = _longest_identical_run(values)

        if longest_frozen_run >= frozen_window:
            events.append({
                "source_file": str(source_file),
                "sensor_name": str(sensor_name),
                "event_type": "repeated_sensor_readings",
                "channel": "all_measurement_channels",
                "row_position": None,
                "measured_value": None,
                "score": float(longest_frozen_run),
            })

        # Quaternions should have a norm close to 1.
        invalid_quaternion_rows = 0

        if quaternion_columns:
            quaternion_values = group[quaternion_columns].to_numpy(dtype=float)
            quaternion_finite = np.isfinite(quaternion_values).all(axis=1)

            norms = np.full(len(group), np.nan)
            norms[quaternion_finite] = np.linalg.norm(
                quaternion_values[quaternion_finite], axis=1
            )

            invalid_positions = np.flatnonzero(
                quaternion_finite
                & (np.abs(norms - 1.0) > quaternion_tolerance)
            )

            invalid_quaternion_rows = int(len(invalid_positions))

            for position in invalid_positions:
                events.append({
                    "source_file": str(source_file),
                    "sensor_name": str(sensor_name),
                    "event_type": "invalid_quaternion_norm",
                    "channel": "quaternion",
                    "row_position": int(position),
                    "measured_value": float(norms[position]),
                    "score": float(abs(norms[position] - 1.0)),
                })

        status = (
            "FLAG"
            if (
                nonfinite_values > 0
                or spike_count > 0
                or longest_frozen_run >= frozen_window
                or invalid_quaternion_rows > 0
            )
            else "PASS"
        )

        groups.append({
            "source_file": str(source_file),
            "sensor_name": str(sensor_name),
            "rows_checked": int(len(group)),
            "measurement_channels": int(len(measurement_columns)),
            "nonfinite_values": nonfinite_values,
            "spike_count": spike_count,
            "longest_identical_run": int(longest_frozen_run),
            "frozen_run_detected": bool(
                longest_frozen_run >= frozen_window
            ),
            "invalid_quaternion_rows": invalid_quaternion_rows,
            "status": status,
        })

    group_report = pd.DataFrame(groups)
    event_columns = [
        "source_file",
        "sensor_name",
        "event_type",
        "channel",
        "row_position",
        "measured_value",
        "score",
    ]
    event_report = pd.DataFrame(events, columns=event_columns)

    summary = {
        "recordings_checked": int(group_report["source_file"].nunique()),
        "sensors_checked": int(group_report["sensor_name"].nunique()),
        "recording_sensor_groups_checked": int(len(group_report)),
        "rows_checked": int(group_report["rows_checked"].sum()),
        "measurement_channels": int(len(measurement_columns)),
        "quaternion_validation_available": bool(quaternion_columns),
        "nonfinite_values": int(group_report["nonfinite_values"].sum()),
        "spike_count": int(group_report["spike_count"].sum()),
        "frozen_groups": int(group_report["frozen_run_detected"].sum()),
        "invalid_quaternion_rows": int(
            group_report["invalid_quaternion_rows"].sum()
        ),
        "flagged_groups": int((group_report["status"] == "FLAG").sum()),
        "passed_groups": int((group_report["status"] == "PASS").sum()),
        "detected_events": int(len(event_report)),
        "status": (
            "FLAG"
            if (group_report["status"] == "FLAG").any()
            else "PASS"
        ),
    }

    return {
        "summary": summary,
        "groups": group_report,
        "events": event_report,
    }
