"""Signal-quality checks for multi-sensor time-series data."""

import re

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"source_file", "sensor_name", "timestamp_s"}


def _find_quaternion_columns(columns):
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
    """Longest run of exactly identical consecutive measurement rows."""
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


def _detect_isolated_spikes(signal, threshold):
    """Detect extreme single-sample impulses with a local return-to-baseline."""
    signal = np.asarray(signal, dtype=float)

    if len(signal) < 5:
        return []

    valid = (
        np.isfinite(signal[:-2])
        & np.isfinite(signal[1:-1])
        & np.isfinite(signal[2:])
    )
    centers = np.flatnonzero(valid) + 1

    if len(centers) < 10:
        return []

    left = signal[centers - 1]
    center = signal[centers]
    right = signal[centers + 1]

    finite_signal = signal[np.isfinite(signal)]
    if len(finite_signal) < 5:
        return []

    q25, q75 = np.percentile(finite_signal, [25, 75])
    channel_iqr = float(q75 - q25)

    numerical_floor = (
        np.finfo(float).eps
        * max(1.0, float(np.max(np.abs(finite_signal))))
        * 100.0
    )

    baseline_difference = np.abs(left - right)
    baseline_limit = max(0.10 * channel_iqr, numerical_floor)

    residuals = center - (left + right) / 2.0
    residual_median = float(np.median(residuals))
    residual_mad = float(np.median(np.abs(residuals - residual_median)))

    robust_noise_scale = 1.4826 * residual_mad
    scale = max(
        robust_noise_scale,
        0.10 * channel_iqr,
        numerical_floor,
    )

    scores = np.abs(residuals - residual_median) / scale

    candidates = np.flatnonzero(
        (scores > threshold)
        & (baseline_difference <= baseline_limit)
    )

    detections = []

    for index in candidates:
        is_local_maximum = (
            (index == 0 or scores[index] >= scores[index - 1])
            and (
                index == len(scores) - 1
                or scores[index] >= scores[index + 1]
            )
        )

        if is_local_maximum:
            detections.append({
                "position": int(centers[index]),
                "score": float(scores[index]),
            })

    return detections


def validate_signal_quality(
    df,
    frozen_window=100,
    spike_z_threshold=10.0,
    quaternion_tolerance=0.05,
):
    """
    Validate numerical sensor signals independently per recording and sensor.

    Checks:
    - Non-finite measurement values.
    - Isolated signal impulses using neighbour-based prediction.
    - Long runs of exactly repeated complete sensor readings.
    - Quaternion norms outside the configured tolerance.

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
        nonfinite_mask = ~np.isfinite(values)
        nonfinite_values = int(nonfinite_mask.sum())

        for row_position, column_index in np.argwhere(nonfinite_mask):
            events.append({
                "source_file": str(source_file),
                "sensor_name": str(sensor_name),
                "event_type": "nonfinite_measurement",
                "channel": str(measurement_columns[column_index]),
                "row_position": int(row_position),
                "measured_value": None,
                "score": None,
            })

        spike_count = 0

        for column_index, column_name in enumerate(measurement_columns):
            signal = values[:, column_index]
            detections = _detect_isolated_spikes(
                signal, spike_z_threshold
            )

            for detection in detections:
                spike_count += 1
                position = detection["position"]

                events.append({
                    "source_file": str(source_file),
                    "sensor_name": str(sensor_name),
                    "event_type": "isolated_signal_spike",
                    "channel": str(column_name),
                    "row_position": position,
                    "measured_value": (
                        float(signal[position])
                        if np.isfinite(signal[position])
                        else None
                    ),
                    "score": detection["score"],
                })

        longest_frozen_run = _longest_identical_run(values)
        frozen_detected = longest_frozen_run >= frozen_window

        if frozen_detected:
            events.append({
                "source_file": str(source_file),
                "sensor_name": str(sensor_name),
                "event_type": "repeated_sensor_readings",
                "channel": "all_measurement_channels",
                "row_position": None,
                "measured_value": None,
                "score": float(longest_frozen_run),
            })

        invalid_quaternion_rows = 0

        if quaternion_columns:
            quaternion_values = group[quaternion_columns].to_numpy(
                dtype=float
            )
            quaternion_finite = np.isfinite(
                quaternion_values
            ).all(axis=1)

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
                or frozen_detected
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
            "frozen_run_detected": bool(frozen_detected),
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
