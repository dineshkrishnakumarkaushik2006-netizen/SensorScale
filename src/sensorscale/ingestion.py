from pathlib import Path

import pandas as pd


SENSOR_BLOCKS = {
    "left_thigh": 1,
    "pelvis": 15,
    "right_thigh": 29,
}

FIELDS = [
    "orientation_w", "orientation_x", "orientation_y", "orientation_z",
    "gyro_x", "gyro_y", "gyro_z",
    "accel_x", "accel_y", "accel_z",
    "mag_x", "mag_y", "mag_z",
]

NUMERIC_COLUMNS = ["timestamp_s"] + FIELDS


def load_recording(path):
    """Parse one Xsens CSV into a normalized, long-form IMU table."""
    path = Path(path)

    try:
        raw = pd.read_csv(
            path,
            header=None,
            skiprows=3,
            encoding="utf-8-sig",
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            f"{path.name}: file contains no sensor data after its 3 header rows"
        ) from exc

    if raw.shape[1] != 43:
        raise ValueError(
            f"{path.name}: expected 43 columns, found {raw.shape[1]}"
        )

    frames = []

    for sensor_name, start in SENSOR_BLOCKS.items():
        frame = pd.DataFrame({
            "timestamp_s": raw.iloc[:, 0],
            "sensor_label": raw.iloc[:, start],
        })

        for offset, field in enumerate(FIELDS, start=1):
            frame[field] = raw.iloc[:, start + offset]

        frame["sensor_name"] = sensor_name
        frame["activity"] = path.stem
        frame["source_file"] = path.name

        frames.append(frame)

    result = pd.concat(frames, ignore_index=True)

    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    result["sensor_label"] = result["sensor_label"].astype("string")

    return result


def load_dataset(directory):
    """Load all CSV recordings from a directory."""
    directory = Path(directory)
    files = sorted(directory.rglob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No CSV recordings found in {directory}")

    recordings = [load_recording(path) for path in files]
    return pd.concat(recordings, ignore_index=True)


def profile_dataset(df):
    """Generate dataset-level and per-recording sensor quality statistics."""
    measurements = [
        "gyro_x", "gyro_y", "gyro_z",
        "accel_x", "accel_y", "accel_z",
        "mag_x", "mag_y", "mag_z",
    ]

    per_recording = []

    for (source_file, sensor_name), group in df.groupby(
        ["source_file", "sensor_name"],
        sort=True,
    ):
        timestamps = group["timestamp_s"]
        intervals = timestamps.diff().dropna()
        positive_intervals = intervals[intervals > 0]

        median_interval = (
            float(positive_intervals.median())
            if not positive_intervals.empty else None
        )

        frequency = (
            1.0 / median_interval
            if median_interval and median_interval > 0 else None
        )

        per_recording.append({
            "source_file": source_file,
            "activity": group["activity"].iloc[0],
            "sensor_name": sensor_name,
            "sensor_label": str(group["sensor_label"].dropna().iloc[0])
                if group["sensor_label"].notna().any() else None,
            "records": int(len(group)),
            "missing_timestamps": int(timestamps.isna().sum()),
            "duplicate_timestamps": int(timestamps.duplicated().sum()),
            "timestamps_monotonic": bool(timestamps.is_monotonic_increasing),
            "median_interval_seconds": median_interval,
            "estimated_frequency_hz": frequency,
            "missing_measurements": int(
                group[measurements].isna().sum().sum()
            ),
        })

    valid_frequencies = [
        item["estimated_frequency_hz"]
        for item in per_recording
        if item["estimated_frequency_hz"] is not None
    ]

    return {
        "dataset": "Xsens multi-IMU human activity recordings",
        "recordings": int(df["source_file"].nunique()),
        "sensor_names": sorted(df["sensor_name"].unique().tolist()),
        "sensor_labels": sorted(df["sensor_label"].dropna().unique().tolist()),
        "activities": sorted(df["activity"].unique().tolist()),
        "total_sensor_records": int(len(df)),
        "average_rows_per_recording_sensor": int(
            len(df) / max(len(per_recording), 1)
        ),
        "missing_timestamps": int(df["timestamp_s"].isna().sum()),
        "duplicate_timestamps": int(
            df.duplicated(["source_file", "sensor_name", "timestamp_s"]).sum()
        ),
        "missing_measurements": int(
            df[measurements].isna().sum().sum()
        ),
        "estimated_frequency_hz_median": (
            float(pd.Series(valid_frequencies).median())
            if valid_frequencies else None
        ),
        "per_recording_sensor": per_recording,
    }
