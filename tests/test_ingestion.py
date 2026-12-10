import csv

import pandas as pd
import pytest

from src.sensorscale.ingestion import (
    FIELDS,
    load_recording,
    profile_dataset,
)


def create_sample_csv(path):
    row1 = ["IMUDataArray"] + [
        f"imu_data[{i // 14}]" for i in range(42)
    ]

    row2 = ["timestamp"]
    row3 = ["nan"]

    for _ in range(3):
        row2 += [
            "id",
            "orientation", "orientation", "orientation", "orientation",
            "angular_velocity", "angular_velocity", "angular_velocity",
            "linear_acceleration", "linear_acceleration", "linear_acceleration",
            "magnetic_field", "magnetic_field", "magnetic_field",
        ]

        row3 += [
            "nan", "w", "x", "y", "z",
            "x", "y", "z",
            "x", "y", "z",
            "x", "y", "z",
        ]

    rows = [row1, row2, row3]

    for timestamp in [0.01, 0.02, 0.03]:
        row = [timestamp]

        for sensor in ["left thigh", "pelvis", "right thigh"]:
            row += [
                sensor,
                1, 0, 0, 0,
                0.1, 0.2, 0.3,
                1.0, 2.0, 9.8,
                0.01, 0.02, 0.03,
            ]

        rows.append(row)

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def test_load_recording_expands_three_sensors(tmp_path):
    path = tmp_path / "Walk_1.csv"
    create_sample_csv(path)

    df = load_recording(path)

    assert len(df) == 9
    assert df["sensor_name"].nunique() == 3
    assert set(df["sensor_name"]) == {
        "left_thigh", "pelvis", "right_thigh"
    }
    assert set(df["activity"]) == {"Walk_1"}


def test_sensor_measurements_are_numeric(tmp_path):
    path = tmp_path / "Walk_1.csv"
    create_sample_csv(path)

    df = load_recording(path)

    assert pd.api.types.is_numeric_dtype(df["timestamp_s"])
    assert pd.api.types.is_numeric_dtype(df["gyro_x"])
    assert pd.api.types.is_numeric_dtype(df["accel_z"])
    assert df["accel_z"].iloc[0] == pytest.approx(9.8)


def test_profile_detects_duplicate_timestamps(tmp_path):
    path = tmp_path / "Walk_1.csv"
    create_sample_csv(path)

    df = load_recording(path)
    duplicated = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    profile = profile_dataset(duplicated)

    assert profile["recordings"] == 1
    assert profile["duplicate_timestamps"] == 1


def test_profile_detects_missing_measurements(tmp_path):
    path = tmp_path / "Walk_1.csv"
    create_sample_csv(path)

    df = load_recording(path)
    df.loc[0, "gyro_x"] = float("nan")

    profile = profile_dataset(df)

    assert profile["missing_measurements"] == 1


def test_load_recording_rejects_wrong_column_count(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("header 1\nheader 2\nheader 3\na,b,c\n")

    with pytest.raises(ValueError, match="expected 43 columns"):
        load_recording(path)
