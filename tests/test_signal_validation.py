import numpy as np
import pandas as pd
import pytest

from src.sensorscale.signal_validation import validate_signal_quality


def make_clean_data(rows=200):
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "source_file": ["recording_01.csv"] * rows,
        "sensor_name": ["left_thigh"] * rows,
        "timestamp_s": np.arange(rows) * 0.01,
        "orientation_w": np.ones(rows),
        "orientation_x": np.zeros(rows),
        "orientation_y": np.zeros(rows),
        "orientation_z": np.zeros(rows),
        "angular_velocity_x": rng.normal(0, 0.1, rows),
        "angular_velocity_y": rng.normal(0, 0.1, rows),
        "angular_velocity_z": rng.normal(0, 0.1, rows),
        "linear_acceleration_x": rng.normal(0, 0.1, rows),
        "linear_acceleration_y": rng.normal(0, 0.1, rows),
        "linear_acceleration_z": rng.normal(9.8, 0.1, rows),
    })


def test_clean_data_passes():
    result = validate_signal_quality(make_clean_data())
    assert result["summary"]["status"] == "PASS"
    assert result["summary"]["flagged_groups"] == 0


def test_smooth_movement_does_not_create_spikes():
    df = make_clean_data(rows=500)
    time = np.arange(len(df)) * 0.01

    df["angular_velocity_x"] = np.sin(2 * np.pi * 0.5 * time)
    df["angular_velocity_y"] = np.sin(2 * np.pi * 0.25 * time)
    df["linear_acceleration_x"] = 0.5 * np.sin(
        2 * np.pi * 0.2 * time
    )

    result = validate_signal_quality(df)

    assert result["summary"]["spike_count"] == 0


def test_large_isolated_spike_is_detected():
    df = make_clean_data(rows=500)

    # A stable baseline with one deliberately injected impulse.
    df["angular_velocity_x"] = 0.0
    df.loc[250, "angular_velocity_x"] = 100.0

    result = validate_signal_quality(df)

    assert result["summary"]["spike_count"] > 0
    assert (
        "isolated_signal_spike"
        in result["events"]["event_type"].values
    )


def test_nonfinite_sensor_value_is_detected():
    df = make_clean_data()
    df.loc[20, "angular_velocity_x"] = np.nan

    result = validate_signal_quality(df)

    assert result["summary"]["nonfinite_values"] == 1
    assert result["summary"]["status"] == "FLAG"


def test_repeated_complete_sensor_readings_are_detected():
    df = make_clean_data(rows=200)

    measurement_columns = [
        column for column in df.columns
        if column not in {"source_file", "sensor_name", "timestamp_s"}
    ]

    frozen_values = df.loc[50, measurement_columns].to_numpy()

    for row in range(50, 160):
        df.loc[row, measurement_columns] = frozen_values

    result = validate_signal_quality(df, frozen_window=100)

    assert result["summary"]["frozen_groups"] == 1
    assert (
        "repeated_sensor_readings"
        in result["events"]["event_type"].values
    )


def test_invalid_quaternion_norm_is_detected():
    df = make_clean_data()
    df.loc[25, "orientation_w"] = 2.0

    result = validate_signal_quality(df)

    assert result["summary"]["invalid_quaternion_rows"] == 1
    assert (
        "invalid_quaternion_norm"
        in result["events"]["event_type"].values
    )


def test_input_dataframe_is_not_modified():
    df = make_clean_data()
    original = df.copy(deep=True)

    validate_signal_quality(df)

    pd.testing.assert_frame_equal(df, original)


def test_missing_required_column_is_rejected():
    df = make_clean_data().drop(columns=["sensor_name"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_signal_quality(df)


def test_invalid_configuration_is_rejected():
    df = make_clean_data()

    with pytest.raises(ValueError):
        validate_signal_quality(df, frozen_window=1)

    with pytest.raises(ValueError):
        validate_signal_quality(df, spike_z_threshold=0)

    with pytest.raises(ValueError):
        validate_signal_quality(df, quaternion_tolerance=0)
