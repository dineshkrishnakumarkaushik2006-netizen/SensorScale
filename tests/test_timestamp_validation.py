import pandas as pd
import pytest

from src.sensorscale.timestamp_validation import validate_timestamps


def make_data(timestamps):
    return pd.DataFrame({
        "source_file": ["test.csv"] * len(timestamps),
        "sensor_name": ["left_thigh"] * len(timestamps),
        "timestamp_s": timestamps,
    })


def test_clean_timestamps_pass():
    df = make_data([0.00, 0.01, 0.02, 0.03])

    result = validate_timestamps(df)

    assert result["totals"]["passed_groups"] == 1
    assert result["totals"]["flagged_groups"] == 0
    assert result["totals"]["sampling_gaps"] == 0
    assert result["totals"]["duplicate_timestamps"] == 0


def test_missing_timestamp_detected():
    df = make_data([0.00, None, 0.02])

    result = validate_timestamps(df)

    assert result["totals"]["missing_timestamps"] == 1
    assert any(
        event["event_type"] == "missing_timestamp"
        for event in result["events"]
    )


def test_duplicate_timestamp_detected():
    df = make_data([0.00, 0.01, 0.01, 0.02])

    result = validate_timestamps(df)

    assert result["totals"]["duplicate_timestamps"] == 1


def test_non_monotonic_timestamp_detected():
    df = make_data([0.00, 0.01, 0.005, 0.02])

    result = validate_timestamps(df)

    assert result["totals"]["non_monotonic_intervals"] == 1
    assert any(
        event["event_type"] == "non_monotonic_timestamp"
        for event in result["events"]
    )


def test_sampling_gap_detected():
    df = make_data([0.00, 0.01, 0.05, 0.06])

    result = validate_timestamps(df)

    assert result["totals"]["sampling_gaps"] == 1


def test_short_interval_detected():
    df = make_data([0.00, 0.01, 0.015, 0.025])

    result = validate_timestamps(df)

    assert result["totals"]["short_intervals"] == 1


def test_non_numeric_timestamp_detected_as_missing():
    df = make_data([0.00, "invalid", 0.02])

    result = validate_timestamps(df)

    assert result["totals"]["missing_timestamps"] == 1


def test_sensors_are_validated_independently():
    df = pd.DataFrame({
        "source_file": ["test.csv"] * 6,
        "sensor_name": [
            "left_thigh", "left_thigh", "left_thigh",
            "pelvis", "pelvis", "pelvis",
        ],
        "timestamp_s": [
            0.00, 0.01, 0.02,
            0.00, 0.02, 0.04,
        ],
    })

    result = validate_timestamps(df)

    assert result["totals"]["recording_sensor_groups"] == 2
    assert result["totals"]["flagged_groups"] == 1
    assert result["totals"]["sampling_gaps"] == 2


def test_input_dataframe_is_not_modified():
    df = make_data([0.00, 0.01, 0.05])
    original = df.copy(deep=True)

    validate_timestamps(df)

    pd.testing.assert_frame_equal(df, original)


def test_invalid_configuration_rejected():
    df = make_data([0.00, 0.01])

    with pytest.raises(ValueError):
        validate_timestamps(df, expected_interval_s=0)

    with pytest.raises(ValueError):
        validate_timestamps(df, tolerance_s=-0.1)
