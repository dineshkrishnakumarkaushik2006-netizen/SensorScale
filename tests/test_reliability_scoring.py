import pandas as pd
import pytest

from src.sensorscale.reliability_scoring import score_sensor_reliability


def make_timestamp_group(**overrides):
    row = {
        "source_file": "recording_01.csv",
        "sensor_name": "pelvis",
        "records": 500,
        "missing_timestamps": 0,
        "duplicate_timestamps": 0,
        "non_monotonic_intervals": 0,
        "sampling_gaps": 0,
        "short_intervals": 0,
        "irregular_intervals": 0,
    }
    row.update(overrides)
    return row


def make_signal_group(**overrides):
    row = {
        "source_file": "recording_01.csv",
        "sensor_name": "pelvis",
        "nonfinite_values": 0,
        "spike_count": 0,
        "invalid_quaternion_rows": 0,
        "frozen_run_detected": False,
        "longest_identical_run": 0,
    }
    row.update(overrides)
    return row


def score(timestamp, signal):
    return score_sensor_reliability(
        [timestamp],
        pd.DataFrame([signal]),
    )


def test_clean_group_is_accepted():
    result = score(make_timestamp_group(), make_signal_group())
    row = result["groups"].iloc[0]

    assert row["reliability_score"] == 100
    assert row["decision"] == "ACCEPT"


def test_spike_group_is_flagged():
    result = score(
        make_timestamp_group(),
        make_signal_group(spike_count=1),
    )
    row = result["groups"].iloc[0]

    assert row["reliability_score"] == 98
    assert row["decision"] == "FLAG"


def test_nonfinite_group_is_quarantined():
    result = score(
        make_timestamp_group(),
        make_signal_group(nonfinite_values=1),
    )
    row = result["groups"].iloc[0]

    assert row["reliability_score"] == 75
    assert row["decision"] == "QUARANTINE"


def test_frozen_group_is_quarantined():
    result = score(
        make_timestamp_group(),
        make_signal_group(
            frozen_run_detected=True,
            longest_identical_run=120,
        ),
    )
    row = result["groups"].iloc[0]

    assert row["reliability_score"] == 70
    assert row["decision"] == "QUARANTINE"


def test_severe_combined_problems_are_rejected():
    result = score(
        make_timestamp_group(
            missing_timestamps=3,
            duplicate_timestamps=3,
            non_monotonic_intervals=3,
            sampling_gaps=4,
        ),
        make_signal_group(
            nonfinite_values=3,
            spike_count=15,
            invalid_quaternion_rows=3,
            frozen_run_detected=True,
            longest_identical_run=150,
        ),
    )
    row = result["groups"].iloc[0]

    assert row["reliability_score"] < 60
    assert row["decision"] == "REJECT"


def test_mismatched_groups_raise_error():
    timestamp = make_timestamp_group()
    signal = make_signal_group(sensor_name="left_thigh")

    with pytest.raises(ValueError):
        score([timestamp], pd.DataFrame([signal]))