"""Explainable sensor reliability scoring."""

import pandas as pd


TIMESTAMP_WEIGHTS = {
    "missing_timestamps": (25, 50),
    "duplicate_timestamps": (20, 40),
    "non_monotonic_intervals": (20, 40),
    "sampling_gaps": (10, 30),
    "short_intervals": (5, 20),
    "irregular_intervals": (5, 20),
}

SIGNAL_WEIGHTS = {
    "nonfinite_values": (25, 50),
    "spike_count": (2, 20),
    "invalid_quaternion_rows": (15, 30),
}


def _records(value):
    """Convert supported validation output into a list of dictionaries."""
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, list):
        return value
    raise TypeError("Validation groups must be a DataFrame or list of dictionaries.")


def _count(row, field):
    """Read a non-negative integer count from a validation row."""
    value = row.get(field, 0)
    if pd.isna(value):
        return 0
    return max(0, int(value))


def score_sensor_reliability(timestamp_groups, signal_groups):
    """Combine timestamp and signal checks into per-group reliability decisions."""

    timestamp_rows = _records(timestamp_groups)
    signal_rows = _records(signal_groups)

    timestamp_map = {
        (str(row["source_file"]), str(row["sensor_name"])): row
        for row in timestamp_rows
    }
    signal_map = {
        (str(row["source_file"]), str(row["sensor_name"])): row
        for row in signal_rows
    }

    if set(timestamp_map) != set(signal_map):
        raise ValueError(
            "Timestamp and signal validation must contain identical "
            "source_file/sensor_name groups."
        )

    results = []

    for key in sorted(timestamp_map):
        timestamp = timestamp_map[key]
        signal = signal_map[key]

        timestamp_penalty = 0
        signal_penalty = 0
        reasons = []

        timestamp_metrics = {}
        signal_metrics = {}

        for field, (weight, cap) in TIMESTAMP_WEIGHTS.items():
            count = _count(timestamp, field)
            timestamp_metrics[field] = count
            penalty = min(count * weight, cap)
            timestamp_penalty += penalty

            if count:
                reasons.append(f"{field}={count}")

        for field, (weight, cap) in SIGNAL_WEIGHTS.items():
            count = _count(signal, field)
            signal_metrics[field] = count
            penalty = min(count * weight, cap)
            signal_penalty += penalty

            if count:
                reasons.append(f"{field}={count}")

        frozen = bool(signal.get("frozen_run_detected", False))
        longest_frozen_run = _count(signal, "longest_identical_run")

        if frozen:
            signal_penalty += 30
            reasons.append(
                f"frozen_sensor_run={longest_frozen_run}_samples"
            )

        total_penalty = timestamp_penalty + signal_penalty
        reliability_score = max(0, 100 - total_penalty)

        if reliability_score < 60:
            decision = "REJECT"
        elif reliability_score < 80:
            decision = "QUARANTINE"
        elif reliability_score < 95 or reasons:
            decision = "FLAG"
        else:
            decision = "ACCEPT"

        results.append({
            "source_file": key[0],
            "sensor_name": key[1],
            "records": _count(timestamp, "records"),
            **timestamp_metrics,
            **signal_metrics,
            "frozen_run_detected": frozen,
            "longest_identical_run": longest_frozen_run,
            "timestamp_penalty": timestamp_penalty,
            "signal_penalty": signal_penalty,
            "reliability_score": reliability_score,
            "decision": decision,
            "reasons": "; ".join(reasons) if reasons else "No detected issues",
        })

    groups = pd.DataFrame(results)

    decision_counts = {
        decision: int((groups["decision"] == decision).sum())
        for decision in ("ACCEPT", "FLAG", "QUARANTINE", "REJECT")
    }

    summary = {
        "groups_scored": int(len(groups)),
        "average_reliability_score": (
            round(float(groups["reliability_score"].mean()), 2)
            if len(groups) else 0.0
        ),
        "minimum_reliability_score": (
            int(groups["reliability_score"].min()) if len(groups) else 0
        ),
        "maximum_reliability_score": (
            int(groups["reliability_score"].max()) if len(groups) else 0
        ),
        "decision_counts": decision_counts,
        "scoring_policy": {
            "score_range": "0-100",
            "accept": "95-100 with no detected issues",
            "flag": "80-94, or 95-100 with detected issues",
            "quarantine": "60-79",
            "reject": "0-59",
            "note": (
                "Heuristic engineering score, not a calibrated probability "
                "of sensor correctness."
            ),
        },
    }

    return {"summary": summary, "groups": groups}