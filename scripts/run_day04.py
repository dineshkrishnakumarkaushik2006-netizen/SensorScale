"""Day 4: controlled synthetic sensor fault injection benchmark."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.sensorscale.signal_validation import validate_signal_quality

ROWS = 500
TARGET = 250
START = 100
END = 220

JSON_OUT = Path("reports/day04_fault_injection.json")
CSV_OUT = Path("reports/day04_fault_injection_events.csv")


def make_clean():
    t = np.arange(ROWS) * 0.01
    return pd.DataFrame({
        "source_file": ["synthetic_day04.csv"] * ROWS,
        "sensor_name": ["test_imu"] * ROWS,
        "timestamp_s": t,
        "orientation_w": np.ones(ROWS),
        "orientation_x": np.zeros(ROWS),
        "orientation_y": np.zeros(ROWS),
        "orientation_z": np.zeros(ROWS),
        "angular_velocity_x": 0.5 * np.sin(2 * np.pi * 0.5 * t),
        "angular_velocity_y": 0.3 * np.sin(2 * np.pi * 0.3 * t),
        "angular_velocity_z": 0.2 * np.cos(2 * np.pi * 0.4 * t),
        "linear_acceleration_x": 0.4 * np.sin(2 * np.pi * 0.4 * t),
        "linear_acceleration_y": 0.3 * np.cos(2 * np.pi * 0.3 * t),
        "linear_acceleration_z": 9.81 + 0.2 * np.sin(2 * np.pi * 0.2 * t),
        "magnetic_field_x": 30 + 0.5 * np.sin(2 * np.pi * 0.1 * t),
        "magnetic_field_y": 10 + 0.4 * np.cos(2 * np.pi * 0.1 * t),
        "magnetic_field_z": 40 + 0.3 * np.sin(2 * np.pi * 0.15 * t),
    })


def inject(clean, fault):
    frame = clean.copy(deep=True)

    if fault == "spike":
        frame.loc[TARGET, "angular_velocity_x"] = 100.0
    elif fault == "frozen":
        columns = [
            c for c in frame.select_dtypes(include=[np.number]).columns
            if c != "timestamp_s"
        ]
        frame.loc[START:END - 1, columns] = (
            frame.loc[START - 1, columns].to_numpy()
        )
    elif fault == "nonfinite":
        frame.loc[TARGET, "linear_acceleration_x"] = np.nan
    elif fault == "quaternion":
        frame.loc[TARGET, "orientation_w"] = 2.0
    else:
        raise ValueError(f"Unknown fault: {fault}")

    return frame


def fault_class(event_type):
    name = "".join(c for c in str(event_type).lower() if c.isalpha())
    if "nonfinite" in name or "nonfinitevalue" in name:
        return "nonfinite"
    if "spike" in name:
        return "spike"
    if "frozen" in name or "repeatedsensorreadings" in name:
        return "frozen"
    if "quaternion" in name:
        return "quaternion"
    return "other"


def matching_event(row, fault):
    position = row.get("row_position")
    channel = str(row.get("channel", ""))

    if fault == "frozen":
        return (
            pd.isna(position)
            or START <= int(position) < END
        )
    if pd.isna(position) or int(position) != TARGET:
        return False
    if fault == "spike":
        return channel == "angular_velocity_x"
    if fault == "nonfinite":
        return channel == "linear_acceleration_x"
    if fault == "quaternion":
        return channel == "quaternion" or channel.startswith("orientation_")
    return False


def main():
    clean = make_clean()
    baseline = validate_signal_quality(clean)
    baseline_events = pd.DataFrame(baseline["events"])

    print("=" * 62)
    print("SENSORSCALE — DAY 4 FAULT INJECTION BENCHMARK")
    print("=" * 62)
    print(f"Clean synthetic rows: {len(clean)}")
    print(f"Baseline events: {len(baseline_events)}")

    results = []
    all_events = []

    for fault in ["spike", "frozen", "nonfinite", "quaternion"]:
        corrupted = inject(clean, fault)
        validation = validate_signal_quality(corrupted)
        events = pd.DataFrame(validation["events"])

        if events.empty:
            events = pd.DataFrame(columns=[
                "event_type", "channel", "row_position",
                "measured_value", "score",
            ])

        events["classified_fault"] = events["event_type"].map(fault_class)
        events["scenario"] = fault

        relevant = events[events["classified_fault"] == fault]
        matches = [
            matching_event(row, fault)
            for row in relevant.to_dict(orient="records")
        ]

        detected = any(matches)
        tp = int(detected)
        fp = sum(not item for item in matches)
        fn = int(not detected)

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        results.append({
            "fault": fault,
            "detected": detected,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "total_events": len(events),
        })

        if not events.empty:
            all_events.append(events)

        print(
            f"{fault:12s} detected={str(detected):5s} "
            f"precision={precision:.2f} recall={recall:.2f} "
            f"F1={f1:.2f} events={len(events)}"
        )

    report = {
        "project": "SensorScale",
        "day": 4,
        "dataset_type": "synthetic controlled test data",
        "original_xsens_data_modified": False,
        "records_per_scenario": ROWS,
        "sampling_frequency_hz": 100,
        "baseline_event_count": len(baseline_events),
        "fault_results": results,
        "all_faults_detected": all(r["detected"] for r in results),
        "mean_precision": round(float(np.mean([
            r["precision"] for r in results
        ])), 4),
        "mean_recall": round(float(np.mean([
            r["recall"] for r in results
        ])), 4),
        "mean_f1": round(float(np.mean([
            r["f1"] for r in results
        ])), 4),
    }

    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(report, indent=2))

    if all_events:
        pd.concat(all_events, ignore_index=True).to_csv(CSV_OUT, index=False)
    else:
        pd.DataFrame().to_csv(CSV_OUT, index=False)

    print("\nREPORTS")
    print(JSON_OUT)
    print(CSV_OUT)
    print(f"\nMean F1: {report['mean_f1']:.4f}")

    if not report["all_faults_detected"]:
        raise SystemExit(
            "Some injected faults were missed. Inspect metrics; "
            "do not claim a successful benchmark."
        )


if __name__ == "__main__":
    main()
