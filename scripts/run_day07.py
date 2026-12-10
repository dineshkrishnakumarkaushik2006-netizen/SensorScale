"""Day 7: final SensorScale evaluation and release report."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

# Verified results from the completed Day 1–6 runs.
# These are a recorded benchmark snapshot, not live measurements.
evaluation = {
    "project": "SensorScale",
    "dataset": {
        "name": "Xsens human-activity multi-IMU dataset",
        "recordings": 28,
        "sensors": 3,
        "sensor_groups": 84,
        "records": 662442,
        "nominal_sampling_rate_hz": 100,
        "missing_timestamps": 0,
        "duplicate_timestamps": 0,
        "missing_measurements": 0,
    },
    "signal_quality": {
        "nonfinite_values": 0,
        "spike_candidates": 250,
        "frozen_groups": 0,
        "invalid_quaternion_rows": 0,
        "groups_passed": 53,
        "groups_flagged": 31,
    },
    "controlled_fault_injection": {
        "scenarios": ["spike", "frozen signal", "non-finite value", "quaternion corruption"],
        "mean_f1": 1.0,
        "interpretation": (
            "Perfect event-level matching on four controlled synthetic scenarios. "
            "This is not a measure of general real-world detection accuracy."
        ),
    },
    "reliability_scoring": {
        "average_score": 95.24,
        "accept": 53,
        "flag": 31,
        "quarantine": 0,
        "reject": 0,
        "interpretation": (
            "Heuristic rule-based scores, not calibrated probabilities or an industry standard."
        ),
    },
    "scalable_processing": {
        "partitions": 28,
        "logical_processors_available": 4,
        "parallel_workers": 4,
        "sequential_seconds": 4.9057,
        "parallel_seconds": 2.5215,
        "sequential_records_per_second": 135035.93,
        "parallel_records_per_second": 262718.62,
        "speedup": 1.946,
        "decisions_identical": True,
        "interpretation": (
            "One measured run on the available machine and dataset. "
            "Performance may differ on other hardware and workloads."
        ),
    },
    "testing": {
        "tests_passed": 32,
        "test_status": "PASS",
    },
    "limitations": [
        "The source dataset contains human-activity IMU recordings, not robot-mounted sensor recordings.",
        "The spike detector reports candidate anomalies; some may represent genuine movement.",
        "Reliability scores use heuristic penalties and are not calibrated probabilities.",
        "Fault-injection F1 is measured only on four controlled synthetic scenarios.",
        "The parallel speedup is from one benchmark run and is not a universal performance guarantee.",
        "No complete end-to-end production deployment or distributed-cluster benchmark is claimed.",
    ],
}

# Save machine-readable evaluation.
json_path = REPORTS / "day07_final_evaluation.json"
json_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

# Quality decision chart.
quality = evaluation["reliability_scoring"]
plt.figure(figsize=(8, 5))
plt.bar(
    ["ACCEPT", "FLAG", "QUARANTINE", "REJECT"],
    [
        quality["accept"],
        quality["flag"],
        quality["quarantine"],
        quality["reject"],
    ],
)
plt.title("SensorScale: Sensor Reliability Decisions")
plt.xlabel("Decision")
plt.ylabel("Recording-sensor groups")
plt.tight_layout()
plt.savefig(REPORTS / "day07_quality_decisions.png", dpi=160)
plt.close()

# Sequential versus parallel benchmark chart.
benchmark = evaluation["scalable_processing"]
plt.figure(figsize=(8, 5))
plt.bar(
    ["Sequential", "Parallel"],
    [
        benchmark["sequential_records_per_second"],
        benchmark["parallel_records_per_second"],
    ],
)
plt.title("SensorScale: Processing Throughput")
plt.ylabel("Records per second")
plt.tight_layout()
plt.savefig(REPORTS / "day07_parallel_benchmark.png", dpi=160)
plt.close()

# Human-readable final report.
report = f"""# SensorScale — Final Engineering Evaluation

## Project summary

SensorScale is a Python pipeline for ingesting, validating, scoring, and
processing multi-IMU time-series data. It combines timestamp integrity
checks, signal-quality validation, controlled fault injection, heuristic
reliability scoring, Parquet partitioning, and parallel processing.

## Dataset profile

| Metric | Result |
|---|---:|
| Dataset | Xsens human-activity IMU |
| Recordings | {evaluation["dataset"]["recordings"]} |
| Sensors | {evaluation["dataset"]["sensors"]} |
| Recording-sensor groups | {evaluation["dataset"]["sensor_groups"]} |
| Sensor records | {evaluation["dataset"]["records"]:,} |
| Nominal sampling rate | {evaluation["dataset"]["nominal_sampling_rate_hz"]} Hz |
| Missing timestamps | {evaluation["dataset"]["missing_timestamps"]} |
| Duplicate timestamps | {evaluation["dataset"]["duplicate_timestamps"]} |
| Missing measurements | {evaluation["dataset"]["missing_measurements"]} |

**Dataset provenance:** The source is an Xsens human-activity dataset.
These are human-motion IMU recordings, not robot-mounted sensor recordings.

Source: https://zenodo.org/records/21712401

## Validation and reliability

The pipeline checks timestamp integrity, non-finite measurements, candidate
spikes, repeated/frozen readings, and quaternion validity.

| Decision | Groups |
|---|---:|
| ACCEPT | {quality["accept"]} |
| FLAG | {quality["flag"]} |
| QUARANTINE | {quality["quarantine"]} |
| REJECT | {quality["reject"]} |

Average heuristic reliability score: **{quality["average_score"]}/100**.

The {evaluation["signal_quality"]["spike_candidates"]:,} spike detections are
candidate anomalies, not confirmed hardware faults. The 31 flagged groups
were primarily driven by these candidates and may require investigation.

![Reliability decisions](day07_quality_decisions.png)

## Controlled fault-injection evaluation

Four synthetic scenarios were tested: spike, frozen signal, non-finite
measurement, and quaternion corruption.

Mean event-level F1: **{evaluation["controlled_fault_injection"]["mean_f1"]:.2f}**.

This result applies only to the four controlled test scenarios. It should
not be interpreted as general real-world detection accuracy.

## Scalable processing benchmark

The pipeline processed 28 recording-level Parquet partitions.

| Metric | Sequential | Parallel |
|---|---:|---:|
| Runtime | {benchmark["sequential_seconds"]:.4f} s | {benchmark["parallel_seconds"]:.4f} s |
| Throughput | {benchmark["sequential_records_per_second"]:,.2f} records/s | {benchmark["parallel_records_per_second"]:,.2f} records/s |

Measured speedup: **{benchmark["speedup"]:.3f}×**.

Sequential and parallel decisions identical: **{benchmark["decisions_identical"]}**.

![Processing benchmark](day07_parallel_benchmark.png)

This is one benchmark run on the available machine with four logical
processors and this dataset. Results are workload- and hardware-dependent.

## Testing

Final recorded test result: **{evaluation["testing"]["tests_passed"]} passed**.

## Limitations and responsible interpretation

""" + "\n".join(f"- {item}" for item in evaluation["limitations"]) + """

## Engineering conclusion

SensorScale demonstrates a complete, testable sensor-data workflow:
dataset ingestion, timestamp and signal validation, controlled fault
injection, explainable reliability decisions, Parquet partitioning, and
parallel processing with decision consistency checks.

It is a portfolio-scale engineering project and a foundation for extending
the pipeline to robot-generated sensor datasets.
"""

md_path = REPORTS / "day07_final_report.md"
md_path.write_text(report, encoding="utf-8")

print("=" * 64)
print("SENSORSCALE — DAY 7 FINAL EVALUATION")
print("=" * 64)
print(f"Dataset records: {evaluation['dataset']['records']:,}")
print(f"Recording-sensor groups: {evaluation['dataset']['sensor_groups']}")
print(f"Reliability decisions: {quality['accept']} ACCEPT / {quality['flag']} FLAG")
print(f"Parallel speedup (recorded benchmark): {benchmark['speedup']:.3f}x")
print(f"Sequential/parallel decisions identical: {benchmark['decisions_identical']}")
print(f"Recorded tests passed: {evaluation['testing']['tests_passed']}")
print()
print("Generated:")
print(json_path.relative_to(ROOT))
print(md_path.relative_to(ROOT))
print("reports/day07_quality_decisions.png")
print("reports/day07_parallel_benchmark.png")