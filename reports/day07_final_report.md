# SensorScale — Final Engineering Evaluation

## Project summary

SensorScale is a Python pipeline for ingesting, validating, scoring, and
processing multi-IMU time-series data. It combines timestamp integrity
checks, signal-quality validation, controlled fault injection, heuristic
reliability scoring, Parquet partitioning, and parallel processing.

## Dataset profile

| Metric | Result |
|---|---:|
| Dataset | Xsens human-activity IMU |
| Recordings | 28 |
| Sensors | 3 |
| Recording-sensor groups | 84 |
| Sensor records | 662,442 |
| Nominal sampling rate | 100 Hz |
| Missing timestamps | 0 |
| Duplicate timestamps | 0 |
| Missing measurements | 0 |

**Dataset provenance:** The source is an Xsens human-activity dataset.
These are human-motion IMU recordings, not robot-mounted sensor recordings.

Source: https://zenodo.org/records/21712401

## Validation and reliability

The pipeline checks timestamp integrity, non-finite measurements, candidate
spikes, repeated/frozen readings, and quaternion validity.

| Decision | Groups |
|---|---:|
| ACCEPT | 53 |
| FLAG | 31 |
| QUARANTINE | 0 |
| REJECT | 0 |

Average heuristic reliability score: **95.24/100**.

The 250 spike detections are
candidate anomalies, not confirmed hardware faults. The 31 flagged groups
were primarily driven by these candidates and may require investigation.

![Reliability decisions](day07_quality_decisions.png)

## Controlled fault-injection evaluation

Four synthetic scenarios were tested: spike, frozen signal, non-finite
measurement, and quaternion corruption.

Mean event-level F1: **1.00**.

This result applies only to the four controlled test scenarios. It should
not be interpreted as general real-world detection accuracy.

## Scalable processing benchmark

The pipeline processed 28 recording-level Parquet partitions.

| Metric | Sequential | Parallel |
|---|---:|---:|
| Runtime | 4.9057 s | 2.5215 s |
| Throughput | 135,035.93 records/s | 262,718.62 records/s |

Measured speedup: **1.946×**.

Sequential and parallel decisions identical: **True**.

![Processing benchmark](day07_parallel_benchmark.png)

This is one benchmark run on the available machine with four logical
processors and this dataset. Results are workload- and hardware-dependent.

## Testing

Final recorded test result: **32 passed**.

## Limitations and responsible interpretation

- The source dataset contains human-activity IMU recordings, not robot-mounted sensor recordings.
- The spike detector reports candidate anomalies; some may represent genuine movement.
- Reliability scores use heuristic penalties and are not calibrated probabilities.
- Fault-injection F1 is measured only on four controlled synthetic scenarios.
- The parallel speedup is from one benchmark run and is not a universal performance guarantee.
- No complete end-to-end production deployment or distributed-cluster benchmark is claimed.

## Engineering conclusion

SensorScale demonstrates a complete, testable sensor-data workflow:
dataset ingestion, timestamp and signal validation, controlled fault
injection, explainable reliability decisions, Parquet partitioning, and
parallel processing with decision consistency checks.

It is a portfolio-scale engineering project and a foundation for extending
the pipeline to robot-generated sensor datasets.
