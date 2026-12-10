# SensorScale

A multi-IMU sensor-data validation, reliability-scoring, and parallel-processing pipeline in Python.

SensorScale ingests multi-sensor time-series recordings, evaluates their data quality, and writes clean, partitioned output for downstream use.

## Features

- Multi-IMU dataset ingestion and profiling
- Timestamp integrity validation (gaps, duplicates, non-monotonic samples)
- Signal-quality checks: non-finite values, spikes, frozen readings, quaternion validity
- Controlled synthetic fault injection for evaluating the detectors
- Per-sensor reliability scoring and accept / review / reject decisions
- Recording-level Parquet partitioning
- Sequential vs. multiprocessing benchmark
- Automated tests, evaluation reports, and visualizations

## Dataset

SensorScale is developed against the [Xsens human-activity IMU dataset](https://zenodo.org/records/21712401): 28 recordings, 3 IMUs (left thigh, pelvis, right thigh), 662,442 sensor records.

> **Note:** This is human-activity IMU data, not robot-mounted sensor data. Faults used for testing are injected into synthetic copies; the original dataset is never modified.

The raw dataset and generated Parquet output are not committed (see `.gitignore`). Download the dataset from Zenodo and place it in the data directory configured in `src/sensorscale/config.py`.

## Architecture

```text
Xsens CSV recordings
        |
        v
Dataset ingestion and profiling
        |
        v
Timestamp integrity validation
        |
        v
Signal-quality validation
        |
        v
Controlled fault-injection evaluation
        |
        v
Reliability scoring and decisions
        |
        v
Recording-level Parquet partitions
        |
        v
Sequential / parallel processing
        |
        v
Reports, metrics, and visualizations
```

## Installation

```bash
git clone https://github.com/dineshkrishnakumarkaushik2006-netizen/SensorScale.git
cd SensorScale
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the test suite:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

Run the full pipeline, including the sequential vs. parallel benchmark:

```bash
python -m scripts.run_pipeline
```

Reports and figures are written to `reports/`.

## Project layout

```text
src/sensorscale/   core library (ingestion, validation, scoring, partitioning)
scripts/           runnable entry points
tests/             unit and integration tests
reports/           generated metrics, figures, and benchmark output
docs/              design notes
```

## Results

<!-- Fill these in from the files in reports/ -->

| Metric | Value |
| --- | --- |
| Records processed | 662,442 |
| Fault-detection precision / recall (injected faults) | TODO |
| Sequential runtime | TODO |
| Parallel runtime (N workers) | TODO |
| Speedup | TODO |

## Limitations

- Evaluated on a single dataset of human-activity IMU recordings.
- Fault detectors are threshold-based and tuned on injected synthetic faults, so real-world fault behaviour may differ.
- Processing runs on a single machine; it is not a distributed system.

## License

Add a license file (e.g. MIT) and reference it here.