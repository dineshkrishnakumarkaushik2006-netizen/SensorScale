# SensorScale

# SensorScale

A multi-IMU sensor-data validation, reliability scoring, and scalable
processing pipeline built with Python.

## Overview

SensorScale processes multi-sensor time-series recordings and evaluates
their data quality before downstream use.

The pipeline includes:

- Multi-IMU dataset ingestion and profiling
- Timestamp integrity validation
- Signal-quality checks for non-finite values, spikes, frozen readings,
  and quaternion validity
- Controlled synthetic fault injection
- Per-sensor reliability scoring and data-quality decisions
- Recording-level Parquet partitioning
- Sequential versus multiprocessing benchmark
- Automated tests and evaluation reports

## Dataset

The project uses the Xsens human-activity IMU dataset:

https://zenodo.org/records/21712401

The dataset contains 28 recordings, three IMUs, and 662,442 sensor records.
The sensors are positioned on the left thigh, pelvis, and right thigh.

**Important:** This is human-activity IMU data, not robot-mounted sensor
data. Faults used for controlled testing are injected into synthetic
copies; the original dataset is preserved.


**Important:** The README's run commands assume your Day 1–6 scripts are still present and their dataset paths are configured. Do not commit the raw dataset or generated Parquet data; your `.gitignore` should continue excluding them.

## 3. Run Day 7 and verify everything

Run these commands in the terminal, from the project root:

```bash
cd ~/projects/sensorscale
source .venv/bin/activate

python -m py_compile scripts/run_day07.py

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q

python -m scripts.run_day07

ls -lh reports/day07_*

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