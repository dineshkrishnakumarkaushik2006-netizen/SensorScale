# SensorScale
## Multi-IMU Sensor Data Engineering Pipeline

SensorScale is a robotics-oriented sensor data engineering project focused on
multi-sensor ingestion, time-series validation, data quality assessment,
fault detection, reliability scoring and scalable processing.

## Dataset

Source: https://zenodo.org/records/21712401

The project currently uses Xsens human activity recordings.

- 28 CSV recordings
- 3 IMUs: left thigh, pelvis and right thigh
- 100 Hz nominal sampling frequency, verified from timestamps
- Quaternion orientation
- 3-axis angular velocity
- 3-axis linear acceleration
- 3-axis magnetic field

The dataset contains human-worn IMUs, not robot-mounted sensors.

## Technology Stack

- Python
- Pandas and NumPy
- PyArrow and Parquet
- DuckDB
- Pytest
- Matplotlib

## Day 1 — Multi-IMU Ingestion and Profiling

Implemented:

- CSV ingestion across 28 recordings.
- Wide-to-long sensor data normalization.
- Multi-IMU data processing.
- Timestamp and measurement profiling.
- Sampling-frequency estimation.
- Parquet export.
- JSON dataset profiling.
- Sensor signal visualization.
- Automated ingestion tests.

### Verified results

| Metric | Result |
|---|---:|
| Recordings | 28 |
| Sensors per recording | 3 |
| Total sensor records | 662,442 |
| Median sampling frequency | 100 Hz |
| Missing timestamps | 0 |
| Duplicate timestamps | 0 |
| Missing measurements | 0 |

### Generated artifacts

- `data/processed/xsens_imu.parquet`
- `reports/day01_dataset_profile.json`
- `reports/day01_imu_visualization.png`

## Project Structure

```text
sensorscale/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   └── dataset.md
├── reports/
├── scripts/
├── src/
│   └── sensorscale/
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```

## Running the Project

Run the Day 1 ingestion pipeline:

```bash
python -m scripts.run_day01
```

Run tests:

```bash
PYTHONPATH=. pytest -q
```

## Data Integrity

Raw recordings are kept separate from processed outputs.

Synthetic or injected faults used for testing will be explicitly labeled
and evaluated against known fault labels. They will not be represented as
naturally occurring faults in the source dataset.

## Roadmap

1. Timestamp integrity and sampling-gap detection.
2. Sensor-level anomaly and fault detection.
3. Reliability scoring and quarantine decisions.
4. Scalable processing and performance benchmarking.
5. Dataset quality evaluation and reproducible releases.
