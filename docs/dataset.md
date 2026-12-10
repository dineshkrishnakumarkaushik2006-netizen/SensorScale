# SensorScale Dataset

## Source
Xsens multi-IMU human activity recordings.
https://zenodo.org/records/21712401

## Hardware and measurements
- Three Xsens IMUs: left thigh, pelvis and right thigh.
- Nominal sampling frequency: 100 Hz, verified from recorded timestamps.
- Quaternion orientation.
- 3-axis angular velocity.
- 3-axis linear acceleration.
- 3-axis magnetic field.

## Dataset structure
- 28 CSV recordings.
- 43 columns per recording.
- Three metadata/header rows.
- Relative timestamps in seconds.
- Three sensor measurement blocks per row.

## Pipeline
Raw wide-format CSV files are transformed into a normalized long-format
Parquet dataset.

## Data integrity
The original recordings are preserved separately.
Synthetic or injected faults used for testing will be explicitly labeled
and will not be presented as naturally occurring dataset faults.

## Dataset limitation
These are human-worn IMU recordings, not robot-mounted sensor recordings.
