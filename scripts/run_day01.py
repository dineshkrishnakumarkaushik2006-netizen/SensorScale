import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.sensorscale.ingestion import load_dataset, profile_dataset


RAW_DIR = Path("data/raw/xsens_raw/Raw_Data")
REPORT_DIR = Path("reports")
PROCESSED_DIR = Path("data/processed")


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(exist_ok=True)

    print("=" * 65)
    print("SENSORSCALE — DAY 1 INGESTION AND PROFILING")
    print("=" * 65)

    df = load_dataset(RAW_DIR)

    print(f"\nLoaded sensor records: {len(df):,}")
    print(f"Recordings: {df['source_file'].nunique()}")
    print(f"Sensors: {df['sensor_name'].nunique()}")

    parquet_path = PROCESSED_DIR / "xsens_imu.parquet"
    df.to_parquet(parquet_path, index=False)

    profile = profile_dataset(df)

    profile_path = REPORT_DIR / "day01_dataset_profile.json"
    with profile_path.open("w") as f:
        json.dump(profile, f, indent=2)

    print("\nDATASET PROFILE")
    print("-" * 65)

    for key, value in profile.items():
        if key != "per_recording_sensor":
            print(f"{key}: {value}")

    print("\nPER-SENSOR RECORDING CHECK")
    print("-" * 65)

    for item in profile["per_recording_sensor"][:9]:
        print(
            f"{item['source_file']:26} "
            f"{item['sensor_name']:12} "
            f"rows={item['records']:6,} "
            f"Hz={item['estimated_frequency_hz']}"
        )

    # Plot the three sensors' acceleration and angular-velocity magnitudes
    walk = df[df["source_file"] == "Walk_1.csv"].copy()

    if walk.empty:
        raise RuntimeError("Walk_1.csv was not found in the ingested dataset")

    walk["acceleration_magnitude"] = np.sqrt(
        walk["accel_x"] ** 2
        + walk["accel_y"] ** 2
        + walk["accel_z"] ** 2
    )

    walk["angular_velocity_magnitude"] = np.sqrt(
        walk["gyro_x"] ** 2
        + walk["gyro_y"] ** 2
        + walk["gyro_z"] ** 2
    )

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    for sensor in ["left_thigh", "pelvis", "right_thigh"]:
        sensor_data = walk[walk["sensor_name"] == sensor].sort_values(
            "timestamp_s"
        )

        axes[0].plot(
            sensor_data["timestamp_s"],
            sensor_data["acceleration_magnitude"],
            label=sensor,
            linewidth=0.8,
        )

        axes[1].plot(
            sensor_data["timestamp_s"],
            sensor_data["angular_velocity_magnitude"],
            label=sensor,
            linewidth=0.8,
        )

    axes[0].set_title("Acceleration magnitude — Walk_1")
    axes[0].set_ylabel("Acceleration magnitude")
    axes[1].set_title("Angular velocity magnitude — Walk_1")
    axes[1].set_ylabel("Angular velocity magnitude")
    axes[1].set_xlabel("Relative timestamp (seconds)")

    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()

    fig.suptitle("SensorScale — Three-IMU Sensor Exploration")
    fig.tight_layout()

    plot_path = REPORT_DIR / "day01_imu_visualization.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print("\nOUTPUT FILES")
    print("-" * 65)
    print(parquet_path)
    print(profile_path)
    print(plot_path)
    print("\nDay 1 pipeline completed.")


if __name__ == "__main__":
    main()
