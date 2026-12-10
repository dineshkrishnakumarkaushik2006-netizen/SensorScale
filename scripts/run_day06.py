"""Day 6: partitioned, sequential and parallel sensor processing."""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src.sensorscale.timestamp_validation import validate_timestamps
from src.sensorscale.signal_validation import validate_signal_quality
from src.sensorscale.reliability_scoring import score_sensor_reliability


DATA_PATH = Path("data/processed/xsens_imu.parquet")
PARTITION_DIR = Path("data/processed/recording_partitions")
REPORT_DIR = Path("reports")

SUMMARY_PATH = REPORT_DIR / "day06_processing_benchmark.json"
DECISIONS_PATH = REPORT_DIR / "day06_processing_decisions.csv"


def prepare_partitions():
    """Split the dataset into one Parquet file per recording."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    PARTITION_DIR.mkdir(parents=True, exist_ok=True)

    for old_file in PARTITION_DIR.glob("recording_*.parquet"):
        old_file.unlink()

    dataframe = pd.read_parquet(DATA_PATH)

    if "source_file" not in dataframe.columns:
        raise ValueError("Dataset is missing source_file column.")

    partition_paths = []

    recordings = sorted(dataframe["source_file"].dropna().unique())

    for index, recording in enumerate(recordings):
        recording_data = dataframe[
            dataframe["source_file"] == recording
        ].copy()

        partition_path = (
            PARTITION_DIR / f"recording_{index:03d}.parquet"
        )

        recording_data.to_parquet(partition_path, index=False)
        partition_paths.append(str(partition_path))

    del dataframe

    return partition_paths


def process_partition(partition_path):
    """Validate and score one recording partition."""

    dataframe = pd.read_parquet(partition_path)

    timestamp_result = validate_timestamps(dataframe)
    signal_result = validate_signal_quality(dataframe)

    reliability_result = score_sensor_reliability(
        timestamp_result["per_sensor_recording"],
        signal_result["groups"],
    )

    decisions = reliability_result["groups"]

    decision_counts = {
        decision: int((decisions["decision"] == decision).sum())
        for decision in ("ACCEPT", "FLAG", "QUARANTINE", "REJECT")
    }

    result = {
        "partition": Path(partition_path).name,
        "records_processed": int(len(dataframe)),
        "groups_processed": int(len(decisions)),
        "decision_counts": decision_counts,
        "decisions": decisions.to_dict(orient="records"),
    }

    del dataframe

    return result


def run_sequential(partition_paths):
    """Process recording partitions one at a time."""

    started = time.perf_counter()

    results = [
        process_partition(path)
        for path in partition_paths
    ]

    elapsed = time.perf_counter() - started

    return results, elapsed


def run_parallel(partition_paths, workers):
    """Process independent recording partitions in separate processes."""

    started = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(
            executor.map(process_partition, partition_paths)
        )

    elapsed = time.perf_counter() - started

    return results, elapsed


def flatten_decisions(results):
    """Combine and consistently sort group-level decisions."""

    rows = []

    for result in results:
        rows.extend(result["decisions"])

    return pd.DataFrame(rows).sort_values(
        ["source_file", "sensor_name"]
    ).reset_index(drop=True)


def decision_signature(results):
    """Create a stable comparison of reliability decisions."""

    decisions = flatten_decisions(results)

    columns = [
        "source_file",
        "sensor_name",
        "reliability_score",
        "decision",
        "reasons",
    ]

    return decisions[columns].to_dict(orient="records")


def calculate_metrics(results, elapsed, dataset_bytes):
    """Calculate processing throughput."""

    rows = sum(item["records_processed"] for item in results)
    groups = sum(item["groups_processed"] for item in results)

    total_decisions = {
        decision: sum(
            item["decision_counts"][decision]
            for item in results
        )
        for decision in ("ACCEPT", "FLAG", "QUARANTINE", "REJECT")
    }

    safe_elapsed = max(elapsed, 0.000001)

    return {
        "processing_seconds": round(elapsed, 4),
        "records_processed": rows,
        "groups_processed": groups,
        "records_per_second": round(rows / safe_elapsed, 2),
        "throughput_mb_per_second": round(
            (dataset_bytes / (1024 * 1024)) / safe_elapsed, 2
        ),
        "decision_counts": total_decisions,
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("SENSORSCALE — DAY 6 SCALABLE PROCESSING")
    print("=" * 64)

    print("\nPreparing recording-level Parquet partitions...")
    partition_started = time.perf_counter()

    partition_paths = prepare_partitions()

    partition_time = time.perf_counter() - partition_started
    dataset_bytes = DATA_PATH.stat().st_size

    print(f"Partitions created: {len(partition_paths)}")
    print(f"Partition preparation: {partition_time:.2f} seconds")

    if not partition_paths:
        raise RuntimeError("No recording partitions were created.")

    partition_bytes = sum(Path(path).stat().st_size for path in partition_paths)

    total_rows = sum(
        pd.read_parquet(path, columns=["source_file"]).shape[0]
        for path in partition_paths
    )

    workers = min(4, os.cpu_count() or 1, len(partition_paths))

    print(f"CPU logical processors available: {os.cpu_count()}")
    print(f"Parallel workers: {workers}")
    print(f"Total records: {total_rows:,}")

    print("\nRunning sequential processing...")
    sequential_results, sequential_time = run_sequential(
        partition_paths
    )

    print("Sequential processing completed.")

    print("\nRunning parallel processing...")
    parallel_results, parallel_time = run_parallel(
        partition_paths,
        workers,
    )

    print("Parallel processing completed.")

    sequential_metrics = calculate_metrics(
        sequential_results,
        sequential_time,
        partition_bytes,
    )

    parallel_metrics = calculate_metrics(
        parallel_results,
        parallel_time,
        partition_bytes,
    )

    equivalent = (
        decision_signature(sequential_results)
        == decision_signature(parallel_results)
    )

    speedup = (
        sequential_time / parallel_time
        if parallel_time > 0 else 0.0
    )

    sequential_decisions = flatten_decisions(sequential_results)
    parallel_decisions = flatten_decisions(parallel_results)

    if not equivalent:
        raise RuntimeError(
            "Sequential and parallel reliability decisions differ."
        )

    parallel_decisions.to_csv(DECISIONS_PATH, index=False)

    summary = {
        "dataset": str(DATA_PATH),
        "dataset_size_bytes": dataset_bytes,
        "dataset_size_mb": round(
            dataset_bytes / (1024 * 1024), 2
        ),
        "partition_data_size_bytes": partition_bytes,
        "total_records": total_rows,
        "recording_partitions": len(partition_paths),
        "logical_processors_available": os.cpu_count(),
        "parallel_workers": workers,
        "partition_preparation_seconds": round(partition_time, 4),
        "sequential": sequential_metrics,
        "parallel": parallel_metrics,
        "parallel_speedup": round(speedup, 3),
        "parallel_faster_than_sequential": (
            parallel_time < sequential_time
        ),
        "decisions_identical": equivalent,
        "benchmark_notes": [
            "Partition preparation is measured separately.",
            "Processing timings include reading partition files and validation.",
            "Throughput uses the combined size of the partition files read.",
            "Parallel speedup is measured on this machine and dataset.",
            "A slower parallel result is valid benchmark evidence.",
        ],
    }

    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)

    print("\n" + "=" * 64)
    print("PROCESSING BENCHMARK")
    print("=" * 64)

    print("\nSEQUENTIAL")
    print(f"Time: {sequential_metrics['processing_seconds']} seconds")
    print(
        "Records/sec: "
        f"{sequential_metrics['records_per_second']:,.2f}"
    )
    print(
        "Throughput: "
        f"{sequential_metrics['throughput_mb_per_second']} MB/s"
    )

    print("\nPARALLEL")
    print(f"Time: {parallel_metrics['processing_seconds']} seconds")
    print(
        "Records/sec: "
        f"{parallel_metrics['records_per_second']:,.2f}"
    )
    print(
        "Throughput: "
        f"{parallel_metrics['throughput_mb_per_second']} MB/s"
    )

    print(f"\nParallel speedup: {speedup:.3f}x")
    print(f"Decisions identical: {equivalent}")

    print("\nPARALLEL DECISION COUNTS")
    for decision, count in parallel_metrics["decision_counts"].items():
        print(f"{decision:12s}: {count}")

    print("\nREPORTS GENERATED")
    print(SUMMARY_PATH)
    print(DECISIONS_PATH)

    print("\nDay 6 scalable processing benchmark completed.")


if __name__ == "__main__":
    main()