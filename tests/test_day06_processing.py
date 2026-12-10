from scripts.run_day06 import calculate_metrics, decision_signature


def test_processing_metrics():
    results = [{
        "records_processed": 100,
        "groups_processed": 2,
        "decision_counts": {
            "ACCEPT": 1,
            "FLAG": 1,
            "QUARANTINE": 0,
            "REJECT": 0,
        },
        "decisions": [],
    }]

    metrics = calculate_metrics(
        results,
        elapsed=2.0,
        dataset_bytes=1024 * 1024,
    )

    assert metrics["records_processed"] == 100
    assert metrics["groups_processed"] == 2
    assert metrics["records_per_second"] == 50.0
    assert metrics["throughput_mb_per_second"] == 0.5


def test_decision_signature_is_order_independent():
    first = {
        "decisions": [
            {
                "source_file": "b.csv",
                "sensor_name": "pelvis",
                "reliability_score": 98,
                "decision": "FLAG",
                "reasons": "spike_count=1",
            },
            {
                "source_file": "a.csv",
                "sensor_name": "pelvis",
                "reliability_score": 100,
                "decision": "ACCEPT",
                "reasons": "No detected issues",
            },
        ]
    }

    second = {
        "decisions": list(reversed(first["decisions"]))
    }

    assert decision_signature([first]) == decision_signature([second])