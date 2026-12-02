from src.evaluation.end_to_end import evaluate_end_to_end
from scripts.aggregate_end_to_end import aggregate
import json
import pytest
from tests.test_inference import _pipeline


def test_end_to_end_metrics_cover_detection_correction_and_sentences() -> None:
    records = [
        {
            "noisy_tokens": ["tôi", "đi", "họ", "."],
            "clean_tokens": ["tôi", "đi", "học", "."],
            "labels": [0, 0, 1, 0],
        },
        {
            "noisy_tokens": ["tôi", "đi", "học", "."],
            "clean_tokens": ["tôi", "đi", "học", "."],
            "labels": [0, 0, 0, 0],
        },
    ]

    metrics = evaluate_end_to_end(_pipeline(), records)

    assert metrics["detection"]["f1"] == 1.0
    assert metrics["correction"]["accuracy_at_1"] == 1.0
    assert metrics["correction"]["accuracy_at_3"] == 1.0
    assert metrics["sentence_accuracy"] == 1.0
    assert metrics["false_correction_rate"] == 0.0


def test_disjoint_shard_aggregation_matches_unsplit_evaluation(tmp_path) -> None:
    records = [
        {"noisy_tokens": ["tôi", "đi", "họ"], "clean_tokens": ["tôi", "đi", "học"], "labels": [0, 0, 1]},
        {"noisy_tokens": ["tôi", "đi", "học"], "clean_tokens": ["tôi", "đi", "học"], "labels": [0, 0, 0]},
    ]
    paths = []
    for index, record in enumerate(records):
        path = tmp_path / f"shard-{index}.json"
        path.write_text(json.dumps(evaluate_end_to_end(_pipeline(), [record])), encoding="utf-8")
        paths.append(path)

    assert aggregate(paths, expected_sentences=2) == evaluate_end_to_end(_pipeline(), records)
    with pytest.raises(ValueError, match="expected 3 sentences"):
        aggregate(paths, expected_sentences=3)

