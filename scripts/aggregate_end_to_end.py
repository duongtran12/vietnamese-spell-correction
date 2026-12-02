"""Combine disjoint end-to-end evaluation shards from one validation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.io import write_json


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def aggregate(paths: list[Path], expected_sentences: int | None = None) -> dict:
    if not paths:
        raise ValueError("at least one shard is required")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    count = lambda key: sum(report[key] for report in reports)
    nested = lambda section, key: sum(report[section][key] for report in reports)
    sentences = count("sentences")
    if expected_sentences is not None and sentences != expected_sentences:
        raise ValueError(f"expected {expected_sentences} sentences, got {sentences}")
    errors = count("error_tokens")
    correct_tokens = count("correct_tokens")
    detected_true = nested("detection", "true_positive")
    detected_false = nested("detection", "false_positive")
    detected_missed = nested("detection", "false_negative")
    correct_changes = nested("correction", "correct_changes")
    all_changes = nested("correction", "all_changes")
    top_three = count("top_three_hits")
    precision = _ratio(detected_true, detected_true + detected_false)
    recall = _ratio(detected_true, errors)
    correction_precision = _ratio(correct_changes, all_changes)
    correction_recall = _ratio(correct_changes, errors)
    return {
        "sentences": sentences,
        "sentence_matches": count("sentence_matches"),
        "error_tokens": errors,
        "correct_tokens": correct_tokens,
        "false_corrections": count("false_corrections"),
        "top_three_hits": top_three,
        "detection": {
            "true_positive": detected_true,
            "false_positive": detected_false,
            "false_negative": detected_missed,
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
        },
        "correction": {
            "correct_changes": correct_changes,
            "all_changes": all_changes,
            "precision": correction_precision,
            "recall": correction_recall,
            "f1": _f1(correction_precision, correction_recall),
            "accuracy_at_1": correction_recall,
            "accuracy_at_3": _ratio(top_three, errors),
        },
        "sentence_accuracy": _ratio(count("sentence_matches"), sentences),
        "false_correction_rate": _ratio(count("false_corrections"), correct_tokens),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-sentences", type=int)
    args = parser.parse_args()
    result = aggregate(args.inputs, args.expected_sentences)
    write_json(args.output, result)
    print(f"Correction F1: {result['correction']['f1']:.4f}")
    print(f"Sentence accuracy: {result['sentence_accuracy']:.4f}")
    print(f"False correction rate: {result['false_correction_rate']:.4f}")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
