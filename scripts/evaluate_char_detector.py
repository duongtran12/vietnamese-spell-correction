"""Test whether character n-grams add detection signal for unseen typos."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.data.io import read_jsonl, write_json
from src.models.bilstm_detector import BiLSTMDetector, BiLSTMDetectorConfig


def _metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float | int]:
    tp = int(np.sum((predictions == 1) & (labels == 1)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train = read_jsonl(args.train)
    validation = read_jsonl(args.validation)
    positives = [token.casefold() for row in train for token, label in zip(row["noisy_tokens"], row["labels"]) if label]
    negatives = [token.casefold() for row in train for token, label in zip(row["noisy_tokens"], row["labels"]) if not label and token.isalpha()]
    negatives = random.Random(73).sample(negatives, min(3 * len(positives), len(negatives)))
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
    train_tokens = positives + negatives
    train_labels = np.asarray([1] * len(positives) + [0] * len(negatives))
    features = vectorizer.fit_transform(train_tokens)
    classifier = LogisticRegression(max_iter=400, class_weight="balanced").fit(features, train_labels)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    vocabulary = checkpoint["vocabulary"]
    detector = BiLSTMDetector(BiLSTMDetectorConfig(**checkpoint["model_config"]))
    detector.load_state_dict(checkpoint["model_state_dict"])
    detector.eval()
    tokens: list[str] = []
    labels: list[int] = []
    base_scores: list[float] = []
    unknown_tokens: list[bool] = []
    with torch.no_grad():
        for row in validation:
            current = row["noisy_tokens"]
            ids = torch.tensor([[vocabulary.get(token, vocabulary["<UNK>"]) for token in current]])
            lengths = torch.tensor([len(current)])
            probabilities = torch.softmax(detector(ids, lengths), dim=-1)[0, :, 1]
            tokens.extend(token.casefold() for token in current)
            unknown_tokens.extend(token not in vocabulary for token in current)
            labels.extend(row["labels"])
            base_scores.extend(probabilities.tolist())
    actual = np.asarray(labels)
    base = np.asarray(base_scores)
    char = classifier.predict_proba(vectorizer.transform(tokens))[:, 1]
    fused = np.where(np.asarray(unknown_tokens), np.maximum(base, char), base)
    results = {}
    for threshold in (0.5, 0.7, 0.8, 0.9):
        results[f"char_{threshold}"] = _metrics(actual, char >= threshold)
        results[f"bilstm_{threshold}"] = _metrics(actual, base >= threshold)
        results[f"fused_oov_{threshold}"] = _metrics(actual, fused >= threshold)
    write_json(args.output, {
        "training_error_tokens": len(positives),
        "training_clean_tokens": len(negatives),
        "validation_tokens": len(tokens),
        "metrics": results,
    })
    print({key: round(value["f1"], 4) for key, value in results.items()})


if __name__ == "__main__":
    main()
