"""Fit a pairwise candidate ranker using VSEC train examples only."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import yaml

from src.data.io import read_jsonl, write_json
from src.inference import SpellingCorrectionPipeline


FEATURES = ("context", "edit", "frequency", "keep", "same_skeleton")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--trigram", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--inference-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-errors", type=int, default=1500)
    parser.add_argument("--max-clean", type=int, default=750)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    with args.inference_config.open(encoding="utf-8") as handle:
        inference = yaml.safe_load(handle)
    with Path("configs/ranking.yaml").open(encoding="utf-8") as handle:
        ranking = yaml.safe_load(handle)
    pipeline = SpellingCorrectionPipeline.from_artifacts(
        detector_checkpoint=args.detector,
        vocabulary_artifact=args.vocabulary,
        trigram_artifact=args.trigram,
        **inference,
        context_weight=ranking["ranker"]["context_weight"],
        edit_weight=ranking["ranker"]["edit_weight"],
        frequency_weight=ranking["ranker"]["frequency_weight"],
    )
    rows = read_jsonl(args.train)
    errors = [(row, index) for row in rows for index, label in enumerate(row["labels"]) if label]
    clean = [
        (row, index) for row in rows
        for index, label in enumerate(row["labels"])
        if not label and row["noisy_tokens"][index].isalpha()
    ]
    rng = random.Random(args.seed)
    selected = rng.sample(errors, min(args.max_errors, len(errors)))
    selected += rng.sample(clean, min(args.max_clean, len(clean)))
    rng.shuffle(selected)
    differences: list[list[float]] = []
    labels: list[int] = []
    covered = 0
    for row, index in selected:
        tokens = row["noisy_tokens"]
        target = row["clean_tokens"][index]
        candidates = pipeline._candidate_pool(tokens[index])
        gold = next((item for item in candidates if item.token.casefold() == target.casefold()), None)
        if gold is None:
            continue
        covered += 1
        ranker = pipeline.ranker
        gold_context = ranker.language_model.replacement_log_probability(tokens, index, gold.token)
        gold_features = ranker.features(tokens[index], gold, gold_context)
        for candidate in candidates:
            if candidate.token == gold.token:
                continue
            context = ranker.language_model.replacement_log_probability(tokens, index, candidate.token)
            features = ranker.features(tokens[index], candidate, context)
            difference = [gold_features[name] - features[name] for name in FEATURES]
            differences.extend((difference, [-value for value in difference]))
            labels.extend((1, 0))
    if not differences:
        raise ValueError("no train examples have both a target and competing candidate")
    matrix = np.asarray(differences, dtype=np.float64)
    scaler = StandardScaler(with_mean=False).fit(matrix)
    classifier = LogisticRegression(fit_intercept=False, max_iter=500).fit(
        scaler.transform(matrix), labels
    )
    coefficients = classifier.coef_[0] / scaler.scale_
    if coefficients[0] <= 0:
        raise ValueError("context weight must remain positive")
    weights = coefficients / coefficients[0]
    write_json(args.output, {
        "weights": dict(zip(FEATURES, weights.tolist(), strict=True)),
        "metadata": {
            "fit_split": "VSEC train",
            "train_path": str(args.train),
            "sampled_positions": len(selected),
            "target_in_pool": covered,
            "pairwise_training_rows": len(labels),
            "seed": args.seed,
        },
    })
    print(f"Coverage: {covered}/{len(selected)}; weights: {dict(zip(FEATURES, weights.tolist()))}")


if __name__ == "__main__":
    main()
