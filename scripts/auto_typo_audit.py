"""Generate held-out typo challenges and diagnose end-to-end corrections."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from typing import Any

import yaml

from src.data.io import read_jsonl, write_json
from src.data.noise import corrupt_token
from src.inference import SpellingCorrectionPipeline


OPERATIONS = (
    "delete", "insert", "substitute", "transpose", "diacritic",
    "repeat", "telex", "late_w", "plain_repeat", "plain", "keyboard",
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", "--source", dest="source", type=Path, required=True)
    parser.add_argument("--source-split", choices=("train", "validation"), default="validation")
    parser.add_argument("--operations", nargs="+", choices=OPERATIONS, default=OPERATIONS)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--trigram", type=Path, required=True)
    parser.add_argument("--inference-config", type=Path, default=Path("configs/inference_vsec_adapted.yaml"))
    parser.add_argument("--ranking-config", type=Path, default=Path("configs/ranking.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-operation", type=int, default=20)
    parser.add_argument("--clean-controls", type=int, default=30)
    parser.add_argument("--min-frequency", type=int, default=20)
    parser.add_argument("--seed", type=int, default=73)
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"configuration must be an object: {path}")
    return data


def _challenge_rows(
    source: list[dict[str, Any]],
    frequencies: dict[str, int],
    operation: str,
    *,
    count: int,
    min_frequency: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    indices = list(range(len(source)))
    rng.shuffle(indices)
    challenges = []
    for row_index in indices:
        clean = list(source[row_index]["clean_tokens"])
        positions = [
            index for index, token in enumerate(clean)
            if token.isalpha()
            and 3 <= len(token) <= 12
            and frequencies.get(token.casefold(), 0) >= min_frequency
        ]
        rng.shuffle(positions)
        for position in positions:
            noisy_word = corrupt_token(clean[position], operation, rng)
            if noisy_word is None or noisy_word == clean[position]:
                continue
            noisy = clean.copy()
            noisy[position] = noisy_word
            challenges.append({
                "clean_tokens": clean,
                "noisy_tokens": noisy,
                "error_index": position,
            })
            break
        if len(challenges) >= count:
            break
    if len(challenges) < count:
        raise ValueError(f"only {len(challenges)} cases available for {operation}")
    return challenges


def _audit_group(
    pipeline: SpellingCorrectionPipeline,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    examples = []
    for record in records:
        clean = record["clean_tokens"]
        noisy = record["noisy_tokens"]
        position = record["error_index"]
        result = pipeline.correct_tokens(noisy)
        confidence = pipeline.detector_probabilities(noisy)[position]
        candidates = pipeline._candidate_pool(noisy[position])
        target_in_pool = clean[position] in {
            candidate.token for candidate in candidates
        } or clean[position].casefold() in {
            candidate.token.casefold() for candidate in candidates
        }
        counts["cases"] += 1
        counts["target_in_pool"] += int(target_in_pool)
        counts["detector_at_0_25"] += int(confidence >= 0.25)
        counts["detector_at_0_8"] += int(confidence >= 0.8)
        applied = result.corrected_tokens[position]
        if applied == clean[position]:
            counts["correct"] += 1
            continue
        if applied == noisy[position]:
            counts["unchanged"] += 1
        else:
            counts["wrong_change"] += 1
        if confidence < 0.25:
            reason = "detection"
        elif not target_in_pool:
            reason = "candidate"
        else:
            reason = "ranking_or_gate"
        counts[f"failure_{reason}"] += 1
        if len(examples) < 4:
            examples.append({
                "input": " ".join(noisy),
                "expected": clean[position],
                "actual": applied,
                "confidence": round(confidence, 4),
                "reason": reason,
            })
    return {**counts, "accuracy": counts["correct"] / counts["cases"], "failures": examples}


def main() -> None:
    args = _arguments()
    if args.per_operation < 1 or args.clean_controls < 1:
        raise ValueError("sample counts must be positive")
    if args.source_split not in args.source.name.casefold():
        raise ValueError("challenge source filename must match --source-split")
    with args.vocabulary.open(encoding="utf-8") as handle:
        frequencies = json.load(handle)["frequencies"]
    inference = _load_yaml(args.inference_config)
    ranking = _load_yaml(args.ranking_config)
    candidates = ranking["candidates"]
    pipeline = SpellingCorrectionPipeline.from_artifacts(
        detector_checkpoint=args.detector,
        vocabulary_artifact=args.vocabulary,
        trigram_artifact=args.trigram,
        **inference,
        **ranking["ranker"],
        candidate_distance=candidates["distance"],
        short_token_max_length=candidates["short_token_max_length"],
        short_token_max_distance=candidates["short_token_max_distance"],
        long_token_max_distance=candidates["long_token_max_distance"],
    )
    source = read_jsonl(args.source)
    metrics = {}
    for operation in args.operations:
        rows = _challenge_rows(
            source,
            frequencies,
            operation,
            count=args.per_operation,
            min_frequency=args.min_frequency,
            seed=args.seed + OPERATIONS.index(operation) * 1009,
        )
        metrics[operation] = _audit_group(pipeline, rows)
        write_json(args.output, {
            "split": args.source_split,
            "seed": args.seed,
            "per_operation": args.per_operation,
            "min_train_frequency": args.min_frequency,
            "metrics": metrics,
            "in_progress": True,
        })
        print(f"{operation}: {metrics[operation].get('correct', 0)}/{len(rows)}", flush=True)
    rng = random.Random(args.seed + 999_999)
    controls = rng.sample(source, min(args.clean_controls, len(source)))
    clean_changes = sum(
        sum(a != b for a, b in zip(
            pipeline.correct_tokens(row["clean_tokens"]).corrected_tokens,
            row["clean_tokens"],
            strict=True,
        ))
        for row in controls
    )
    report = {
        "split": args.source_split,
        "seed": args.seed,
        "per_operation": args.per_operation,
        "min_train_frequency": args.min_frequency,
        "metrics": metrics,
        "clean_controls": {
            "sentences": len(controls),
            "wrong_changes": clean_changes,
        },
    }
    write_json(args.output, report)
    print(f"Clean controls: {clean_changes} wrong changes; report: {args.output}")


if __name__ == "__main__":
    main()
