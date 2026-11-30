"""Add reproducible typing errors to training records without touching held-out splits."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from src.data.io import read_jsonl, write_json, write_jsonl
from src.data.noise import corrupt_token


OPERATIONS = ("repeat", "telex", "late_w", "plain_repeat")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-train", type=Path, required=True)
    parser.add_argument("--clean-train", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-augmented", type=int, default=4000)
    parser.add_argument("--min-frequency", type=int, default=20)
    parser.add_argument("--seed", type=int, default=73)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if "train" not in args.base_train.name.casefold() or "train" not in args.clean_train.name.casefold():
        raise ValueError("both inputs must be training splits")
    if args.max_augmented < len(OPERATIONS):
        raise ValueError("max-augmented must cover every operation")
    with args.vocabulary.open(encoding="utf-8") as handle:
        frequencies = json.load(handle)["frequencies"]
    base = read_jsonl(args.base_train)
    clean_source = read_jsonl(args.clean_train)
    augmented = []
    counts: Counter[str] = Counter()
    for operation_index, operation in enumerate(OPERATIONS):
        quota = args.max_augmented // len(OPERATIONS)
        if operation_index < args.max_augmented % len(OPERATIONS):
            quota += 1
        rng = random.Random(args.seed + operation_index * 1009)
        order = list(range(len(clean_source)))
        rng.shuffle(order)
        for row_index in order:
            clean_tokens = list(clean_source[row_index]["clean_tokens"])
            positions = [
                index for index, token in enumerate(clean_tokens)
                if token.isalpha() and 3 <= len(token) <= 12
                and frequencies.get(token.casefold(), 0) >= args.min_frequency
            ]
            rng.shuffle(positions)
            for position in positions:
                noisy_word = corrupt_token(clean_tokens[position], operation, rng)
                if noisy_word is None or noisy_word == clean_tokens[position]:
                    continue
                noisy_tokens = clean_tokens.copy()
                noisy_tokens[position] = noisy_word
                labels = [int(index == position) for index in range(len(clean_tokens))]
                augmented.append({
                    "source": "synthetic_wiki_train",
                    "clean_tokens": clean_tokens,
                    "noisy_tokens": noisy_tokens,
                    "labels": labels,
                    "noise_events": [{
                        "token_index": position,
                        "clean_token": clean_tokens[position],
                        "noisy_token": noisy_word,
                        "operation": operation,
                    }],
                })
                counts[operation] += 1
                break
            if counts[operation] >= quota:
                break
        if counts[operation] < quota:
            raise ValueError(f"insufficient train examples for {operation}")
    write_jsonl(args.output, [*base, *augmented])
    report = {
        "seed": args.seed,
        "fit_split": "train",
        "base_records": len(base),
        "augmented_records": len(augmented),
        "operations": dict(sorted(counts.items())),
        "vocabulary_file": args.vocabulary.name,
    }
    write_json(args.report, report)
    print(f"Wrote {len(base)} base + {len(augmented)} augmented train records")


if __name__ == "__main__":
    main()
