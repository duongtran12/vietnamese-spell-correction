"""Measure candidate recall on reproducible typing errors from validation words."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from src.correction.candidates import CandidateGenerator
from src.correction.typing_patterns import diacritic_skeleton, telex_keys
from src.data.io import read_jsonl, write_json


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Validation JSONL only")
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-type", type=int, default=50)
    parser.add_argument("--seed", type=int, default=73)
    return parser.parse_args()


def _repeat_last_character(token: str) -> str:
    return token + token[-1] * 4


def _late_w(key: str) -> str | None:
    tone = key[-1] if key and key[-1] in "sfrxj" else ""
    stem = key[:-1] if tone else key
    if "w" not in stem:
        return None
    return stem.replace("w", "", 1) + "ww" + tone


def main() -> None:
    args = _parse_args()
    with args.vocabulary.open(encoding="utf-8") as handle:
        frequencies = json.load(handle)["frequencies"]
    words = {
        token.casefold()
        for record in read_jsonl(args.data)
        for token in record["clean_tokens"]
        if token.isalpha() and 3 <= len(token) <= 12 and frequencies.get(token.casefold(), 0) >= 20
    }
    rng = random.Random(args.seed)
    word_list = sorted(words)
    rng.shuffle(word_list)
    samples: dict[str, list[tuple[str, str]]] = {
        "repeat": [],
        "telex": [],
        "late_w": [],
        "repeat_without_diacritics": [],
    }
    for clean in word_list:
        repeated = _repeat_last_character(clean)
        if len(samples["repeat"]) < args.per_type and repeated not in frequencies:
            samples["repeat"].append((repeated, clean))
        raw_keys = sorted(key for key in telex_keys(clean) if key != clean and key.isascii())
        if raw_keys and len(samples["telex"]) < args.per_type:
            raw = raw_keys[0]
            if raw not in frequencies:
                samples["telex"].append((raw, clean))
        if len(samples["late_w"]) < args.per_type:
            for key in raw_keys:
                late = _late_w(key)
                if late and late not in frequencies:
                    samples["late_w"].append((late, clean))
                    break
        plain = diacritic_skeleton(clean)
        repeated_plain = _repeat_last_character(plain)
        if (
            plain != clean
            and plain.isascii()
            and repeated_plain not in frequencies
            and len(samples["repeat_without_diacritics"]) < args.per_type
        ):
            samples["repeat_without_diacritics"].append((repeated_plain, clean))
        if all(len(group) >= args.per_type for group in samples.values()):
            break

    baseline = CandidateGenerator(frequencies)
    upgraded = CandidateGenerator(frequencies, enable_typing_patterns=True)
    metrics = {}
    for error_type, pairs in samples.items():
        baseline_hits = sum(
            clean in {candidate.token for candidate in baseline.generate(noisy, top_k=20)}
            for noisy, clean in pairs
        )
        upgraded_hits = sum(
            clean in {candidate.token for candidate in upgraded.generate(noisy, top_k=20)}
            for noisy, clean in pairs
        )
        metrics[error_type] = {
            "cases": len(pairs),
            "baseline_top20_hits": baseline_hits,
            "upgraded_top20_hits": upgraded_hits,
        }
    write_json(args.output, {"seed": args.seed, "split": "validation", "metrics": metrics})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
