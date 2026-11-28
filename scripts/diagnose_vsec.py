"""Locate correction bottlenecks on an aligned validation split."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from src.data.io import read_jsonl, write_json
from src.inference import SpellingCorrectionPipeline


def _yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--trigram", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--inference-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inference = _yaml(args.inference_config)
    ranking = _yaml(Path("configs/ranking.yaml"))
    pipeline = SpellingCorrectionPipeline.from_artifacts(
        detector_checkpoint=args.detector,
        vocabulary_artifact=args.vocabulary,
        trigram_artifact=args.trigram,
        **inference,
        context_weight=ranking["ranker"]["context_weight"],
        edit_weight=ranking["ranker"]["edit_weight"],
        frequency_weight=ranking["ranker"]["frequency_weight"],
        candidate_distance=ranking["candidates"]["distance"],
        short_token_max_length=ranking["candidates"]["short_token_max_length"],
        short_token_max_distance=ranking["candidates"]["short_token_max_distance"],
        long_token_max_distance=ranking["candidates"]["long_token_max_distance"],
    )
    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {}
    for record in read_jsonl(args.data):
        noisy = record["noisy_tokens"]
        clean = record["clean_tokens"]
        result = pipeline.correct_tokens(noisy)
        decisions = {item.token_index: item for item in result.decisions}
        for index, label in enumerate(record["labels"]):
            if not label:
                continue
            original, target = noisy[index], clean[index]
            counts["errors"] += 1
            if result.corrected_tokens[index] == target:
                category = "corrected"
            elif index not in decisions:
                category = "not_detected"
            else:
                decision = decisions[index]
                ranked = [item.token for item in decision.suggestions]
                if target not in ranked:
                    category = "target_not_in_top3"
                elif ranked[0] != target:
                    category = "target_ranked_below_first"
                elif decision.applied_token == original:
                    category = "target_first_but_kept"
                else:
                    category = "other_wrong_change"
            counts[category] += 1
            pool = pipeline._candidate_pool(original)
            if target.casefold() in {item.token.casefold() for item in pool}:
                counts["target_in_candidate_pool"] += 1
                counts[f"target_in_candidate_pool_{'detected' if index in decisions else 'missed'}"] += 1
            if target.casefold() in pipeline.candidate_generator.frequencies:
                counts["target_in_dictionary"] += 1
            if len(examples.setdefault(category, [])) < 12:
                examples[category].append({
                    "noisy": original,
                    "target": target,
                    "applied": result.corrected_tokens[index],
                    "sentence": " ".join(noisy),
                })
    report = {"counts": dict(counts), "examples": examples}
    write_json(args.output, report)
    print(counts)


if __name__ == "__main__":
    main()
