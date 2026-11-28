"""Compare warm per-sentence latency for different candidate pool sizes."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import yaml

from src.data.io import read_jsonl, write_json
from src.inference import SpellingCorrectionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--trigram", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--inference-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    args = parser.parse_args()
    with args.inference_config.open(encoding="utf-8") as handle:
        inference = yaml.safe_load(handle)
    ranking = yaml.safe_load(Path("configs/ranking.yaml").read_text(encoding="utf-8"))
    pipeline = SpellingCorrectionPipeline.from_artifacts(
        detector_checkpoint=args.detector,
        vocabulary_artifact=args.vocabulary,
        trigram_artifact=args.trigram,
        **inference,
        **ranking["ranker"],
    )
    records = random.Random(73).sample(read_jsonl(args.data), args.sample_size)
    results = {}
    for pool_size in (5, 20):
        pipeline.candidate_pool_size = pool_size
        times = []
        for record in records:
            start = perf_counter()
            pipeline.correct_tokens(record["noisy_tokens"])
            times.append((perf_counter() - start) * 1000)
        results[str(pool_size)] = {
            "median_ms": median(times),
            "mean_ms": sum(times) / len(times),
            "total_seconds": sum(times) / 1000,
        }
    write_json(args.output, {"sentences": len(records), "results": results})
    print(results)


if __name__ == "__main__":
    main()
