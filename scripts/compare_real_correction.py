"""Compare baseline and adapted correction on identical validation sentences."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from src.data.io import read_jsonl, write_json
from src.evaluation.end_to_end import evaluate_end_to_end
from src.models.bilstm_detector import BiLSTMDetector, BiLSTMDetectorConfig
from src.inference import SpellingCorrectionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--real-validation", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-rescue", action="store_true")
    parser.add_argument("--rare-margin-grid", default="2.0")
    args = parser.parse_args()
    base = "viwiki-20261101-expanded-2000"
    pipeline = SpellingCorrectionPipeline.from_artifacts(
        detector_checkpoint=args.root / f"artifacts/{base}-detector.pt",
        vocabulary_artifact=args.root / f"data/processed/{base}/vocabulary.json",
        trigram_artifact=args.root / f"artifacts/{base}-trigram.json",
        detector_threshold=0.5,
        minimum_rank_margin=1.0,
        diacritic_rank_margin=0.5,
        title_case_diacritic_rank_margin=0.3,
        keep_original_bonus=0.75,
        candidate_pool_size=5,
        top_k_suggestions=3,
        frequency_weight=0.0,
    )
    original_detector = pipeline.detector
    checkpoint = torch.load(args.adapted, map_location="cpu", weights_only=False)
    adapted_detector = BiLSTMDetector(BiLSTMDetectorConfig(**checkpoint["model_config"]))
    adapted_detector.load_state_dict(checkpoint["model_state_dict"])
    adapted_detector.eval()
    comparisons: list[dict] = []
    for corpus, path in (
        ("vsec", args.real_validation),
        ("wiki", args.root / f"data/processed/{base}/validation.jsonl"),
    ):
        records = read_jsonl(path)
        sample = random.Random(args.seed).sample(records, args.sample_size)
        margins = [float(value) for value in args.rare_margin_grid.split(",")]
        variants = (
            [("adapted", adapted_detector, 0.9, None)]
            + [(f"adapted_rescue_{margin:g}", adapted_detector, 0.9, margin)
               for margin in margins]
            if args.compare_rescue
            else [("base", original_detector, 0.5, None),
                  ("adapted", adapted_detector, 0.9, None)]
        )
        for name, detector, threshold, rare_margin in variants:
            pipeline.detector = detector
            pipeline.detector_threshold = threshold
            pipeline.rare_token_recheck_confidence = (
                0.25 if rare_margin is not None else None
            )
            pipeline.rare_token_max_frequency = 10
            pipeline.rare_token_rank_margin = rare_margin or 2.0
            pipeline.rare_candidate_min_frequency = 20
            metrics = evaluate_end_to_end(pipeline, sample)
            result = {"corpus": corpus, "model": name,
                      "threshold": threshold, "metrics": metrics}
            comparisons.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.output:
        write_json(args.output, {"seed": args.seed,
                                 "sample_size_per_corpus": args.sample_size,
                                 "comparisons": comparisons})


if __name__ == "__main__":
    main()
