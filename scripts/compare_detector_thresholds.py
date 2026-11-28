"""Compare detector F1 across thresholds without touching a held-out test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import DetectorDataset, LABEL_PAD_ID, make_detector_collate_fn
from src.data.io import read_jsonl, write_json
from src.models.bilstm_detector import BiLSTMDetector, BiLSTMDetectorConfig
from src.training.detector import evaluate_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = BiLSTMDetector(BiLSTMDetectorConfig(**saved["model_config"]))
    model.load_state_dict(saved["model_state_dict"])
    vocabulary = saved["vocabulary"]
    loader = DataLoader(
        DetectorDataset(read_jsonl(args.data), vocabulary),
        batch_size=64,
        collate_fn=make_detector_collate_fn(vocabulary["<PAD>"]),
    )
    loss = nn.CrossEntropyLoss(
        weight=saved["class_weights"], ignore_index=LABEL_PAD_ID
    )
    comparisons: list[dict] = []
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        metrics = evaluate_detector(
            model, loader, loss, device=torch.device("cpu"), error_threshold=threshold
        )
        result = {"threshold": threshold, "f1": metrics["f1"],
                  "precision": metrics["precision"], "recall": metrics["recall"]}
        comparisons.append(result)
        print(json.dumps(result), flush=True)
    if args.output:
        write_json(args.output, {"checkpoint": args.checkpoint.name,
                                 "data": args.data.name,
                                 "comparisons": comparisons})


if __name__ == "__main__":
    main()
