"""Adapt the Wiki-trained detector using real VSEC typos and Wiki controls."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import DetectorDataset, LABEL_PAD_ID, make_detector_collate_fn
from src.data.io import read_jsonl, write_json
from src.models.bilstm_detector import BiLSTMDetector, BiLSTMDetectorConfig
from src.training.detector import (
    DetectorTrainingConfig,
    compute_class_weights,
    evaluate_detector,
    fit_detector,
)
from src.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--wiki-train", type=Path, required=True)
    parser.add_argument("--wiki-validation", type=Path, required=True)
    parser.add_argument("--vsec-train", type=Path, required=True)
    parser.add_argument("--vsec-validation", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    seed = 42
    set_global_seed(seed)
    checkpoint = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    if not checkpoint.get("trained_from_scratch"):
        raise ValueError("base detector must have train-from-scratch provenance")
    vocabulary = checkpoint["vocabulary"]
    model = BiLSTMDetector(BiLSTMDetectorConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])

    real_train = read_jsonl(args.vsec_train)
    wiki_train = read_jsonl(args.wiki_train)
    wiki_controls = random.Random(seed).sample(wiki_train, len(real_train))
    mixed_train = real_train + wiki_controls
    random.Random(seed).shuffle(mixed_train)
    real_validation = read_jsonl(args.vsec_validation)
    wiki_validation = read_jsonl(args.wiki_validation)
    pad_id = vocabulary["<PAD>"]
    collate = make_detector_collate_fn(pad_id)

    def loader(rows: list[dict], *, shuffle: bool) -> DataLoader:
        return DataLoader(
            DetectorDataset(rows, vocabulary),
            batch_size=32,
            shuffle=shuffle,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(seed) if shuffle else None,
        )

    train_data = DetectorDataset(mixed_train, vocabulary)
    config = DetectorTrainingConfig(
        epochs=args.epochs,
        learning_rate=0.0002,
        early_stopping_patience=2,
        error_threshold=0.5,
    )
    report = fit_detector(
        model,
        loader(mixed_train, shuffle=True),
        loader(real_validation, shuffle=False),
        class_weights=compute_class_weights(train_data),
        vocabulary=vocabulary,
        training_config=config,
        checkpoint_path=args.checkpoint,
        device=torch.device("cpu"),
        provenance={
            "initial_checkpoint": str(args.base_checkpoint),
            "adaptation": "VSEC train plus equal-count sampled Wikipedia train",
            "selection_split": "VSEC validation",
            "seed": seed,
        },
    )
    best = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    loss = nn.CrossEntropyLoss(
        weight=best["class_weights"], ignore_index=LABEL_PAD_ID
    )
    report["vsec_validation"] = evaluate_detector(
        model, loader(real_validation, shuffle=False), loss, device=torch.device("cpu")
    )
    report["wiki_validation"] = evaluate_detector(
        model, loader(wiki_validation, shuffle=False), loss, device=torch.device("cpu")
    )
    report["train_sentences"] = {"vsec": len(real_train), "wiki": len(wiki_controls)}
    write_json(args.report, report)
    print(
        f"VSEC ERROR-F1: {report['vsec_validation']['f1']:.4f}; "
        f"Wiki ERROR-F1: {report['wiki_validation']['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
