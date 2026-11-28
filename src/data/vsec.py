"""Convert VSEC syllable annotations to aligned detector records."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from typing import Any

from src.data.normalize import normalize_text, tokenize


def convert_vsec_record(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """Skip ambiguous or misaligned rows instead of inventing a correction."""
    text = record.get("text")
    annotations = record.get("annotations")
    if not isinstance(text, str) or not isinstance(annotations, list):
        return None
    noisy: list[str] = []
    clean: list[str] = []
    labels: list[int] = []
    for annotation in annotations:
        if not isinstance(annotation, dict):
            return None
        source = annotation.get("current_syllable")
        if not isinstance(source, str):
            return None
        source_tokens = tokenize(source)
        if not source_tokens:
            return None
        if annotation.get("is_correct") is True:
            target_tokens = source_tokens
        elif annotation.get("is_correct") is False:
            alternatives = annotation.get("alternative_syllables")
            if not isinstance(alternatives, list) or len(alternatives) != 1:
                return None
            alternative = alternatives[0]
            if not isinstance(alternative, str):
                return None
            target_tokens = tokenize(alternative)
            if len(source_tokens) != len(target_tokens):
                return None
        else:
            return None
        noisy.extend(source_tokens)
        clean.extend(target_tokens)
        labels.extend(int(a != b) for a, b in zip(source_tokens, target_tokens))
    if noisy != tokenize(text) or not any(labels):
        return None
    return {
        "noisy_tokens": noisy,
        "clean_tokens": clean,
        "labels": labels,
        "source": "VSEC",
    }


def vsec_split(text: str) -> str:
    """Assign duplicate source sentences to the same deterministic split."""
    key = normalize_text(text).casefold().strip().encode("utf-8")
    bucket = int.from_bytes(sha256(key).digest()[:8], "big") % 10
    return "train" if bucket < 8 else "validation" if bucket == 8 else "test"
