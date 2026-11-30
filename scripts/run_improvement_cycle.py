"""Regenerate train errors, retrain, audit, and promote only a better checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from src.data.io import write_json


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-augmented", type=int, default=4000)
    parser.add_argument("--per-operation", type=int, default=12)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    return parser.parse_args()


def _run(*arguments: str) -> None:
    subprocess.run(
        [sys.executable, "-m", *arguments],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )


def _read_report(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def should_promote(candidate_vsec: dict, candidate_wiki: dict, baseline_vsec: dict, baseline_wiki: dict) -> bool:
    """Require a VSEC gain, limited Wiki loss, and stable false corrections."""
    return (
        candidate_vsec["correction"]["f1"] > baseline_vsec["correction"]["f1"]
        and candidate_wiki["correction"]["f1"] >= baseline_wiki["correction"]["f1"] - 0.02
        and candidate_vsec["false_correction_rate"] <= baseline_vsec["false_correction_rate"] + 0.001
    )


def main() -> None:
    args = _args()
    root = Path(__file__).resolve().parents[1]
    wiki = root / "data/processed/viwiki-20261101-expanded-2000"
    vsec = root / "data/processed/vsec"
    vocabulary = wiki / "vocabulary.json"
    trigram = root / "artifacts/viwiki-vsec-mixed-trigram.json"
    augmented = root / "data/processed/typing-augmented-train.jsonl"
    candidate = root / "artifacts/viwiki-vsec-typing-candidate-detector.pt"
    promoted = root / "artifacts/viwiki-vsec-typing-augmented-detector.pt"
    vsec_report = root / "reports/auto-typo-cycle-vsec.json"
    wiki_report = root / "reports/auto-typo-cycle-wiki.json"
    audit_report = root / "reports/auto-typo-cycle-audit.json"
    baseline_vsec_report = root / "reports/auto-typo-vsec-final-validation.json"
    baseline_wiki_report = root / "reports/auto-typo-wiki-final-validation-sample.json"
    required = (wiki / "train.jsonl", wiki / "validation.jsonl", vsec / "train.jsonl", vsec / "validation.jsonl", vocabulary, trigram, baseline_vsec_report, baseline_wiki_report)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required local data or artifact missing: " + ", ".join(missing))

    _run(
        "scripts.build_typing_train", "--base-train", str(vsec / "train.jsonl"),
        "--clean-train", str(wiki / "train.jsonl"), "--vocabulary", str(vocabulary),
        "--output", str(augmented), "--report", str(root / "reports/typing-augmented-train.json"),
        "--max-augmented", str(args.max_augmented), "--seed", str(args.seed),
    )
    _run(
        "scripts.train_detector", "--train", str(augmented),
        "--validation", str(vsec / "validation.jsonl"), "--vocabulary", str(vocabulary),
        "--config", "configs/detector_typing_augmented.yaml", "--checkpoint", str(candidate),
        "--report", str(root / "reports/auto-typo-cycle-training.json"), "--device", args.device,
    )
    for data, output, extra in (
        (vsec / "validation.jsonl", vsec_report, ()),
        (wiki / "validation.jsonl", wiki_report, ("--sample-size", "200", "--seed", "73")),
    ):
        _run(
            "scripts.evaluate_end_to_end", "--detector", str(candidate),
            "--vocabulary", str(vocabulary), "--trigram", str(trigram),
            "--data", str(data), "--inference-config", "configs/inference_vsec_adapted.yaml",
            "--output", str(output), *extra,
        )
    _run(
        "scripts.auto_typo_audit", "--validation", str(wiki / "validation.jsonl"),
        "--detector", str(candidate), "--vocabulary", str(vocabulary),
        "--trigram", str(trigram), "--per-operation", str(args.per_operation),
        "--seed", str(args.seed), "--output", str(audit_report),
    )
    candidate_vsec = _read_report(vsec_report)
    candidate_wiki = _read_report(wiki_report)
    baseline_vsec = _read_report(baseline_vsec_report)
    baseline_wiki = _read_report(baseline_wiki_report)
    promote = should_promote(candidate_vsec, candidate_wiki, baseline_vsec, baseline_wiki)
    if promote:
        if promoted.exists():
            shutil.copy2(promoted, promoted.with_suffix(".previous.pt"))
        shutil.copy2(candidate, promoted)
        shutil.copy2(vsec_report, baseline_vsec_report)
        shutil.copy2(wiki_report, baseline_wiki_report)
    summary = {
        "promoted": promote,
        "candidate_vsec_f1": candidate_vsec["correction"]["f1"],
        "baseline_vsec_f1": baseline_vsec["correction"]["f1"],
        "candidate_wiki_f1": candidate_wiki["correction"]["f1"],
        "baseline_wiki_f1": baseline_wiki["correction"]["f1"],
        "candidate_false_correction_rate": candidate_vsec["false_correction_rate"],
        "baseline_false_correction_rate": baseline_vsec["false_correction_rate"],
        "audit": str(audit_report),
    }
    write_json(root / "reports/auto-typo-cycle-summary.json", summary)
    print("Promoted new checkpoint" if promote else "Kept existing checkpoint")


if __name__ == "__main__":
    main()
