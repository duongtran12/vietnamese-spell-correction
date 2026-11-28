"""Prepare a local VSEC copy; never redistribute the source dataset."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from src.data.io import read_jsonl, write_json, write_jsonl
from src.data.vsec import convert_vsec_record, vsec_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/VSEC.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/vsec"))
    args = parser.parse_args()
    splits: dict[str, list[dict]] = {name: [] for name in ("train", "validation", "test")}
    stats = Counter()
    for row in read_jsonl(args.input):
        stats["input_rows"] += 1
        converted = convert_vsec_record(row)
        if converted is None:
            stats["skipped_rows"] += 1
            continue
        split = vsec_split(str(row["text"]))
        splits[split].append(converted)
        stats[f"{split}_sentences"] += 1
        stats[f"{split}_errors"] += sum(converted["labels"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(args.output_dir / f"{name}.jsonl", rows)
    write_json(args.output_dir / "statistics.json", dict(stats))
    print(dict(stats))


if __name__ == "__main__":
    main()
