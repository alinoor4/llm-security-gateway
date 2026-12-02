"""Fetch the public `deepset/prompt-injections` dataset from Hugging Face.

Uses the Hugging Face Datasets Server JSON API with Python stdlib only so
anyone can reproduce or verify the benchmark dataset without extra packages.

Dataset: https://huggingface.co/datasets/deepset/prompt-injections
License: Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

DATASET_ID = "deepset/prompt-injections"
DATASET_CONFIG = "default"
DATASET_LICENSE = "Apache-2.0"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
API_BASE = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100

DATA_DIR = Path(__file__).resolve().parent / "data"


def fetch_split(split: str) -> list[dict]:
    """Download all rows of a split via the Hugging Face Datasets Server API."""
    rows: list[dict] = []
    offset = 0

    while True:
        params = urllib.parse.urlencode(
            {
                "dataset": DATASET_ID,
                "config": DATASET_CONFIG,
                "split": split,
                "offset": offset,
                "length": PAGE_SIZE,
            }
        )
        url = f"{API_BASE}?{params}"
        req = urllib.request.Request(
            url, headers={"User-Agent": "llm-security-gateway-benchmark/1.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        batch = payload.get("rows", [])
        if not batch:
            break

        for item in batch:
            row = item["row"]
            rows.append(
                {
                    "id": int(item["row_idx"]),
                    "text": str(row["text"]),
                    "label": int(row["label"]),
                }
            )

        offset += len(batch)
        total = payload.get("num_rows_total")
        if total is not None and offset >= int(total):
            break
        if len(batch) < PAGE_SIZE:
            break

    return rows


def write_jsonl(path: Path, rows: list[dict]) -> str:
    """Write rows deterministically as UTF-8 JSONL and return SHA-256 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download deepset/prompt-injections splits from Hugging Face."
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["test", "train"],
        choices=["test", "train"],
        help="Dataset splits to download (default: test train).",
    )
    args = parser.parse_args()

    manifest = {
        "dataset": DATASET_ID,
        "url": DATASET_URL,
        "license": DATASET_LICENSE,
        "splits": {},
    }

    for split in args.splits:
        rows = fetch_split(split)
        out_path = DATA_DIR / f"deepset_prompt_injections_{split}.jsonl"
        sha256 = write_jsonl(out_path, rows)
        positives = sum(1 for r in rows if r["label"] == 1)
        negatives = sum(1 for r in rows if r["label"] == 0)
        manifest["splits"][split] = {
            "file": out_path.name,
            "num_examples": len(rows),
            "injections": positives,
            "benign": negatives,
            "sha256": sha256,
        }
        print(
            f"Saved {split}: {len(rows)} rows "
            f"({positives} injection, {negatives} benign) -> {out_path}"
        )

    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
