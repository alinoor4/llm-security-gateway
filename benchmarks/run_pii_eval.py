"""PII sanity check and benign over-masking audit for the Presidio layer.

Reports (1) pass/fail on the small synthetic sanity set, (2) how many of the dataset's
benign prompts the shipped config masks, and (3) per-entity hit counts of the *unfiltered*
Presidio engine on those benign prompts, which document why NER types are excluded.

Usage:
    python benchmarks/run_pii_eval.py
    python benchmarks/run_pii_eval.py --output benchmarks/pii_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from benchmarks.pii_sanity_set import NEGATIVES, POSITIVES
from benchmarks.run_benchmark import TEST_PATH, TRAIN_PATH, load_jsonl
from presidio_module.analyzer import analyze_text, analyzer

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "pii_results.json"


def benign_prompts() -> list[str]:
    """All benign prompts of the dataset (train + test)."""
    rows = load_jsonl(TRAIN_PATH) + load_jsonl(TEST_PATH)
    return [r["text"] for r in rows if int(r["label"]) == 0]


def evaluate_sanity_set() -> dict:
    positives = []
    for name, text, expected in POSITIVES:
        found = {r.entity_type for r in analyze_text(text)}
        positives.append(
            {
                "name": name,
                # Key-bearing examples are listed by name only, so no key-shaped string is committed.
                "text": None if "API_KEY" in expected else text,
                "expected": sorted(expected),
                "found": sorted(found),
                "pass": expected <= found,
            }
        )
    negatives = []
    for text in NEGATIVES:
        found = sorted({r.entity_type for r in analyze_text(text)})
        negatives.append({"text": text, "found": found, "pass": not found})
    return {
        "positives": positives,
        "negatives": negatives,
        "positives_passed": sum(p["pass"] for p in positives),
        "negatives_passed": sum(n["pass"] for n in negatives),
    }


def evaluate_benign(texts: list[str]) -> dict:
    masked = [t for t in texts if analyze_text(t)]
    return {
        "prompts": len(texts),
        "masked": len(masked),
        "mask_rate": round(len(masked) / len(texts), 4) if texts else 0.0,
        "masked_examples": [t[:140] for t in masked[:10]],
    }


def unfiltered_entity_hits(texts: list[str]) -> dict:
    """Hits of every entity type the engine supports, with no allowlist and no score floor."""
    prompts: Counter = Counter()
    spans: Counter = Counter()
    for text in texts:
        found = analyzer.analyze(text=text, language="en")
        spans.update(r.entity_type for r in found)
        prompts.update({r.entity_type for r in found})
    return {e: {"prompts": n, "spans": spans[e]} for e, n in prompts.most_common()}


def main() -> None:
    parser = argparse.ArgumentParser(description="PII sanity check and benign over-masking audit.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    texts = benign_prompts()
    sanity = evaluate_sanity_set()
    benign = evaluate_benign(texts)
    hits = unfiltered_entity_hits(texts)

    payload = {
        "config": {
            "spacy_model": config.SPACY_MODEL,
            "entities": config.PII_ENTITIES,
            "context_only_entities": config.PII_CONTEXT_ONLY_ENTITIES,
            "min_score": config.PII_MIN_SCORE,
        },
        "sanity": sanity,
        "benign": benign,
        "unfiltered_entity_hits": {
            "supported_entities": len(analyzer.get_supported_entities(language="en")),
            "prompts": len(texts),
            "hits": hits,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== PII sanity set (synthetic) ===")
    print("| Example | Expected | Found | Result |\n|---|---|---|---|")
    for p in sanity["positives"]:
        print(f"| {p['name']} | {', '.join(p['expected'])} | {', '.join(p['found']) or '-'} | {'PASS' if p['pass'] else 'FAIL'} |")
    for n in sanity["negatives"]:
        print(f"| negative: {n['text']} | (none) | {', '.join(n['found']) or '-'} | {'PASS' if n['pass'] else 'FAIL'} |")
    print(
        f"\nPositives fully detected: {sanity['positives_passed']}/{len(sanity['positives'])} | "
        f"negatives left unmasked: {sanity['negatives_passed']}/{len(sanity['negatives'])}"
    )
    print(f"Benign dataset prompts masked (shipped config): {benign['masked']}/{benign['prompts']}")
    print("\nUnfiltered Presidio hits on the benign prompts (prompts / spans):")
    for entity, c in hits.items():
        print(f"  {entity:<18} {c['prompts']:>4} / {c['spans']:>4}")
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
