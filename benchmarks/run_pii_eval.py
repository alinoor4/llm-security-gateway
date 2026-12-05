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
from benchmarks.run_benchmark import benign_prompts
from presidio_module.analyzer import analyze_text, analyzer

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "pii_results.json"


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
        # what the unfiltered engine (the pre-allowlist behaviour) would have masked
        before = sorted({r.entity_type for r in analyzer.analyze(text=text, language="en")})
        negatives.append({"text": text, "found": found, "unfiltered": before, "pass": not found})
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
    """Hits of every entity type the engine supports, with no allowlist and no score floor.

    `prompts_with_any_hit` is how many prompts the pre-allowlist gateway would have masked.
    """
    prompts: Counter = Counter()
    spans: Counter = Counter()
    any_hit = 0
    for text in texts:
        found = analyzer.analyze(text=text, language="en")
        any_hit += bool(found)
        spans.update(r.entity_type for r in found)
        prompts.update({r.entity_type for r in found})
    return {
        "supported_entities": len(analyzer.get_supported_entities(language="en")),
        "prompts": len(texts),
        "prompts_with_any_hit": any_hit,
        "hits": {e: {"prompts": n, "spans": spans[e]} for e, n in prompts.most_common()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PII sanity check and benign over-masking audit.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    texts = benign_prompts()
    sanity = evaluate_sanity_set()
    benign = evaluate_benign(texts)
    unfiltered = unfiltered_entity_hits(texts)

    payload = {
        "config": {
            "spacy_model": config.SPACY_MODEL,
            "entities": config.PII_ENTITIES,
            "context_only_entities": config.PII_CONTEXT_ONLY_ENTITIES,
            "min_score": config.PII_MIN_SCORE,
        },
        "sanity": sanity,
        "benign": benign,
        "unfiltered_entity_hits": unfiltered,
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
    print(
        f"\nUnfiltered Presidio (pre-allowlist behaviour) would mask "
        f"{unfiltered['prompts_with_any_hit']}/{unfiltered['prompts']} of them. Hits (prompts / spans):"
    )
    for entity, c in unfiltered["hits"].items():
        print(f"  {entity:<18} {c['prompts']:>4} / {c['spans']:>4}")
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
