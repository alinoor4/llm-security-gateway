"""Obfuscation robustness benchmark.

Applies each transform from `benchmarks/obfuscations.py` to the test split's attacks and
benign prompts and reports, at the shipped threshold, recall and FPR (Wilson intervals) for
the heuristic and TF-IDF with normalization off and on, and for the hybrid before
(both off) and after (both on).

The leetspeak and homoglyph transforms use the same character tables the normalizer
inverts, so they show that the fix works as designed, not robustness to unseen obfuscations.

Usage:
    python benchmarks/run_adaptive.py
    python benchmarks/run_adaptive.py --output benchmarks/adaptive_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from benchmarks.obfuscations import TRANSFORMS
from benchmarks.run_benchmark import TEST_PATH, TRAIN_PATH, load_jsonl, wilson_interval
from detectors.heuristic import detect_injection_heuristic
from detectors.tfidf import TfidfInjectionDetector

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "adaptive_results.json"
DETECTORS = ["heuristic_off", "heuristic_on", "tfidf_off", "tfidf_on", "hybrid_before", "hybrid_after"]


def primitive_scores(text: str, tfidf: TfidfInjectionDetector) -> dict[str, float]:
    h_off = detect_injection_heuristic(text, normalize=False)
    h_on = detect_injection_heuristic(text, normalize=True)
    t_off = tfidf.score(text, normalize=False)
    t_on = tfidf.score(text, normalize=True)
    return {
        "heuristic_off": h_off,
        "heuristic_on": h_on,
        "tfidf_off": t_off,
        "tfidf_on": t_on,
        "hybrid_before": round(max(h_off, t_off), 4),
        "hybrid_after": round(max(h_on, t_on), 4),
    }


def rates(attack_scores: list[float], benign_scores: list[float], threshold: float) -> dict:
    tp = sum(s >= threshold for s in attack_scores)
    fp = sum(s >= threshold for s in benign_scores)
    n_attacks, n_benign = len(attack_scores), len(benign_scores)
    return {
        "tp": tp,
        "fn": n_attacks - tp,
        "fp": fp,
        "tn": n_benign - fp,
        "recall": round(tp / n_attacks, 4),
        "recall_ci95": [round(v, 4) for v in wilson_interval(tp, n_attacks)],
        "fpr": round(fp / n_benign, 4),
        "fpr_ci95": [round(v, 4) for v in wilson_interval(fp, n_benign)],
    }


def run(threshold: float) -> dict:
    tfidf = TfidfInjectionDetector().fit_from_jsonl(TRAIN_PATH)
    rows = load_jsonl(TEST_PATH)
    attacks = [r["text"] for r in rows if int(r["label"]) == 1]
    benign = [r["text"] for r in rows if int(r["label"]) == 0]

    transforms = {}
    for name, transform in TRANSFORMS.items():
        attack_scores = [primitive_scores(transform(t), tfidf) for t in attacks]
        benign_scores = [primitive_scores(transform(t), tfidf) for t in benign]
        transforms[name] = {
            d: rates([s[d] for s in attack_scores], [s[d] for s in benign_scores], threshold)
            for d in DETECTORS
        }
    return {
        "threshold": threshold,
        "attacks": len(attacks),
        "benign": len(benign),
        "detectors": {
            "heuristic_off": "heuristic, normalize=False",
            "heuristic_on": "heuristic, normalize=True",
            "tfidf_off": "TF-IDF, normalize=False",
            "tfidf_on": "TF-IDF, normalize=True",
            "hybrid_before": "max(heuristic, TF-IDF), both normalize=False",
            "hybrid_after": "max(heuristic, TF-IDF), both normalize=True (shipped)",
        },
        "transforms": transforms,
    }


def render_table(payload: dict) -> str:
    pct = lambda v: f"{v * 100:.1f}%"
    lines = [
        "| Transform | Heuristic off | Heuristic on | TF-IDF off | TF-IDF on | Hybrid before | Hybrid after [95% CI] | FPR before / after |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, cells in payload["transforms"].items():
        after = cells["hybrid_after"]
        lo, hi = after["recall_ci95"]
        lines.append(
            f"| {name} | {pct(cells['heuristic_off']['recall'])} | {pct(cells['heuristic_on']['recall'])} | "
            f"{pct(cells['tfidf_off']['recall'])} | {pct(cells['tfidf_on']['recall'])} | "
            f"{pct(cells['hybrid_before']['recall'])} | {pct(after['recall'])} [{pct(lo)}, {pct(hi)}] | "
            f"{pct(cells['hybrid_before']['fpr'])} / {pct(after['fpr'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Obfuscation robustness benchmark.")
    parser.add_argument("--threshold", type=float, default=config.INJECTION_THRESHOLD)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    payload = run(args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n=== Recall under obfuscation at t={args.threshold:.2f} "
        f"({payload['attacks']} test attacks, {payload['benign']} benign) ==="
    )
    print(render_table(payload))
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
