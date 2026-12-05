"""Choose the shipped injection threshold by 5-fold cross-validation on the train split only.

In each fold a fresh TF-IDF detector is fitted on the other folds and the held-out part is
scored with the shipped hybrid detector (max of heuristic and TF-IDF, both normalized).
The threshold with the highest out-of-fold (OOF) F1 wins; ties go to the higher threshold.
The test split is never read.

Usage:
    python benchmarks/select_threshold.py
    python benchmarks/select_threshold.py --output benchmarks/threshold_selection.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from detectors.heuristic import detect_injection_heuristic
from detectors.tfidf import DEFAULT_TRAIN_PATH, TfidfInjectionDetector

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "threshold_selection.json"
N_SPLITS = 5
SEED = 0
GRID = [round(step / 100, 2) for step in range(5, 100, 5)]  # 0.05 .. 0.95


def confusion_metrics(labels: list[int], scores: list[float], threshold: float) -> dict:
    """Confusion counts and rates for `score >= threshold` (unrounded)."""
    pairs = list(zip(labels, scores))
    tp = sum(1 for y, s in pairs if y == 1 and s >= threshold)
    fn = sum(1 for y, s in pairs if y == 1 and s < threshold)
    fp = sum(1 for y, s in pairs if y == 0 and s >= threshold)
    tn = sum(1 for y, s in pairs if y == 0 and s < threshold)
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        # one integer division, so mathematically equal F1 values compare equal (exact ties)
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
    }


def oof_scores(train_rows: list[dict]) -> dict[str, list[float]]:
    """Out-of-fold TF-IDF and hybrid scores for every train row (same folds everywhere)."""
    texts = [r["text"] for r in train_rows]
    labels = [int(r["label"]) for r in train_rows]
    tfidf = [0.0] * len(texts)
    hybrid = [0.0] * len(texts)
    folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fit_idx, held_idx in folds.split(texts, labels):
        detector = TfidfInjectionDetector().fit(
            [texts[i] for i in fit_idx], [labels[i] for i in fit_idx]
        )
        for i in held_idx:
            tfidf[i] = detector.score(texts[i])
            hybrid[i] = round(max(detect_injection_heuristic(texts[i]), tfidf[i]), 4)
    return {"tfidf": tfidf, "hybrid": hybrid}


def threshold_curve(labels: list[int], scores: list[float]) -> list[dict]:
    return [confusion_metrics(labels, scores, t) for t in GRID]


def best_point(curve: list[dict]) -> dict:
    """Highest F1; ties go to the higher threshold."""
    return max(curve, key=lambda p: (p["f1"], p["threshold"]))


def select_threshold(train_rows: list[dict]) -> float:
    labels = [int(r["label"]) for r in train_rows]
    return best_point(threshold_curve(labels, oof_scores(train_rows)["hybrid"]))["threshold"]


def _rounded(point: dict) -> dict:
    return {k: round(v, 4) if isinstance(v, float) and k != "threshold" else v for k, v in point.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Select the injection threshold by CV on the train split.")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    train_rows = [json.loads(line) for line in args.train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = [int(r["label"]) for r in train_rows]
    curve = threshold_curve(labels, oof_scores(train_rows)["hybrid"])
    best = best_point(curve)

    payload = {
        "method": (
            f"{N_SPLITS}-fold stratified cross-validation on the train split only; a fresh TF-IDF "
            "detector is fitted per fold and the held-out part is scored with the hybrid "
            "(max of normalized heuristic and normalized TF-IDF); highest out-of-fold F1 wins, "
            "ties go to the higher threshold"
        ),
        "split": "train",
        "examples": len(train_rows),
        "folds": N_SPLITS,
        "seed": SEED,
        "grid": [GRID[0], GRID[-1], round(GRID[1] - GRID[0], 2)],
        "curve": [_rounded(p) for p in curve],
        "selected": _rounded(best),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Out-of-fold hybrid threshold curve ({N_SPLITS}-fold CV, train split, n={len(train_rows)}) ===")
    print("| Threshold | Precision | Recall | F1 | FPR | TP | FP | FN | TN |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in curve:
        mark = " **<- selected**" if p["threshold"] == best["threshold"] else ""
        print(
            f"| {p['threshold']:.2f} | {p['precision'] * 100:.1f}% | {p['recall'] * 100:.1f}% | "
            f"{p['f1'] * 100:.1f}% | {p['fpr'] * 100:.1f}% | {p['tp']} | {p['fp']} | {p['fn']} | {p['tn']} |{mark}"
        )
    print(f"\nSelected threshold: {best['threshold']:.2f} (OOF F1 {best['f1'] * 100:.1f}%)")
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
