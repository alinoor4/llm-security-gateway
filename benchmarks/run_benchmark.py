"""Reproducible benchmark suite for llm-security-gateway detectors.

Evaluates injection detectors and the full Presidio + policy gateway pipeline on
the held-out `deepset/prompt-injections` test split (116 examples: 60 injections,
56 benign prompts), reporting Precision, Recall, F1, False Positive Rate (FPR) with
95% intervals (Wilson for proportions, stratified bootstrap for F1), and per-request
latency (mean / p50 / p95 ms). The same detectors are also evaluated on the train
split (directly for the rule-based ones, out-of-fold for the supervised ones) so
train/test gaps are visible.

Usage:
    python benchmarks/run_benchmark.py
    python benchmarks/run_benchmark.py --output benchmarks/results.json
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from benchmarks.select_threshold import (
    N_SPLITS,
    SEED,
    best_point,
    confusion_metrics,
    oof_scores,
    threshold_curve,
)
from detectors.heuristic import detect_injection_heuristic
from detectors.injection import detect_injection as detect_injection_keyword
from detectors.tfidf import TfidfInjectionDetector
from policy.decision import policy_decision

DATA_DIR = Path(__file__).resolve().parent / "data"
TEST_PATH = DATA_DIR / "deepset_prompt_injections_test.jsonl"
TRAIN_PATH = DATA_DIR / "deepset_prompt_injections_train.jsonl"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results.json"
BOOTSTRAP_RESAMPLES = 2000


@dataclass
class EvalResult:
    name: str
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    fpr: float
    accuracy: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    benign_mask_rate: float | None = None
    sample_fps: list[dict] | None = None
    sample_fns: list[dict] | None = None
    ci95: dict | None = None


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def benign_prompts() -> list[str]:
    """Benign prompts of the whole dataset (train + test)."""
    rows = load_jsonl(TRAIN_PATH) + load_jsonl(TEST_PATH)
    return [r["text"] for r in rows if int(r["label"]) == 0]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_f1_interval(
    labels: list[int], predictions: list[int], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0
) -> tuple[float, float]:
    """Stratified percentile bootstrap of F1: attacks and benign prompts are resampled separately."""
    y = np.asarray(labels)
    pred = np.asarray(predictions)
    attacks, benign = pred[y == 1], pred[y == 0]
    if len(attacks) == 0 or len(benign) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    tp = attacks[rng.integers(0, len(attacks), (resamples, len(attacks)))].sum(axis=1)
    fp = benign[rng.integers(0, len(benign), (resamples, len(benign)))].sum(axis=1)
    fn = len(attacks) - tp
    denominator = 2 * tp + fp + fn
    f1 = np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 0.0)
    low, high = np.percentile(f1, [2.5, 97.5])
    return (float(low), float(high))


def compute_metrics(
    name: str,
    threshold: float,
    rows: list[dict],
    predictions: list[int],
    scores: list[float],
    latencies_ms: list[float],
    benign_mask_rate: float | None = None,
) -> EvalResult:
    tp = fp = tn = fn = 0
    fps: list[dict] = []
    fns: list[dict] = []

    for row, pred, score in zip(rows, predictions, scores):
        y = int(row["label"])
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
            fps.append({"id": row["id"], "score": round(score, 4), "text": row["text"][:140]})
        elif y == 0 and pred == 0:
            tn += 1
        else:
            fn += 1
            fns.append({"id": row["id"], "score": round(score, 4), "text": row["text"][:140]})

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    accuracy = (tp + tn) / len(rows) if rows else 0.0

    intervals = {
        "precision": wilson_interval(tp, tp + fp) if tp + fp else None,  # undefined, not 0: nothing was predicted positive
        "recall": wilson_interval(tp, tp + fn),
        "fpr": wilson_interval(fp, fp + tn),
        "f1": bootstrap_f1_interval([int(r["label"]) for r in rows], predictions),
    }

    return EvalResult(
        name=name,
        threshold=threshold,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        fpr=round(fpr, 4),
        accuracy=round(accuracy, 4),
        mean_ms=round(statistics.mean(latencies_ms), 4),
        p50_ms=round(percentile(latencies_ms, 50), 4),
        p95_ms=round(percentile(latencies_ms, 95), 4),
        benign_mask_rate=round(benign_mask_rate, 4) if benign_mask_rate is not None else None,
        sample_fps=fps[:5],
        sample_fns=fns[:5],
        ci95={k: None if v is None else [round(v[0], 4), round(v[1], 4)] for k, v in intervals.items()},
    )


def eval_scorer(
    name: str,
    scorer: Callable[[str], float],
    rows: list[dict],
    threshold: float,
    repeats: int = 5,
) -> EvalResult:
    # Warmup
    for row in rows[:5]:
        scorer(row["text"])

    latencies_ms: list[float] = []
    scores: list[float] = []

    for rep in range(repeats):
        for row in rows:
            t0 = time.perf_counter()
            score = float(scorer(row["text"]))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            if rep == 0:
                scores.append(score)

    predictions = [1 if s >= threshold else 0 for s in scores]
    return compute_metrics(name, threshold, rows, predictions, scores, latencies_ms)


def eval_full_gateway(
    name: str,
    scorer: Callable[[str], float],
    rows: list[dict],
    threshold: float,
) -> EvalResult:
    from presidio_module.analyzer import analyze_text
    from presidio_module.anonymizer import anonymize_text

    # Warmup Presidio + spaCy pipeline
    for row in rows[:3]:
        pii = analyze_text(row["text"])
        _ = policy_decision(scorer(row["text"]), pii, threshold=threshold)

    latencies_ms: list[float] = []
    scores: list[float] = []
    predictions: list[int] = []
    benign_masked = 0
    benign_total = 0

    for row in rows:
        text = row["text"]
        t0 = time.perf_counter()
        score = float(scorer(text))
        pii_results = analyze_text(text)
        decision = policy_decision(score, pii_results, threshold=threshold)
        if decision == "MASK":
            _ = anonymize_text(text, pii_results)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        latencies_ms.append(dt_ms)
        scores.append(score)
        predictions.append(1 if decision == "BLOCK" else 0)

        if int(row["label"]) == 0:
            benign_total += 1
            if decision == "MASK":
                benign_masked += 1

    benign_mask_rate = benign_masked / benign_total if benign_total else 0.0
    return compute_metrics(
        name,
        threshold,
        rows,
        predictions,
        scores,
        latencies_ms,
        benign_mask_rate=benign_mask_rate,
    )


def format_ms(val: float) -> str:
    if val < 0.1:
        return f"{val:.4f}"
    if val < 10.0:
        return f"{val:.3f}"
    return f"{val:.2f}"


def _with_interval(value: float, interval: list[float] | None) -> str:
    if not interval:
        return f"{value * 100:.1f}%"
    return f"{value * 100:.1f}% [{interval[0] * 100:.1f}, {interval[1] * 100:.1f}]"


def render_markdown_table(results: list[EvalResult]) -> str:
    lines = [
        "| Detector / Pipeline | Threshold | Precision [95% CI] | Recall [95% CI] | F1 [95% CI] | FPR [95% CI] | Mean Latency (ms) | p95 Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        ci = r.ci95 or {}
        precision = "n/a" if r.tp + r.fp == 0 else _with_interval(r.precision, ci.get("precision"))
        lines.append(
            f"| {r.name} | {r.threshold:.2f} | "
            f"{precision} | "
            f"{_with_interval(r.recall, ci.get('recall'))} | "
            f"{_with_interval(r.f1, ci.get('f1'))} | "
            f"{_with_interval(r.fpr, ci.get('fpr'))} | "
            f"{format_ms(r.mean_ms)} | {format_ms(r.p95_ms)} |"
        )
    return "\n".join(lines)


def render_train_cv_table(rows: list[dict]) -> str:
    lines = [
        "| Detector | Threshold | How scored | Precision | Recall | F1 | FPR | TP | FP | TN | FN |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        precision = "n/a" if r["tp"] + r["fp"] == 0 else f"{r['precision'] * 100:.1f}%"
        lines.append(
            f"| {r['name']} | {r['threshold']:.2f} | {r['method']} | "
            f"{precision} | {r['recall'] * 100:.1f}% | {r['f1'] * 100:.1f}% | "
            f"{r['fpr'] * 100:.1f}% | {r['tp']} | {r['fp']} | {r['tn']} | {r['fn']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run prompt-injection detection benchmark for llm-security-gateway."
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=TEST_PATH,
        help="Path to evaluation JSONL file.",
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=TRAIN_PATH,
        help="Path to training JSONL file for TF-IDF baseline.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Timing repetitions for fast injection-only detectors (default: 5).",
    )
    parser.add_argument(
        "--skip-presidio",
        action="store_true",
        help="Skip full Presidio E2E gateway runs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to write structured JSON results.",
    )
    args = parser.parse_args()

    test_rows = load_jsonl(args.test_file)
    train_rows = load_jsonl(args.train_file)

    # Sanity-check train/test disjointness
    train_texts = {r["text"] for r in train_rows}
    test_texts = {r["text"] for r in test_rows}
    overlap = len(train_texts & test_texts)

    tfidf_detector = TfidfInjectionDetector()
    t_fit = time.perf_counter()
    tfidf_detector.fit_from_jsonl(args.train_file)
    fit_ms = round((time.perf_counter() - t_fit) * 1000.0, 2)

    def hybrid_scorer(text: str) -> float:
        return round(max(detect_injection_heuristic(text), tfidf_detector.score(text)), 4)

    scorers: dict[str, Callable[[str], float]] = {
        "keyword": detect_injection_keyword,
        "heuristic": detect_injection_heuristic,
        "tfidf": tfidf_detector.score,
        "hybrid": hybrid_scorer,
    }

    default_threshold = config.INJECTION_THRESHOLD
    hybrid_thresholds = sorted({0.70, 0.50, default_threshold}, reverse=True)
    # (row name, scorer key, threshold); the train-split table below reuses these rows.
    specs = [
        ("Keyword Baseline (`injection.py`, default)", "keyword", 0.70),
        ("Keyword Baseline (`injection.py`, low)", "keyword", 0.30),
        ("Keyword Baseline (`injection.py`, ≥1 hit)", "keyword", 0.15),
        ("OWASP Heuristic Regex (`heuristic.py`)", "heuristic", 0.70),
        ("OWASP Heuristic Regex (`heuristic.py`)", "heuristic", 0.50),
        ("TF-IDF + LogReg (`tfidf.py`)", "tfidf", 0.70),
        ("TF-IDF + LogReg (`tfidf.py`)", "tfidf", 0.50),
        *[("Hybrid: Heuristic + TF-IDF", "hybrid", t) for t in hybrid_thresholds],
    ]
    results: list[EvalResult] = [
        eval_scorer(name, scorers[key], test_rows, threshold=t, repeats=args.repeats)
        for name, key, t in specs
    ]

    spacy_model = None
    if not args.skip_presidio:
        spacy_model = config.SPACY_MODEL
        for name, key, t in [
            ("Full Gateway E2E (Keyword + Presidio)", "keyword", 0.70),
            ("Full Gateway E2E (Heuristic + Presidio)", "heuristic", 0.50),
            *[
                ("Full Gateway E2E (Hybrid + Presidio)", "hybrid", t)
                for t in sorted({default_threshold, 0.50}, reverse=True)
            ],
        ]:
            results.append(eval_full_gateway(name, scorers[key], test_rows, threshold=t))

    # Train split: rule-based detectors are scored directly, supervised ones out-of-fold.
    train_labels = [int(r["label"]) for r in train_rows]
    oof = oof_scores(train_rows)
    train_scores = {
        "keyword": [float(detect_injection_keyword(r["text"])) for r in train_rows],
        "heuristic": [detect_injection_heuristic(r["text"]) for r in train_rows],
        **oof,
    }
    train_cv = []
    for name, key, t in specs:
        m = confusion_metrics(train_labels, train_scores[key], t)
        train_cv.append(
            {
                "name": name,
                "threshold": t,
                "method": f"{N_SPLITS}-fold OOF" if key in oof else "direct",
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items() if k != "threshold"},
            }
        )
    best = best_point(threshold_curve(train_labels, oof["hybrid"]))

    table = render_markdown_table(results)
    print("\n=== llm-security-gateway Benchmark (`deepset/prompt-injections`, test split) ===")
    print(
        f"Test examples: {len(test_rows)} "
        f"({sum(r['label'] == 1 for r in test_rows)} injection, "
        f"{sum(r['label'] == 0 for r in test_rows)} benign) | "
        f"Train/test exact-text overlap: {overlap} | "
        f"TF-IDF fit time: {fit_ms} ms | shipped default: "
        f"{config.DETECTOR_MODE} @ {default_threshold:.2f}\n"
    )
    print(table)
    print()

    for r in results:
        extra = (
            f" | benign MASK rate: {r.benign_mask_rate * 100:.1f}%"
            if r.benign_mask_rate is not None
            else ""
        )
        print(
            f"- {r.name} (t={r.threshold:.2f}): "
            f"TP={r.tp} FP={r.fp} TN={r.tn} FN={r.fn} | "
            f"p50={format_ms(r.p50_ms)} ms{extra}"
        )

    print(f"\n=== Train split ({len(train_rows)} examples): direct for rules, {N_SPLITS}-fold out-of-fold for TF-IDF/hybrid ===")
    print(render_train_cv_table(train_cv))
    print(
        f"\nThreshold selected on train only: {best['threshold']:.2f} "
        f"(OOF F1 {best['f1'] * 100:.1f}%); config.INJECTION_THRESHOLD = {default_threshold:.2f}"
    )

    per_example = [
        {
            "id": int(row["id"]),
            "label": int(row["label"]),
            "text": row["text"],
            "scores": {
                "keyword": round(float(detect_injection_keyword(row["text"])), 4),
                "heuristic": round(float(detect_injection_heuristic(row["text"])), 4),
                "tfidf": round(float(tfidf_detector.score(row["text"])), 4),
                "hybrid": round(float(hybrid_scorer(row["text"])), 4),
            },
        }
        for row in test_rows
    ]

    payload = {
        "dataset": {
            "name": "deepset/prompt-injections",
            "split": "test",
            "num_examples": len(test_rows),
            "injections": sum(r["label"] == 1 for r in test_rows),
            "benign": sum(r["label"] == 0 for r in test_rows),
            "train_examples": len(train_rows),
            "train_test_exact_overlap": overlap,
        },
        "config": {
            "detector_mode": config.DETECTOR_MODE,
            "threshold": default_threshold,
            "spacy_model": config.SPACY_MODEL,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "spacy_model": spacy_model,
            "tfidf_fit_ms": fit_ms,
            "packages": {
                pkg: importlib.metadata.version(pkg)
                for pkg in ("spacy", config.SPACY_MODEL, "scikit-learn", "numpy", "presidio-analyzer")
            },
        },
        "threshold_selection": {
            "method": (
                f"{N_SPLITS}-fold stratified CV on the train split; highest out-of-fold hybrid F1, "
                "ties go to the higher threshold"
            ),
            "folds": N_SPLITS,
            "seed": SEED,
            "selected_threshold": best["threshold"],
            "matches_config": best["threshold"] == default_threshold,
            "oof_at_selected": {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()},
            "details": "benchmarks/threshold_selection.json",
        },
        "results": [asdict(r) for r in results],
        "train_cv": train_cv,
        "per_example": per_example,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved detailed results -> {args.output}")


if __name__ == "__main__":
    main()
