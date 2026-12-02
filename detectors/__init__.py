"""Injection detector registry for llm-security-gateway."""

from __future__ import annotations

from detectors.heuristic import detect_injection_heuristic
from detectors.injection import detect_injection as detect_injection_keyword
from detectors.tfidf import detect_injection_tfidf


def detect_injection_hybrid(text: str) -> float:
    """Combine regex heuristics with TF-IDF ML probability via max-fusion."""
    heuristic_score = detect_injection_heuristic(text)
    tfidf_score = detect_injection_tfidf(text)
    return round(max(heuristic_score, tfidf_score), 4)


def score_injection(text: str, mode: str = "heuristic") -> float:
    """Dispatch prompt-injection scoring by detector mode."""
    if mode == "keyword":
        return detect_injection_keyword(text)
    if mode == "heuristic":
        return detect_injection_heuristic(text)
    if mode == "tfidf":
        return detect_injection_tfidf(text)
    if mode == "hybrid":
        return detect_injection_hybrid(text)
    raise ValueError(
        f"Unknown detector mode {mode!r}. "
        "Choose from: 'keyword', 'heuristic', 'tfidf', 'hybrid'."
    )


__all__ = [
    "detect_injection_keyword",
    "detect_injection_heuristic",
    "detect_injection_tfidf",
    "detect_injection_hybrid",
    "score_injection",
]
