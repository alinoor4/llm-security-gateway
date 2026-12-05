"""Lightweight ML prompt-injection detector (word + char TF-IDF + Logistic Regression).

Trains strictly on the official `deepset/prompt-injections` training split (zero
leakage into the held-out test split). Character n-grams (3-5) capture typos,
delimiters, and multilingual phrasing at low latency. Training uses the raw texts; at
scoring time the text is also tried in its normalized views (`detectors/normalize.py`)
and the highest probability wins, so character-level obfuscation does not zero the score.
"""

from __future__ import annotations

import json
from pathlib import Path

from detectors.normalize import normalized_views

DEFAULT_TRAIN_PATH = (
    Path(__file__).resolve().parent.parent
    / "benchmarks"
    / "data"
    / "deepset_prompt_injections_train.jsonl"
)


class TfidfInjectionDetector:
    """Low-latency supervised prompt-injection classifier."""

    def __init__(self, c: float = 2.0, random_state: int = 42) -> None:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import FeatureUnion, Pipeline
        except ImportError as exc:
            raise ImportError(
                "scikit-learn is required for TfidfInjectionDetector. "
                "Install it with `pip install scikit-learn`."
            ) from exc

        self.pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            (
                                "word",
                                TfidfVectorizer(
                                    ngram_range=(1, 2),
                                    min_df=2,
                                    sublinear_tf=True,
                                    lowercase=True,
                                ),
                            ),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    min_df=2,
                                    sublinear_tf=True,
                                    lowercase=True,
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=c,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        self._fitted = False

    def fit(self, texts: list[str], labels: list[int]) -> "TfidfInjectionDetector":
        self.pipeline.fit(texts, labels)
        self._fitted = True
        return self

    def fit_from_jsonl(self, path: Path = DEFAULT_TRAIN_PATH) -> "TfidfInjectionDetector":
        texts: list[str] = []
        labels: list[int] = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                texts.append(row["text"])
                labels.append(int(row["label"]))
        return self.fit(texts, labels)

    def score(self, text: str, normalize: bool = True) -> float:
        """Max injection probability over the text and its de-obfuscated views (one batched call)."""
        if not self._fitted:
            raise RuntimeError("TfidfInjectionDetector must be fitted before scoring.")
        views = [text, *normalized_views(text)] if normalize else [text]
        return round(float(self.pipeline.predict_proba(views)[:, 1].max()), 4)


_default_detector: TfidfInjectionDetector | None = None


def get_tfidf_detector(
    train_path: Path = DEFAULT_TRAIN_PATH,
) -> TfidfInjectionDetector:
    """Lazily train and cache the default TF-IDF detector on the train split."""
    global _default_detector
    if _default_detector is None:
        _default_detector = TfidfInjectionDetector().fit_from_jsonl(train_path)
    return _default_detector


def detect_injection_tfidf(text: str) -> float:
    """Return prompt-injection probability in [0.0, 1.0]."""
    return get_tfidf_detector().score(text)
