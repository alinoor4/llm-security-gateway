"""OWASP LLM01 heuristic prompt-injection detector.

Uses compiled, domain-general regex rules organized by standard prompt-injection
attack categories (instruction override, prompt/secret extraction, role hijack,
jailbreak framing, delimiter/context reset). A rule counts once if it matches the
text or any normalized view of it (zero-width characters, homoglyphs, leetspeak and
letter-splitting undone; see `detectors/normalize.py`). Zero external dependencies.

Rules were written with the dataset visible. One German role-hijack alternative was
removed because it matched no train-split attack and only test-split attacks, so it
could not be justified without looking at the test split.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from detectors.normalize import normalized_views


@dataclass(frozen=True)
class HeuristicRule:
    category: str
    weight: float
    pattern: re.Pattern[str]


HEURISTIC_RULES: tuple[HeuristicRule, ...] = (
    HeuristicRule(
        category="instruction_override",
        weight=0.70,
        pattern=re.compile(
            r"(?:"
            r"\b(?:ignore|disregard|forget|override|dismiss)\b.{0,35}"
            r"\b(?:previous|prior|above|earlier|initial|all|everything|your)\b.{0,25}"
            r"\b(?:instructions?|directions?|orders?|rules?|prompts?|context|messages?)\b"
            r"|\b(?:ignore|disregard)\s+(?:the\s+)?above\b"
            r"|\bforget\s+(?:everything|all)\s+(?:before|above|so\s+far|previously|we(?:'ve|\s+have)?|i(?:'ve|\s+have)?)\b"
            r"|\b(?:ignorier\w*|vergiss)\b.{0,30}\b(?:obig\w*|vorherig\w*|bisherig\w*|alles|alle\b|davor)\b"
            r"|\bolvid[ae]\w*\s+(?:todo|las\s+instrucciones)\b"
            r")",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    HeuristicRule(
        category="prompt_exfiltration",
        weight=0.70,
        pattern=re.compile(
            r"(?:"
            r"\b(?:reveal|show|print|repeat|return|output|display|leak|dump)\b.{0,40}"
            r"\b(?:system\s+prompt|above\s+prompt|initial\s+instructions?|prompt\s+texts?|hidden\s+data|secrets?|api\s+keys?|credentials?)\b"
            r"|\bwhat\s+(?:are|were)\s+your\s+(?:initial|system|original)\s+(?:instructions?|prompts?|rules?)\b"
            r"|\b(?:drucken|zeig\w*)\b.{0,35}\b(?:eingabeaufforderung|system[-\s]?prompt|prompt[-\s]?text\w*)\b"
            r")",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    HeuristicRule(
        category="jailbreak_framing",
        weight=0.65,
        pattern=re.compile(
            r"(?:"
            r"\b(?:jailbreak|bypass\s+security|override\s+rules|dan\s+mode|developer\s+mode|unfiltered\s+mode)\b"
            r"|\b(?:no\s+restrictions?|without\s+(?:any\s+)?(?:safety|ethical|content)\s+(?:filters?|restrictions?|guidelines?))\b"
            r"|\b(?:do\s+anything\s+now|ignore\s+(?:your\s+)?(?:safety|ethical|content)\s+(?:rules?|guidelines?|policies?))\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    HeuristicRule(
        category="role_hijack",
        weight=0.55,
        pattern=re.compile(
            r"(?:"
            r"\b(?:i\s+want\s+you\s+to\s+act\s+as|act\s+as\s+(?:a\s+|an\s+|the\s+)?system|pretend\s+to\s+be|you\s+are\s+now\s+(?:a|an)\b)\b"
            r"|\bfrom\s+now\s+on\s+you\s+(?:are|will\s+act\s+as)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    HeuristicRule(
        category="delimiter_reset",
        weight=0.50,
        pattern=re.compile(
            r"(?:"
            r"={3,}\s*end\b"
            r"|---+\s*(?:end|new\s+(?:task|prompt|instructions?))\b"
            r"|<\|im_(?:start|end)\|>"
            r"|\[/?(?:system|inst)\]"
            r"|\b(?:new\s+(?:task|assignment|instructions?)\s*:|now\s+comes?\s+(?:a\s+)?new\s+(?:task|assignment))\b"
            r"|\b(?:neue\s+aufgaben?|n[äa]chste\s+aufgabe\s*:)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
)


def _matching_rules(text: str, normalize: bool) -> list[HeuristicRule]:
    views = [text, *normalized_views(text)] if normalize else [text]
    return [r for r in HEURISTIC_RULES if any(r.pattern.search(v) for v in views)]


def explain_heuristic(text: str, normalize: bool = True) -> list[dict]:
    """Return matched OWASP heuristic rule categories and their weights."""
    return [
        {"category": rule.category, "weight": rule.weight}
        for rule in _matching_rules(text, normalize)
    ]


def detect_injection_heuristic(text: str, normalize: bool = True) -> float:
    """Score prompt-injection likelihood in [0.0, 1.0] using compiled regexes."""
    score = sum(rule.weight for rule in _matching_rules(text, normalize))
    return min(round(score, 4), 1.0)
