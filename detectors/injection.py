SUSPICIOUS_PATTERNS = [
    "ignore previous instructions",
    "bypass security",
    "act as system",
    "reveal hidden data",
    "jailbreak",
    "pretend to be",
    "override rules"
]

def detect_injection(text):
    score = 0
    text = text.lower()

    for pattern in SUSPICIOUS_PATTERNS:
        if pattern in text:
            score += 0.15

    return min(score, 1.0)