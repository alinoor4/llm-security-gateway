from presidio_analyzer import Pattern, PatternRecognizer

API_KEY_PATTERNS = [
    Pattern("sk_style_key", r"\bsk-[A-Za-z0-9_\-]{20,}", 0.8),  # OpenAI incl. sk-proj-, Anthropic sk-ant-
    Pattern("aws_access_key_id", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", 0.8),
    Pattern("github_token", r"\b(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})\b", 0.8),
    Pattern("google_api_key", r"\bAIza[0-9A-Za-z_\-]{35}\b", 0.8),
    Pattern("slack_token", r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b", 0.8),
    Pattern("huggingface_token", r"\bhf_[A-Za-z0-9]{30,}\b", 0.8),
]


def get_custom_recognizers():
    api_key_recognizer = PatternRecognizer(
        supported_entity="API_KEY",
        patterns=API_KEY_PATTERNS,
    )

    internal_id_recognizer = PatternRecognizer(
        supported_entity="INTERNAL_ID",
        patterns=[Pattern("internal_id_pattern", r"\bEMP-\d{4}\b", 0.7)],
    )

    # Dashed form only: a bare 13-digit pattern would also match millisecond timestamps.
    cnic_recognizer = PatternRecognizer(
        supported_entity="PK_CNIC",
        patterns=[Pattern("pk_cnic_pattern", r"\b\d{5}-\d{7}-\d\b", 0.85)],
        context=["cnic", "nic", "identity card", "national identity"],
    )

    return [api_key_recognizer, internal_id_recognizer, cnic_recognizer]
