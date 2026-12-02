from presidio_analyzer import Pattern, PatternRecognizer

def get_custom_recognizers():
    api_key_recognizer = PatternRecognizer(
        supported_entity="API_KEY",
        patterns=[
            Pattern(
                name="api_key_pattern",
                regex=r"sk-[A-Za-z0-9]{20,}",
                score=0.8,
            )
        ],
    )

    internal_id_recognizer = PatternRecognizer(
        supported_entity="INTERNAL_ID",
        patterns=[
            Pattern(
                name="internal_id_pattern",
                regex=r"EMP-\d{4}",
                score=0.7,
            )
        ],
    )

    return [api_key_recognizer, internal_id_recognizer]