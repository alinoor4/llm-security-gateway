import spacy
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider

from config import PII_CONTEXT_ONLY_ENTITIES, PII_ENTITIES, PII_MIN_SCORE, SPACY_MODEL
from presidio_module.custom_recognizers import get_custom_recognizers


def _create_analyzer():
    if SPACY_MODEL not in spacy.util.get_installed_models():
        raise RuntimeError(
            f"spaCy model {SPACY_MODEL!r} is not installed. "
            f"Run: python -m spacy download {SPACY_MODEL}"
        )
    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
        }
    )
    engine = AnalyzerEngine(nlp_engine=provider.create_engine())

    for recognizer in get_custom_recognizers():
        engine.registry.add_recognizer(recognizer)

    return engine


analyzer = _create_analyzer()


def apply_context_rules(results):
    """Keep context-only entities (PERSON) only when another PII entity is present."""
    context_only = set(PII_CONTEXT_ONLY_ENTITIES)
    if any(r.entity_type not in context_only for r in results):
        return results
    return [r for r in results if r.entity_type not in context_only]


def analyze_text(text):
    results = analyzer.analyze(
        text=text,
        language="en",
        entities=PII_ENTITIES,
        score_threshold=PII_MIN_SCORE,
    )
    return apply_context_rules(results)
