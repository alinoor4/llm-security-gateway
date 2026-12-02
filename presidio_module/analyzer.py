import spacy
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_module.custom_recognizers import get_custom_recognizers


def _create_analyzer():
    installed = set(spacy.util.get_installed_models())
    model_name = (
        "en_core_web_lg"
        if "en_core_web_lg" in installed
        else "en_core_web_sm"
        if "en_core_web_sm" in installed
        else None
    )
    if model_name is not None:
        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": model_name}],
            }
        )
        engine = AnalyzerEngine(nlp_engine=provider.create_engine())
    else:
        engine = AnalyzerEngine()

    # Add custom recognizers
    for recognizer in get_custom_recognizers():
        engine.registry.add_recognizer(recognizer)

    return engine


analyzer = _create_analyzer()


def analyze_text(text):
    results = analyzer.analyze(text=text, language="en")

    # Confidence calibration
    for res in results:
        if res.score < 0.5:
            res.score = min(res.score + 0.2, 1.0)

    return results