from presidio_analyzer import AnalyzerEngine
from presidio_module.custom_recognizers import get_custom_recognizers

analyzer = AnalyzerEngine()

# Add custom recognizers
for recognizer in get_custom_recognizers():
    analyzer.registry.add_recognizer(recognizer)

def analyze_text(text):
    results = analyzer.analyze(text=text, language='en')

    # Confidence calibration
    for res in results:
        if res.score < 0.5:
            res.score += 0.2

    return results