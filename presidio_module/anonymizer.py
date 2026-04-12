from presidio_anonymizer import AnonymizerEngine

anonymizer = AnonymizerEngine()

def anonymize_text(text, analyzer_results):
    result = anonymizer.anonymize(
        text=text,
        analyzer_results=analyzer_results
    )
    return result.text