DETECTOR_MODE = "hybrid"  # "keyword", "heuristic", "tfidf", or "hybrid"
# Chosen by 5-fold CV on the train split only; see benchmarks/threshold_selection.json
# (python benchmarks/select_threshold.py). Score at or above this -> BLOCK.
INJECTION_THRESHOLD = 0.55

ENABLE_LOGGING = True
MAX_INPUT_CHARS = 20_000  # the longest dataset prompt is 4,545 characters
LOG_MAX_ENTRIES = 1_000

SPACY_MODEL = "en_core_web_sm"
# Allowlist: Presidio's NER types (LOCATION, ORGANIZATION, DATE_TIME, NRP) fire on ordinary
# prompts and are excluded on purpose; see benchmarks/pii_results.json for the hit counts.
PII_ENTITIES = [
    "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "IBAN_CODE", "IP_ADDRESS",
    "US_SSN", "US_PASSPORT", "CRYPTO", "MEDICAL_LICENSE",
    "API_KEY", "INTERNAL_ID", "PK_CNIC",
    "PERSON",  # context-only, see PII_CONTEXT_ONLY_ENTITIES
]
PII_CONTEXT_ONLY_ENTITIES = ["PERSON"]  # masked only when another PII entity is present
PII_MIN_SCORE = 0.1  # drops Presidio's 0.05 "very weak" matches unless context words boost them
