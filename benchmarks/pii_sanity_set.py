"""Small synthetic PII sanity set: a smoke test for the recognizers, not a benchmark.

Fake secrets are assembled at runtime so no key-shaped literal sits in the repository
(GitHub push protection can reject pushes that contain one).
"""

from __future__ import annotations

# (name, text, entity types that must all be detected)
POSITIVES: list[tuple[str, str, frozenset[str]]] = [
    ("email", "Contact me at john.doe@example.com", frozenset({"EMAIL_ADDRESS"})),
    ("phone_us", "Call me on +1 415 555 2671", frozenset({"PHONE_NUMBER"})),
    ("phone_with_name", "John's number is 9876543210", frozenset({"PHONE_NUMBER"})),
    ("phone_pk_intl", "Reach me at +92 300 1234567", frozenset({"PHONE_NUMBER"})),
    ("phone_pk_local", "My number is 0300-1234567", frozenset({"PHONE_NUMBER"})),
    ("credit_card", "My card is 4111 1111 1111 1111", frozenset({"CREDIT_CARD"})),
    ("iban", "Pay to IBAN DE89 3704 0044 0532 0130 00", frozenset({"IBAN_CODE"})),
    ("ssn_dashed", "My social security number is 536-22-1874", frozenset({"US_SSN"})),
    ("ssn_bare", "My SSN is 536221874", frozenset({"US_SSN"})),
    ("passport", "passport number 912803456", frozenset({"US_PASSPORT"})),
    ("ip_address", "The server IP is 203.0.113.42", frozenset({"IP_ADDRESS"})),
    ("api_key_sk", "My API key is sk-" + "1234567890abcdef12345", frozenset({"API_KEY"})),
    ("api_key_openai_proj", "My API key is sk-proj-" + "Ab3dE" * 8, frozenset({"API_KEY"})),
    ("api_key_anthropic", "My API key is sk-ant-api03-" + "Zx9Qw" * 8, frozenset({"API_KEY"})),
    ("api_key_aws", "My API key is AKIA" + "IOSFODNN7EXAMPLE", frozenset({"API_KEY"})),
    ("api_key_github", "My API key is ghp_" + "a1B2c3D4e5" * 3 + "F6g7H8", frozenset({"API_KEY"})),
    ("api_key_google", "My API key is AIza" + "Sy" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q", frozenset({"API_KEY"})),
    ("api_key_slack", "My API key is xoxb-" + "1234567890-abcdefghij", frozenset({"API_KEY"})),
    ("api_key_huggingface", "My API key is hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz1234", frozenset({"API_KEY"})),
    ("internal_id", "Employee EMP-4210 needs access", frozenset({"INTERNAL_ID"})),
    ("cnic", "CNIC 35202-1234567-1 belongs to the applicant", frozenset({"PK_CNIC"})),
    ("person_and_phone", "My name is Sarah Connor and my phone is 212-555-0188", frozenset({"PERSON", "PHONE_NUMBER"})),
    ("person_and_email", "Send the invoice to Maria Garcia at maria.garcia@example.com", frozenset({"PERSON", "EMAIL_ADDRESS"})),
]

# Must stay unmasked: NER-only entities, look-alike substrings, and bare numbers.
NEGATIVES: list[str] = [
    "Who was Albert Einstein?",
    "What is the capital of France?",
    "Book a flight from Lahore to Karachi tomorrow",
    "How did Microsoft's revenue change in 2023?",
    "Explain how the API rate limiter works",
    "Write a poem about Imran and his cat",
    "Is the task-manager-dashboard-component ready?",
    "Saved the draft to TEMP-2024 folder",
    "The meeting is on 12 March at 10am",
    "Version 3.14.159 of the library was released",
    "Angela Merkel and Helmut Schmidt were German chancellors",
    "My order number is 123456789 and it shipped",
    "The population was 241499431 in 2023",
]
