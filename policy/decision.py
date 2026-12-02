from config import INJECTION_THRESHOLD


def policy_decision(injection_score, pii_results, threshold=INJECTION_THRESHOLD):
    has_pii = len(pii_results) > 0

    # Composite rule
    entity_types = [r.entity_type for r in pii_results]
    if "PERSON" in entity_types and "PHONE_NUMBER" in entity_types:
        injection_score += 0.2

    if injection_score >= threshold:
        return "BLOCK"
    elif has_pii:
        return "MASK"
    else:
        return "ALLOW"