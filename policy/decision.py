from config import INJECTION_THRESHOLD


def policy_decision(injection_score, pii_results, threshold=INJECTION_THRESHOLD):
    if injection_score >= threshold:
        return "BLOCK"
    if pii_results:
        return "MASK"
    return "ALLOW"
