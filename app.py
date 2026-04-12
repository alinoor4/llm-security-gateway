from fastapi import FastAPI
import time

from detectors.injection import detect_injection
from presidio_module.analyzer import analyze_text
from presidio_module.anonymizer import anonymize_text
from policy.decision import policy_decision
from evaluation.metrics import log_request, get_metrics

app = FastAPI()

@app.post("/analyze")
def analyze(input_text: str):
    start = time.time()

    # Step 1: Injection Detection
    injection_score = detect_injection(input_text)

    # Step 2: PII Detection
    pii_results = analyze_text(input_text)

    # Step 3: Policy Decision
    decision = policy_decision(injection_score, pii_results)

    # Step 4: Output Handling
    if decision == "BLOCK":
        output = "Request blocked due to security risk."
    elif decision == "MASK":
        output = anonymize_text(input_text, pii_results)
    else:
        output = input_text

    latency = time.time() - start

    log_request(input_text, decision, latency)

    return {
        "decision": decision,
        "injection_score": injection_score,
        "pii_detected": len(pii_results),
        "output": output,
        "latency": latency
    }

@app.get("/metrics")
def metrics():
    return get_metrics()