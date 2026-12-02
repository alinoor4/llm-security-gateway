from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
import json
from pathlib import Path
import time

from config import DETECTOR_MODE
from detectors import score_injection
from presidio_module.analyzer import analyze_text
from presidio_module.anonymizer import anonymize_text
from policy.decision import policy_decision
from evaluation.metrics import log_request, get_metrics

app = FastAPI()

BENCHMARK_DIR = Path(__file__).resolve().parent / "benchmarks"
DASHBOARD_PATH = BENCHMARK_DIR / "dashboard.html"
RESULTS_PATH = BENCHMARK_DIR / "results.json"

@app.post("/analyze")
def analyze(input_text: str):
    start = time.time()

    # Step 1: Injection Detection
    injection_score = score_injection(input_text, mode=DETECTOR_MODE)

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


@app.get("/benchmark")
def benchmark_dashboard():
    if not DASHBOARD_PATH.exists():
        return JSONResponse(
            status_code=404,
            content={
                "error": "Benchmark dashboard not found.",
                "hint": "Run `python benchmarks/generate_charts.py` to build benchmarks/dashboard.html.",
            },
        )
    return FileResponse(DASHBOARD_PATH, media_type="text/html")


@app.get("/benchmark/results")
def benchmark_results():
    if not RESULTS_PATH.exists():
        return JSONResponse(
            status_code=404,
            content={
                "error": "Benchmark results not found.",
                "hint": "Run `python benchmarks/run_benchmark.py` to generate benchmarks/results.json.",
            },
        )
    return JSONResponse(content=json.loads(RESULTS_PATH.read_text(encoding="utf-8")))