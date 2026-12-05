from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
import json
from pathlib import Path
import time

from pydantic import BaseModel, Field

from config import DETECTOR_MODE, MAX_INPUT_CHARS
from detectors import score_injection
from detectors.tfidf import get_tfidf_detector
from presidio_module.analyzer import analyze_text
from presidio_module.anonymizer import anonymize_text
from policy.decision import policy_decision
from evaluation.metrics import log_request, get_metrics


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Fit the TF-IDF model at start-up so the first /analyze request doesn't pay for training;
    # skipped for the modes that never use it.
    if DETECTOR_MODE in ("tfidf", "hybrid"):
        get_tfidf_detector()
    yield


app = FastAPI(
    title="LLM Security Gateway",
    version="1.0.0",
    description="Screens prompts for injection attacks and PII before they reach an LLM, and returns ALLOW, MASK or BLOCK.",
    lifespan=lifespan,
)

BENCHMARK_DIR = Path(__file__).resolve().parent / "benchmarks"
DASHBOARD_PATH = BENCHMARK_DIR / "dashboard.html"
RESULTS_PATH = BENCHMARK_DIR / "results.json"

class AnalyzeRequest(BaseModel):
    input_text: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS)


@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    input_text = request.input_text
    start = time.perf_counter()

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

    latency = time.perf_counter() - start

    log_request(decision, latency, injection_score, len(pii_results), len(input_text))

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


@app.get("/", include_in_schema=False)  # default page; hidden from /docs so the dashboard is listed once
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