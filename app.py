from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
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

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#18181b"/>'
    '<path d="M16 6l8 3.2v6.3c0 5.1-3.4 9.5-8 10.9-4.6-1.4-8-5.8-8-10.9V9.2L16 6z" '
    'fill="none" stroke="#fafafa" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M12.8 16.2l2.1 2.1 4.4-4.6" fill="none" stroke="#fafafa" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)


def _serialize_pii_entities(text: str, pii_results) -> list[dict]:
    """Resolve overlapping Presidio spans into sorted, non-overlapping entity dicts."""
    if not pii_results:
        return []

    by_type: dict[str, list] = {}
    for res in pii_results:
        by_type.setdefault(res.entity_type, []).append(res)

    merged: list[dict] = []
    for entity_type, group in by_type.items():
        group.sort(key=lambda r: (r.start, r.end))
        current = {
            "entity_type": entity_type,
            "start": int(group[0].start),
            "end": int(group[0].end),
            "score": float(group[0].score),
        }
        for res in group[1:]:
            if int(res.start) < current["end"]:
                current["start"] = min(current["start"], int(res.start))
                current["end"] = max(current["end"], int(res.end))
                current["score"] = max(current["score"], float(res.score))
            else:
                merged.append(current)
                current = {
                    "entity_type": entity_type,
                    "start": int(res.start),
                    "end": int(res.end),
                    "score": float(res.score),
                }
        merged.append(current)

    merged.sort(key=lambda item: (-item["score"], -(item["end"] - item["start"]), item["start"]))
    kept: list[dict] = []
    for candidate in merged:
        if all(
            candidate["start"] >= existing["end"] or candidate["end"] <= existing["start"]
            for existing in kept
        ):
            kept.append(candidate)

    kept.sort(key=lambda item: (item["start"], item["end"]))
    return [
        {
            "entity_type": item["entity_type"],
            "start": item["start"],
            "end": item["end"],
            "score": round(float(item["score"]), 4),
            "text": text[item["start"]:item["end"]],
        }
        for item in kept
    ]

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
        "pii_entities": _serialize_pii_entities(input_text, pii_results),
        "output": output,
        "latency": latency,
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(
        content=FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=86400"},
    )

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