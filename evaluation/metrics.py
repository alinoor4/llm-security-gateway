logs = []

def log_request(input_text, decision, latency):
    logs.append({
        "input": input_text,
        "decision": decision,
        "latency": latency
    })

def get_metrics():
    total = len(logs)
    avg_latency = sum(l["latency"] for l in logs) / total if total else 0

    return {
        "total_requests": total,
        "average_latency": avg_latency
    }