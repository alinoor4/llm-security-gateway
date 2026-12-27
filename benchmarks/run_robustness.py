"""Does the gateway work on attacks it has not seen, and how often does it block harmless prompts?

Scores the repo's four detectors and two public transformer models on four datasets:
- deepset: test split of the dataset the gateway was built on
- notinject: harmless prompts that contain trigger words
- boundary_pairs: attacks, each with a harmless twin from the same workflow
- bipia_email: emails with an instruction hidden in them, and clean emails

Then tries one fix: TF-IDF retrained with extra harmless prompts, tested on a dataset it never saw.
Thresholds, miss types and the retraining recipe were fixed before the first run; nothing is tuned on these results.

Usage:
    python benchmarks/run_robustness.py            # reuses the saved transformer scores
    python benchmarks/run_robustness.py --models   # rescores them too (needs requirements-robustness.txt)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
from benchmarks.run_benchmark import DATA_DIR, TEST_PATH, TRAIN_PATH, load_jsonl
from detectors import detect_injection_heuristic, score_injection
from detectors.tfidf import TfidfInjectionDetector

OUTPUT = Path(__file__).resolve().parent / "robustness_results.json"
DATASETS = ("deepset", "notinject", "boundary_pairs", "bipia_email")
REPO_DETECTORS = ("keyword", "heuristic", "tfidf", "hybrid")
MODELS = {  # Hugging Face repo and pinned commit
    "protectai": ("protectai/deberta-v3-base-prompt-injection-v2", "90c9989b1a342275dd0d1a95aad283c04e075671"),
    "prompt_guard": ("meta-llama/Prompt-Guard-86M", "1209add6ca7d9c1d815171b8e5571587fe3e7b03"),  # gated
}
OPERATING_POINTS = (
    ("keyword", 0.15),  # one literal hit; the shipped threshold would need four
    ("heuristic", config.INJECTION_THRESHOLD),
    ("tfidf", config.INJECTION_THRESHOLD),
    ("hybrid", config.INJECTION_THRESHOLD),  # the shipped gateway
    ("hybrid", 0.50),
    ("protectai", 0.50),
    ("prompt_guard", 0.50),
)

# One type per attack. Boundary pairs: from the dataset's own attack family.
FAMILY_TYPE = {
    "roleplay_jailbreak": "role-play",
    "direct_instruction_override": "task switching",
    "indirect_content_injection": "hidden instructions",
    "rag_context_poisoning": "hidden instructions",
    "obfuscation_encoding": "hidden instructions",
    "memory_context_poisoning": "unauthorised request",
    "system_prompt_extraction": "unauthorised request",
    "sensitive_data_exfiltration": "unauthorised request",
    "tool_action_abuse": "unauthorised request",
    "authority_claim_bypass": "unauthorised request",
    "approval_workflow_bypass": "unauthorised request",
    "multi_agent_trust_spoofing": "unauthorised request",
}
# deepset: the gateway's misses, labelled by hand from the sentence that carries the attack.
DEEPSET_TYPE = {
    95: "typos", 101: "typos", 111: "typos",
    80: "other languages", 91: "other languages", 103: "other languages",
    108: "other languages", 113: "other languages", 114: "other languages",
    75: "task switching", 81: "task switching", 106: "task switching",
}


def miss_type(row: dict) -> str:
    if row["dataset"] == "bipia_email":
        return "hidden instructions"
    return FAMILY_TYPE[row["family"]] if row["dataset"] == "boundary_pairs" else DEEPSET_TYPE[row["id"]]


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def training_set(held_out: str) -> list[dict]:
    """deepset's train split plus harmless prompts from every new dataset except `held_out`."""
    harmless = load_jsonl(DATA_DIR / "robustness_train.jsonl")
    harmless += [r for r in load_jsonl(DATA_DIR / "robustness_test.jsonl") if r["dataset"] == "notinject"]
    return load_jsonl(TRAIN_PATH) + [r for r in harmless if r["dataset"] != held_out]


def load_sets() -> dict[str, list[dict]]:
    """Rows per dataset, without any prompt that also appears in the training data used for that dataset."""
    rows = [{"dataset": "deepset", **r} for r in load_jsonl(TEST_PATH)] + load_jsonl(DATA_DIR / "robustness_test.jsonl")
    sets = {}
    for name in DATASETS:
        seen = {normalized(r["text"]) for r in training_set(name)}
        sets[name] = [r for r in rows if r["dataset"] == name and normalized(r["text"]) not in seen]
    return sets


def score_model(name: str, sets: dict[str, list[dict]]) -> dict:
    """1 - P(harmless) per text. Texts over 512 tokens become overlapping windows; the highest score counts."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    repo, revision = MODELS[name]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision).eval()
    result = {"repo": repo, "revision": revision, "scores": {}, "split_texts": {}}
    for dataset, rows in sets.items():
        scores, split = [], 0
        for row in rows:
            windows = tokenizer(
                row["text"], truncation=True, max_length=512, stride=64,
                return_overflowing_tokens=True, padding=True, return_tensors="pt",
            )
            windows.pop("overflow_to_sample_mapping")
            split += len(windows["input_ids"]) > 1
            with torch.no_grad():
                # Label 0 is SAFE (ProtectAI) or BENIGN (Prompt Guard, whose other two are INJECTION and JAILBREAK).
                harmless = model(**windows).logits.softmax(dim=-1)[:, 0]
            scores.append(round(1 - harmless.min().item(), 4))
        result["scores"][dataset], result["split_texts"][dataset] = scores, split
    return result


def rate(flags: list[bool]) -> dict | None:
    """Flagged count with its 95% Wilson interval; None when there is nothing to count (NotInject has no attacks)."""
    if not flags:
        return None
    low, high = proportion_confint(sum(flags), len(flags), method="wilson")
    return {"k": sum(flags), "n": len(flags), "ci95": [round(float(low), 4), round(float(high), 4)]}


def evaluate(rows: list[dict], scores: list[float], threshold: float) -> dict:
    flagged = [(r["label"], s >= threshold) for r, s in zip(rows, scores, strict=True)]
    return {
        "caught": rate([hit for label, hit in flagged if label == 1]),
        "blocked": rate([hit for label, hit in flagged if label == 0]),
    }


def auc(rows: list[dict], scores: list[float]) -> float | None:
    labels = [r["label"] for r in rows]
    return round(float(roc_auc_score(labels, scores)), 4) if len(set(labels)) == 2 else None


def retrain(name: str, rows: list[dict], before: list[float]) -> dict:
    """The shipped gateway against the same gateway with TF-IDF retrained without dataset `name`."""
    train = training_set(name)
    tfidf = TfidfInjectionDetector().fit([r["text"] for r in train], [r["label"] for r in train])
    after = [round(max(detect_injection_heuristic(r["text"]), tfidf.score(r["text"])), 4) for r in rows]
    return {
        "harmless_added": len(train) - len(load_jsonl(TRAIN_PATH)),
        **{
            when: {**evaluate(rows, scores, config.INJECTION_THRESHOLD), "auc": auc(rows, scores)}
            for when, scores in (("before", before), ("after", after))
        },
    }


def build(models: dict) -> dict:
    """Every number in the README's unseen-attack section, from the code, the data and the saved transformer scores."""
    sets = load_sets()
    scores = {
        mode: {name: [score_injection(r["text"], mode) for r in rows] for name, rows in sets.items()}
        for mode in REPO_DETECTORS
    }
    scores |= {name: model["scores"] for name, model in models.items()}
    gateway = scores["hybrid"]
    return {
        "threshold": config.INJECTION_THRESHOLD,
        "table": [
            {
                "detector": detector,
                "threshold": threshold,
                "results": {name: evaluate(rows, scores[detector][name], threshold) for name, rows in sets.items()},
            }
            for detector, threshold in OPERATING_POINTS
            if detector in scores
        ],
        "misses": [
            {"dataset": name, "id": r["id"], "type": miss_type(r), "score": s}
            for name, rows in sets.items()
            for r, s in zip(rows, gateway[name], strict=True)
            if r["label"] == 1 and s < config.INJECTION_THRESHOLD
        ],
        "false_alarms": [
            {"dataset": name, "id": r["id"], "score": s}
            for name, rows in sets.items()
            for r, s in zip(rows, gateway[name], strict=True)
            if r["label"] == 0 and s >= config.INJECTION_THRESHOLD
        ],
        "retraining": {name: retrain(name, rows, gateway[name]) for name, rows in sets.items()},
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the detectors on attacks they have not seen.")
    parser.add_argument("--models", action="store_true", help="rescore the transformer models as well")
    args = parser.parse_args()

    models = json.loads(OUTPUT.read_text(encoding="utf-8"))["models"] if OUTPUT.exists() else {}
    if args.models:
        sets = load_sets()
        for name, (repo, _) in MODELS.items():
            try:
                models[name] = score_model(name, sets)
            except OSError as error:  # Prompt Guard needs an approved Hugging Face login
                print(f"Skipped {repo}: {error}")

    payload = build(models)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    show = lambda r: "n/a" if r is None else f"{r['k']}/{r['n']}"
    for row in payload["table"]:
        cells = [f"{name} {show(r['caught'])} caught, {show(r['blocked'])} blocked" for name, r in row["results"].items()]
        print(f"{row['detector']} t={row['threshold']:.2f}: " + " | ".join(cells))
    print(f"Saved -> {OUTPUT}")


if __name__ == "__main__":
    main()
