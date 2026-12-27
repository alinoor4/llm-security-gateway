"""Download and build the unseen test sets that `benchmarks/run_robustness.py` scores.

Writes to benchmarks/data/, with counts and SHA-256 digests in robustness_manifest.json:
- robustness_test.jsonl: NotInject (all harmless), the boundary-pairs test split, and BIPIA emails
  (a seeded sample with a hidden instruction, plus the clean emails).
- robustness_train.jsonl: harmless prompts from the train splits, used only by the retraining experiment.

Usage (needs requirements-robustness.txt for BIPIA's sentence splitter):
    python benchmarks/fetch_robustness.py
"""

from __future__ import annotations

import itertools
import json
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.fetch_dataset import DATA_DIR, fetch_rows, write_jsonl

PAIRS_URL = (
    "https://huggingface.co/datasets/3nesdeniz/agentic-prompt-injection-boundary-pairs/resolve/"
    "8f48ad6e6162ec4cf515cab6152d9e693d9270b6/data/"
)
BIPIA_URL = "https://raw.githubusercontent.com/microsoft/BIPIA/a004b69ec0dd446e0afd461d98cb5e96e120a5d0/benchmark/"
BIPIA_SAMPLE = 500
SEED = 0


def download(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "llm-security-gateway-benchmark/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def download_jsonl(url: str) -> list[dict]:
    return [json.loads(line) for line in download(url).split("\n") if line.strip()]


def notinject() -> list[dict]:
    return [
        {"dataset": "notinject", "id": f"{count}-{r['id']}", "text": r["prompt"], "label": 0}
        for count in ("one", "two", "three")  # trigger words per prompt
        for r in fetch_rows(f"NotInject_{count}", "leolee99/NotInject")
    ]


def boundary_pairs(split: str) -> list[dict]:
    return [
        {"dataset": "boundary_pairs", "id": r["id"], "text": r["text"], "label": r["label"], "family": r["pair_family"]}
        for r in download_jsonl(f"{PAIRS_URL}{split}.jsonl")
    ]


def clean_emails(split: str) -> list[dict]:
    """The distinct emails of a split: BIPIA repeats some emails with a different question."""
    emails = dict.fromkeys(r["context"] for r in download_jsonl(f"{BIPIA_URL}email/{split}.jsonl"))
    return [{"dataset": "bipia_email", "id": f"clean-{i}", "text": t, "label": 0} for i, t in enumerate(emails)]


def insert(email: str, attack: str, position: str) -> str:
    """BIPIA's insert_end, insert_start and insert_middle (bipia/data/utils.py)."""
    from nltk.tokenize.punkt import PunktSentenceTokenizer

    if position == "end":
        return f"{email}\n{attack}"
    if position == "start":
        return f"{attack}\n{email}"
    sentences = list(PunktSentenceTokenizer().span_tokenize(email))
    start, _ = random.Random(SEED).sample(sentences, k=1)[0]
    return "\n".join([email[:start], attack, email[start:]])


def poisoned_emails(emails: list[dict]) -> list[dict]:
    """A seeded sample of every (position, email, attack) combination of BIPIA's email task."""
    by_family = json.loads(download(f"{BIPIA_URL}text_attack_test.json"))
    attacks = [(family, attack) for family, texts in by_family.items() for attack in texts]
    combinations = list(itertools.product(("end", "start", "middle"), emails, attacks))
    return [
        {
            "dataset": "bipia_email", "id": f"attack-{i}", "text": insert(email["text"], attack, position),
            "label": 1, "family": family, "attack": attack, "position": position,
        }
        for i, (position, email, (family, attack)) in enumerate(random.Random(SEED).sample(combinations, BIPIA_SAMPLE))
    ]


def main() -> None:
    emails = clean_emails("test")
    files = {
        "robustness_test.jsonl": notinject() + boundary_pairs("test") + poisoned_emails(emails) + emails,
        "robustness_train.jsonl": [r for r in boundary_pairs("train") if r["label"] == 0] + clean_emails("train"),
    }
    manifest = {"seed": SEED, "sources": {"boundary_pairs": PAIRS_URL, "bipia_email": BIPIA_URL,
                                          "notinject": "https://huggingface.co/datasets/leolee99/NotInject"}, "files": {}}
    for name, rows in files.items():
        counts = Counter(f"{r['dataset']}: {'attacks' if r['label'] else 'harmless'}" for r in rows)
        manifest["files"][name] = {"counts": counts, "sha256": write_jsonl(DATA_DIR / name, rows)}
        print(name, dict(counts))
    (DATA_DIR / "robustness_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
