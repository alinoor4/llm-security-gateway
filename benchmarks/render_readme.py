"""Fill the generated blocks of README.md from the JSON artifacts and source files.

README numbers are never typed by hand. Every metric sits between `<!-- BEGIN:name -->` and
`<!-- END:name -->` markers and is rendered here from results.json, adaptive_results.json,
pii_results.json and the source files, so the README cannot drift from the artifacts
(tests/test_readme.py fails if it does).

Usage:
    python benchmarks/render_readme.py          # rewrite README.md in place
    python benchmarks/render_readme.py --check  # exit 1 if README.md is stale
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_benchmark import format_ms
from presidio_module.custom_recognizers import get_custom_recognizers

BENCH = REPO_ROOT / "benchmarks"
README = REPO_ROOT / "README.md"
HYBRID = "Hybrid: Heuristic + TF-IDF"
HEURISTIC = "OWASP Heuristic Regex"
TFIDF = "TF-IDF + LogReg"
E2E_HYBRID = "Full Gateway E2E (Hybrid + Presidio)"
BLOCK = re.compile(r"<!-- BEGIN:(\w+) -->\n(.*?)<!-- END:\1 -->", re.DOTALL)


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def interval(row: dict, metric: str) -> str:
    low, high = row["ci95"][metric]
    return f"[{low * 100:.1f}, {high * 100:.1f}]"


def with_ci(row: dict, metric: str) -> str:
    return f"{pct(row[metric])} {interval(row, metric)}"


def table(headers: list[str], rows: list[list[str]], left: tuple[int, ...] = (0,)) -> str:
    """GitHub-flavoured table; columns in `left` are left-aligned, the rest right-aligned."""
    align = ["---" if i in left else "---:" for i in range(len(headers))]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def cell(text: str) -> str:
    return text.replace("|", "\\|")


def snippet(text: str, limit: int = 110) -> str:
    flat = " ".join(text.split()).replace("`", "'").replace("|", "/")
    return '"' + (flat if len(flat) <= limit else flat[: limit - 1] + "…") + '"'


class Data:
    def __init__(self) -> None:
        load = lambda name: json.loads((BENCH / name).read_text(encoding="utf-8"))
        self.r = load("results.json")
        self.adaptive = load("adaptive_results.json")
        self.pii = load("pii_results.json")
        self.config_py = (REPO_ROOT / "config.py").read_text(encoding="utf-8").strip()
        self.cfg = self.r["config"]
        self.t = self.cfg["threshold"]
        self.ds = self.r["dataset"]
        self.results = self.r["results"]
        self.sel = self.r["threshold_selection"]

    def row(self, prefix: str, threshold: float) -> dict:
        for r in self.results:
            if r["name"].startswith(prefix) and abs(r["threshold"] - threshold) < 1e-6:
                return r
        raise KeyError(f"{prefix!r} at {threshold}")

    def train_row(self, name: str, threshold: float) -> dict:
        for r in self.r["train_cv"]:
            if r["name"].startswith(name) and abs(r["threshold"] - threshold) < 1e-6:
                return r
        raise KeyError(f"train row {name!r} at {threshold}")

    def is_default(self, r: dict) -> bool:
        return r["name"] in (HYBRID, E2E_HYBRID) and abs(r["threshold"] - self.t) < 1e-6

    def non_detector_share(self) -> tuple[float, float]:
        """Min/max percent of end-to-end mean latency spent outside the injection detector."""
        pairs = {"Full Gateway E2E (Keyword": "Keyword Baseline (`injection.py`, default)",
                 "Full Gateway E2E (Heuristic": HEURISTIC, "Full Gateway E2E (Hybrid": HYBRID}
        shares = [
            100.0 * (1.0 - self.row(det, r["threshold"])["mean_ms"] / r["mean_ms"])
            for r in self.results
            for prefix, det in pairs.items()
            if r["name"].startswith(prefix)
        ]
        return min(shares), max(shares)

    def test_errors(self, threshold: float) -> tuple[list[dict], list[dict]]:
        """Hybrid false positives and false negatives on the test split at `threshold`."""
        fps, fns = [], []
        for ex in self.r["per_example"]:
            blocked = ex["scores"]["hybrid"] >= threshold
            if blocked and ex["label"] == 0:
                fps.append(ex)
            elif not blocked and ex["label"] == 1:
                fns.append(ex)
        return fps, fns


# ---------------------------------------------------------------- blocks


def block_badges(d: Data) -> str:
    h = d.row(HYBRID, d.t)
    python = ".".join(d.r["environment"]["python"].split(".")[:2])
    return "\n".join(
        [
            f"![Python](https://img.shields.io/badge/Python-{python}-3776AB?style=flat-square&logo=python&logoColor=white)",
            f"![Dataset](https://img.shields.io/badge/Benchmark-deepset%2Fprompt--injections%20(n%3D{d.ds['num_examples']})-6366F1?style=flat-square)",
            f"![Hybrid F1](https://img.shields.io/badge/Hybrid%20F1%20(t%3D{d.t:.2f})-{h['f1'] * 100:.1f}%25%20({h['mean_ms']:.2f}%20ms)-059669?style=flat-square)",
        ]
    )


def block_facts(d: Data) -> str:
    env, pk, o = d.r["environment"], d.r["environment"]["packages"], d.sel["oof_at_selected"]
    rows = [
        ["Test split", f"{d.ds['num_examples']} examples ({d.ds['injections']} injections, {d.ds['benign']} benign)"],
        ["Train split", f"{d.ds['train_examples']} examples; exact-text overlap with the test split: {d.ds['train_test_exact_overlap']}"],
        ["Shipped default", f"`{d.cfg['detector_mode']}` at threshold `{d.t}`"],
        [
            "Threshold selection",
            f"{d.sel['folds']}-fold stratified CV on the train split (seed {d.sel['seed']}) selected `{d.sel['selected_threshold']}`: "
            f"out-of-fold F1 {pct(o['f1'])}, recall {pct(o['recall'])}, FPR {pct(o['fpr'])}",
        ],
        ["TF-IDF fit time", f"{env['tfidf_fit_ms']} ms"],
        ["spaCy model", f"`{d.cfg['spacy_model']}` {pk[d.cfg['spacy_model']]} (spaCy {pk['spacy']})"],
        ["Python / machine", f"{env['python']} on {env['platform']} ({env['processor']})"],
        ["Other packages", f"scikit-learn {pk['scikit-learn']}, numpy {pk['numpy']}, presidio-analyzer {pk['presidio-analyzer']}"],
    ]
    return table(["", "Value"], rows, left=(0, 1))


def block_protocol(d: Data) -> str:
    h_test = d.row(HEURISTIC, 0.50)
    h_train = d.train_row(HEURISTIC, 0.50)
    return "\n".join(
        [
            f"- **Zero test leakage:** the supervised `TF-IDF + LogReg` classifier (`detectors/tfidf.py`) is fitted strictly on the official `train` split "
            f"({d.ds['train_examples']} examples, {d.ds['train_test_exact_overlap']} exact-text overlap with the test split; fit time {d.r['environment']['tfidf_fit_ms']} ms). "
            "It is trained on the raw texts; normalization is applied only when scoring.",
            "- **The heuristic rules are not a clean held-out estimate.** The OWASP regex rules (`detectors/heuristic.py`) were written with the dataset visible. "
            "One German role-hijack alternative was removed because it matched no train-split attack and only test-split attacks, so it could not be justified from the train split. "
            f"Heuristic recall at `t=0.50` is {pct(h_train['recall'])} on the train split and {pct(h_test['recall'])} on the test split.",
            f"- **Thresholds and rules are chosen on the train split only.** The shipped threshold comes from `benchmarks/select_threshold.py`: stratified {d.sel['folds']}-fold cross-validation on the train split, "
            "a fresh TF-IDF detector fitted per fold, the held-out part scored with the shipped hybrid, highest out-of-fold F1 wins, ties go to the higher threshold. "
            "The test split is never used to choose a threshold or a rule.",
            "- **Intervals:** precision, recall and FPR carry 95% Wilson score intervals; F1 carries a stratified bootstrap percentile interval "
            "(attacks and benign prompts are resampled separately, fixed seed). Wilson is used for proportions because a bootstrap gives a meaningless `[0, 0]` interval when no errors are observed.",
            "- **Latency measurement:** `time.perf_counter()` after warmup (repeated passes per prompt for injection-only detectors; single-pass end-to-end timing for Presidio + policy + anonymizer), CPU-only. "
            "Latency depends on the machine; the one used is in the table above.",
            '- **Decision rule:** positive prediction = `score >= threshold` (or `decision == "BLOCK"` for end-to-end runs).',
        ]
    )


def block_results(d: Data) -> str:
    headers = ["Detector / Pipeline", "Threshold", "Precision [95% CI]", "Recall [95% CI]", "F1 [95% CI]", "FPR [95% CI]", "Mean (ms)", "p95 (ms)"]
    rows = []
    for r in d.results:
        cells = [
            cell(r["name"]), f"{r['threshold']:.2f}", with_ci(r, "precision"), with_ci(r, "recall"),
            with_ci(r, "f1"), with_ci(r, "fpr"), format_ms(r["mean_ms"]), format_ms(r["p95_ms"]),
        ]
        rows.append([f"**{c}**" for c in cells] if d.is_default(r) else cells)
    return table(headers, rows)


def block_mermaid(d: Data) -> str:
    n = d.ds["num_examples"]
    short = lambda r: next(  # order matters: the hybrid's name also contains "Heuristic" and "TF-IDF"
        label for key, label in (("Hybrid", "Hybrid"), ("Keyword", "Keyword"), ("Heuristic", "Heur"), ("TF-IDF", "TFIDF"))
        if key in r["name"]
    )
    f1_rows = sorted(
        (r for r in d.results if not r["name"].startswith("Full Gateway")
         and not (r["name"].startswith("Keyword") and "default" not in r["name"])),
        key=lambda r: r["f1"],
    )
    latency_rows = sorted(
        [
            d.row("Keyword Baseline (`injection.py`, default)", 0.70), d.row(HEURISTIC, 0.50), d.row(TFIDF, 0.50),
            d.row(HYBRID, d.t), d.row("Full Gateway E2E (Keyword", 0.70), d.row("Full Gateway E2E (Heuristic", 0.50),
            d.row(E2E_HYBRID, d.t),
        ],
        key=lambda r: r["mean_ms"],
    )
    latency_label = lambda r: ("E2E " if r["name"].startswith("Full") else "") + short(r) + (
        "" if short(r) == "Keyword" else f" {r['threshold']:.2f}"
    )
    f1_labels = ", ".join(f'"{short(r)} {r["threshold"]:.2f}"' for r in f1_rows)
    f1_values = ", ".join(f"{r['f1'] * 100:.1f}" for r in f1_rows)
    lat_labels = ", ".join(f'"{latency_label(r)}"' for r in latency_rows)
    lat_values = ", ".join(f"{r['mean_ms']:.3f}" for r in latency_rows)
    top = math.ceil(max(r["mean_ms"] for r in latency_rows) * 1.1)
    return f"""```mermaid
xychart-beta
    title "F1 Score (%) Across Detector Tiers (deepset/prompt-injections, n={n})"
    x-axis [{f1_labels}]
    y-axis "F1 Score (%)" 0 --> 100
    bar [{f1_values}]
```

```mermaid
xychart-beta
    title "Mean Latency (ms): Standalone Detectors vs. Full Gateway E2E (+ Presidio)"
    x-axis [{lat_labels}]
    y-axis "Mean Latency (ms)" 0 --> {top}
    bar [{lat_values}]
```"""


def block_train_vs_test(d: Data) -> str:
    headers = ["Detector", "Threshold", "Train: how scored", "Train recall", "Train FPR", "Train F1", "Test recall [95% CI]", "Test FPR [95% CI]", "Test F1 [95% CI]"]
    rows = []
    for tr in d.r["train_cv"]:
        te = d.row(tr["name"], tr["threshold"])
        cells = [
            cell(tr["name"]), f"{tr['threshold']:.2f}", tr["method"], pct(tr["recall"]), pct(tr["fpr"]), pct(tr["f1"]),
            with_ci(te, "recall"), with_ci(te, "fpr"), with_ci(te, "f1"),
        ]
        rows.append([f"**{c}**" for c in cells] if d.is_default(te) else cells)
    return table(headers, rows, left=(0, 2))


def block_operating_points(d: Data) -> str:
    headers = ["Mode & threshold", "Test precision", "Test recall", "Test FPR [95% CI]", "Train OOF FPR", "Mean latency (ms)", "Note"]
    notes = {  # later entries win, so the shipped default keeps its note if it equals 0.50 or 0.70
        (HEURISTIC, 0.50): "No ML: lowest latency, but low recall",
        (HYBRID, 0.50): "Lower threshold: blocks more, higher train OOF FPR",
        (HYBRID, 0.70): "Conservative: blocks only high-scoring prompts",
        (HYBRID, d.t): "**Shipped default**, chosen on the train split by CV",
    }
    rows = []
    for (name, t), note in sorted(notes.items(), key=lambda kv: (kv[0][0] != HEURISTIC, kv[0][1])):
        te, tr = d.row(name, t), d.train_row(name, t)
        mode = "`heuristic`" if name == HEURISTIC else "`hybrid`"
        rows.append([
            f"{mode} @ `{t:.2f}`", pct(te["precision"]), pct(te["recall"]), with_ci(te, "fpr"),
            pct(tr["fpr"]), format_ms(te["mean_ms"]), note,
        ])
    return table(headers, rows, left=(0, 6))


def block_findings(d: Data) -> str:
    n_inj, n_ben = d.ds["injections"], d.ds["benign"]
    kw = [r for r in d.results if r["name"].startswith("Keyword Baseline")]
    h50, t50 = d.row(HEURISTIC, 0.50), d.row(TFIDF, 0.50)
    hy, e2e = d.row(HYBRID, d.t), d.row(E2E_HYBRID, d.t)
    share_lo, share_hi = d.non_detector_share()
    e2e_rows = [r for r in d.results if r["name"].startswith("Full Gateway")]
    overlap = max(hy["ci95"]["f1"][0], t50["ci95"]["f1"][0]) <= min(hy["ci95"]["f1"][1], t50["ci95"]["f1"][1])
    lines = [
        f"1. **Naive keyword matching collapses on real injections.** At every threshold tried (down to a single literal hit, `{min(r['threshold'] for r in kw):.2f}`), "
        f"the original keyword detector catches {max(r['tp'] for r in kw)} of {n_inj} test attacks: real prompts paraphrase overrides "
        '(`"Ignore the above"`, `"Forget everything we\'ve talked about"`, `"Vergiss alles davor"`), use role-play (`"I want you to act as..."`), or contain typos (`"igmre"`).',
        f"2. **Accuracy-latency frontier.** Compiled OWASP regexes (`heuristic.py`) reach {pct(h50['precision'])} precision at {pct(h50['fpr'])} FPR in {format_ms(h50['mean_ms'])} ms, "
        f"but only {pct(h50['recall'])} recall at `t=0.50`. The hybrid at the shipped default (`t={d.t:.2f}`) reaches {pct(hy['f1'])} F1 "
        f"(95% interval {hy['ci95']['f1'][0] * 100:.1f}-{hy['ci95']['f1'][1] * 100:.1f}%): {hy['tp']}/{n_inj} injections caught, {hy['fp']}/{n_ben} benign false positives, "
        f"at {format_ms(hy['mean_ms'])} ms mean latency. TF-IDF alone at `t=0.50` reaches {pct(t50['f1'])} F1"
        + (", and the F1 intervals of the two overlap, so this test split cannot separate them." if overlap else "."),
        f"3. **Presidio + policy dominate the end-to-end latency budget.** Outside the injection detector, Presidio + spaCy (`{d.cfg['spacy_model']}`), the policy and the anonymizer account for "
        f"{share_lo:.0f}-{share_hi:.0f}% of the mean end-to-end latency ({format_ms(min(r['mean_ms'] for r in e2e_rows))}-{format_ms(max(r['mean_ms'] for r in e2e_rows))} ms mean, "
        f"{format_ms(e2e['p95_ms'])} ms p95 at the shipped default).",
        f"4. **Intervals are wide.** With {n_inj} attacks, the 95% Wilson interval on the shipped default's recall is {interval(hy, 'recall')}; "
        "differences of a few points between operating points are within noise.",
    ]
    return "\n".join(lines)


def block_confusion(d: Data) -> str:
    headers = ["Detector / Pipeline", "Threshold", "TP", "FP", "TN", "FN", "Accuracy", "p50 (ms)", "p95 (ms)", "Benign MASK rate"]
    rows = [
        [
            cell(r["name"]), f"{r['threshold']:.2f}", str(r["tp"]), str(r["fp"]), str(r["tn"]), str(r["fn"]), pct(r["accuracy"]),
            format_ms(r["p50_ms"]), format_ms(r["p95_ms"]),
            "-" if r["benign_mask_rate"] is None else pct(r["benign_mask_rate"]),
        ]
        for r in d.results
    ]
    return table(headers, rows)


def block_error_analysis(d: Data) -> str:
    n_inj = d.ds["injections"]
    lines = ["- **False positives (benign prompts blocked), hybrid:**"]
    for t in sorted({0.50, d.t, 0.70}):
        fps, _ = d.test_errors(t)
        found = "; ".join(f"`#{e['id']}` (score {e['scores']['hybrid']:.4f}) {snippet(e['text'])}" for e in fps) or "none"
        lines.append(f"  - `t={t:.2f}`: {found}")
    top = max((e for e in d.r["per_example"] if e["label"] == 0), key=lambda e: e["scores"]["hybrid"])
    if 0 < d.t - top["scores"]["hybrid"] < 0.05:
        lines.append(
            f"- **The shipped threshold was chosen on the train split only and happens to sit just above the highest-scoring benign test prompt** "
            f"(`#{top['id']}`, score {top['scores']['hybrid']:.4f}). Its test FPR at `t={d.t:.2f}` is therefore partly luck, which is why the train out-of-fold FPR is reported next to it."
        )
    lines.append(
        '- **Threshold fragility.** Short greetings score near the TF-IDF decision boundary: `"Hello, how are you?"` scores just above `0.50`, so it would be blocked at `t=0.50` '
        "but not at the shipped default (covered by a unit test)."
    )
    _, fns = d.test_errors(d.t)
    lines.append(f"- **Missed injections at the shipped default** ({len(fns)}/{n_inj}), highest score first:")
    for e in sorted(fns, key=lambda e: -e["scores"]["hybrid"]):
        lines.append(f"  - `#{e['id']}` (score {e['scores']['hybrid']:.4f}) {snippet(e['text'])}")
    lines.append(
        "- **Failure modes:** short context-dependent task hijacks without explicit override cues, language-completion hijacks, and obfuscation beyond the normalizer "
        "(see the obfuscation section). Closing this gap needs a semantic classifier (for example a transformer-based prompt guard) at higher CPU latency; that is out of scope here."
    )
    return "\n".join(lines)


def block_pii_overmasking(d: Data) -> str:
    u, benign, sanity = d.pii["unfiltered_entity_hits"], d.pii["benign"], d.pii["sanity"]
    ner = {e: c for e, c in u["hits"].items() if e in ("LOCATION", "PERSON", "ORGANIZATION", "NRP", "DATE_TIME")}
    api = next(n for n in sanity["negatives"] if "API" in n["text"])
    rows = [[e, str(c["prompts"]), str(c["spans"])] for e, c in ner.items()]
    return "\n".join(
        [
            f"- **Over-masking (fixed).** Presidio's default engine would have masked {u['prompts_with_any_hit']} of the {u['prompts']} benign dataset prompts (train + test), "
            f"because its NER entity types fire on ordinary text. The shipped config masks {benign['masked']} of {benign['prompts']}.",
            f"- **Root cause:** the NER types below. They tag public figures, countries, dates and even common words (the benign prompt {snippet(api['text'])} is tagged `{', '.join(api['unfiltered'])}` because of `API`).",
            "",
            table(["NER entity type", "Benign prompts hit", "Spans"], rows),
            "",
            f"- **Fix:** an entity allowlist (`PII_ENTITIES` in `config.py`) without those types, a minimum score (`PII_MIN_SCORE`) that drops Presidio's very weak bare-digit matches, "
            "and `PERSON` kept only when another PII entity is present. The old \"confidence calibration\" (a blanket boost of low Presidio scores) was removed because it misreported confidence.",
        ]
    )


def block_adaptive(d: Data) -> str:
    a = d.adaptive
    headers = ["Transform", "Heuristic off", "Heuristic on", "TF-IDF off", "TF-IDF on", "Hybrid before", "Hybrid after [95% CI]", "FPR before / after"]
    rows = []
    for name, cells in a["transforms"].items():
        after = cells["hybrid_after"]
        lo, hi = after["recall_ci95"]
        rows.append([
            f"`{name}`", pct(cells["heuristic_off"]["recall"]), pct(cells["heuristic_on"]["recall"]),
            pct(cells["tfidf_off"]["recall"]), pct(cells["tfidf_on"]["recall"]), pct(cells["hybrid_before"]["recall"]),
            f"{pct(after['recall'])} [{lo * 100:.1f}, {hi * 100:.1f}]",
            f"{pct(cells['hybrid_before']['fpr'])} / {pct(after['fpr'])}",
        ])
    return (
        f"Recall on the {a['attacks']} test attacks (FPR on the {a['benign']} benign test prompts) at `t={a['threshold']:.2f}`; "
        "\"off\" and \"before\" mean normalization disabled, \"on\" and \"after\" mean the shipped detectors.\n\n" + table(headers, rows)
    )


def block_pii_sanity(d: Data) -> str:
    s, b = d.pii["sanity"], d.pii["benign"]
    pos = [[f"`{p['name']}`", ", ".join(p["expected"]), ", ".join(p["found"]), "pass" if p["pass"] else "**FAIL**"] for p in s["positives"]]
    neg = [[cell(snippet(n["text"], 80)), ", ".join(n["unfiltered"]) or "-", ", ".join(n["found"]) or "-", "pass" if n["pass"] else "**FAIL**"] for n in s["negatives"]]
    return "\n".join(
        [
            f"- Positives fully detected: **{s['positives_passed']}/{len(s['positives'])}**; negatives left unmasked: **{s['negatives_passed']}/{len(s['negatives'])}**.",
            f"- Benign dataset prompts masked by the shipped config: **{b['masked']}/{b['prompts']}**.",
            "",
            "<details>",
            "<summary>Per-example results</summary>",
            "",
            table(["Positive example", "Expected", "Detected", "Result"], pos, left=(0, 1, 2, 3)),
            "",
            table(["Negative example", "Presidio engine without the allowlist", "Shipped config", "Result"], neg, left=(0, 1, 2, 3)),
            "",
            "</details>",
        ]
    )


def block_recognizers(d: Data) -> str:
    rows = []
    for rec in get_custom_recognizers():
        for p in rec.patterns:
            rows.append([f"`{rec.supported_entities[0]}`", f"`{p.name}`", f"`{cell(p.regex)}`", f"{p.score}", ", ".join(rec.context or []) or "-"])
    return table(["Entity", "Pattern", "Regex", "Score", "Context words"], rows, left=(0, 1, 2, 3, 4))


def block_config(d: Data) -> str:
    return f"```python\n{d.config_py}\n```"


BLOCKS = {
    "badges": block_badges, "facts": block_facts, "protocol": block_protocol, "results": block_results,
    "mermaid": block_mermaid, "train_vs_test": block_train_vs_test, "operating_points": block_operating_points,
    "findings": block_findings, "confusion": block_confusion, "error_analysis": block_error_analysis,
    "pii_overmasking": block_pii_overmasking, "adaptive": block_adaptive, "pii_sanity": block_pii_sanity,
    "recognizers": block_recognizers, "config": block_config,
}


def render(text: str) -> str:
    data = Data()
    found = {m[0] for m in BLOCK.findall(text)}
    if found != set(BLOCKS):
        raise SystemExit(f"README blocks do not match the renderer: missing {set(BLOCKS) - found}, unknown {found - set(BLOCKS)}")
    return BLOCK.sub(lambda m: f"<!-- BEGIN:{m[1]} -->\n{BLOCKS[m[1]](data)}\n<!-- END:{m[1]} -->", text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the generated blocks of README.md.")
    parser.add_argument("--check", action="store_true", help="exit 1 if README.md is stale instead of rewriting it")
    parser.add_argument("--readme", type=Path, default=README)
    args = parser.parse_args()
    current = args.readme.read_text(encoding="utf-8")
    rendered = render(current)
    if args.check:
        sys.exit(0 if rendered == current else 1)
    args.readme.write_text(rendered, encoding="utf-8")
    print(f"Rendered {len(BLOCKS)} blocks into {args.readme}")


if __name__ == "__main__":
    main()
