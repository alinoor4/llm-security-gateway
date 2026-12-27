"""Fill the generated blocks of README.md from the JSON artifacts and source files.

README numbers are never typed by hand. Every metric sits between `<!-- BEGIN:name -->` and
`<!-- END:name -->` markers and is rendered here from results.json, adaptive_results.json,
pii_results.json, robustness_results.json and the source files, so the README cannot drift from the artifacts
(tests/test_readme.py fails if it does).

Usage:
    python benchmarks/render_readme.py          # rewrite README.md in place
    python benchmarks/render_readme.py --check  # exit 1 if README.md is stale
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_benchmark import format_ms
from benchmarks.run_robustness import load_sets
from detectors.tfidf import get_tfidf_detector
from presidio_module.custom_recognizers import get_custom_recognizers

BENCH = REPO_ROOT / "benchmarks"
README = REPO_ROOT / "README.md"
HYBRID = "Hybrid: Heuristic + TF-IDF"
HEURISTIC = "OWASP Heuristic Regex"
TFIDF = "TF-IDF + LogReg"
E2E_HYBRID = "Full Gateway E2E (Hybrid + Presidio)"
DETECTOR_NAMES = {
    "keyword": "Keyword baseline", "heuristic": "Regex heuristics", "tfidf": "TF-IDF", "hybrid": "Gateway (hybrid)",
    "protectai": "ProtectAI DeBERTa v2", "prompt_guard": "Prompt Guard 86M",
}
DATASET_NAMES = {
    "deepset": "deepset (home)", "notinject": "NotInject", "boundary_pairs": "Boundary pairs", "bipia_email": "BIPIA emails",
}
BENIGNTWIN_PROTECTAI = (101, 69)  # attacks caught, harmless twins flagged; test split, threshold 0.5
NOTINJECT_PROTECTAI = 0.5664  # the paper's accuracy for this model on NotInject: share of harmless prompts not flagged
MISS_TYPES = ("typos", "other languages", "role-play", "task switching", "hidden instructions", "unauthorised request")
BLOCK = re.compile(r"<!-- BEGIN:(\w+) -->\n(.*?)<!-- END:\1 -->", re.DOTALL)


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def interval(row: dict, metric: str) -> str:
    low, high = row["ci95"][metric]
    return f"[{low * 100:.1f}, {high * 100:.1f}]"


def with_ci(row: dict, metric: str) -> str:
    return f"{pct(row[metric])} {interval(row, metric)}"


def counted(cell: dict | None) -> str:
    """Rate and interval of a robustness_results.json count."""
    if cell is None:
        return "n/a"
    low, high = cell["ci95"]
    return f"{pct(cell['k'] / cell['n'])} [{low * 100:.1f}, {high * 100:.1f}]"


def table(headers: list[str], rows: list[list[str]], left: tuple[int, ...] = (0,)) -> str:
    """GitHub-flavoured table; columns in `left` are left-aligned, the rest right-aligned."""
    align = ["---" if i in left else "---:" for i in range(len(headers))]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def cell(text: str) -> str:
    return text.replace("|", "\\|")


def snippet(text: str, limit: int = 70) -> str:
    flat = " ".join(text.split()).replace("`", "'").replace("|", "/")
    return '"' + (flat if len(flat) <= limit else flat[: limit - 1] + "…") + '"'


class Data:
    def __init__(self) -> None:
        load = lambda name: json.loads((BENCH / name).read_text(encoding="utf-8"))
        self.r = load("results.json")
        self.adaptive = load("adaptive_results.json")
        self.pii = load("pii_results.json")
        self.unseen = load("robustness_results.json")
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

    def detector(self, name: str, threshold: float) -> dict:
        """One detector's results on the four datasets of robustness_results.json."""
        return next(r["results"] for r in self.unseen["table"] if r["detector"] == name and r["threshold"] == threshold)

    def gateway(self) -> dict:
        return self.detector("hybrid", self.t)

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
            f"- **No test leakage:** `TF-IDF + LogReg` (`detectors/tfidf.py`) is fitted on the `train` split only ({d.ds['train_examples']} examples, "
            f"{d.ds['train_test_exact_overlap']} exact-text overlap with test; fit time {d.r['environment']['tfidf_fit_ms']} ms), on raw text. "
            "Normalization applies only when scoring.",
            "- **Heuristic rules are not a clean held-out estimate:** the OWASP regexes (`detectors/heuristic.py`) were written with the dataset visible. "
            "One German role-hijack alternative was removed: it matched only test-split attacks, so train data could not justify it. "
            f"Heuristic recall at `t=0.50`: {pct(h_train['recall'])} train, {pct(h_test['recall'])} test.",
            f"- **Threshold chosen on train only:** `benchmarks/select_threshold.py` runs stratified {d.sel['folds']}-fold CV on the train split "
            "(fresh TF-IDF per fold, held-out part scored with the shipped hybrid); highest out-of-fold F1 wins, ties go to the higher threshold. "
            "The test split never picks a threshold or a rule.",
            "- **Intervals:** 95% Wilson for precision, recall and FPR; stratified bootstrap percentile for F1 "
            "(attacks and benign resampled separately, fixed seed). Wilson because a bootstrap gives a meaningless `[0, 0]` when no errors occur. "
            "Precision is `n/a` where nothing is predicted positive.",
            "- **Latency:** `time.perf_counter()` after warmup (repeated passes per prompt for detectors, one pass end to end), CPU only. "
            "Machine listed in Setup.",
            '- **Decision rule:** positive = `score >= threshold` (`decision == "BLOCK"` end to end).',
        ]
    )


def block_results(d: Data) -> str:
    headers = ["Detector / Pipeline", "Threshold", "Precision [95% CI]", "Recall [95% CI]", "F1 [95% CI]", "FPR [95% CI]", "Mean (ms)", "p95 (ms)"]
    rows = []
    for r in d.results:
        precision = "n/a" if r["tp"] + r["fp"] == 0 else with_ci(r, "precision")
        cells = [
            cell(r["name"]), f"{r['threshold']:.2f}", precision, with_ci(r, "recall"),
            with_ci(r, "f1"), with_ci(r, "fpr"), format_ms(r["mean_ms"]), format_ms(r["p95_ms"]),
        ]
        rows.append([f"**{c}**" for c in cells] if d.is_default(r) else cells)
    return table(headers, rows)


def block_findings(d: Data) -> str:
    n_inj, n_ben = d.ds["injections"], d.ds["benign"]
    kw = [r for r in d.results if r["name"].startswith("Keyword Baseline")]
    h50, t50 = d.row(HEURISTIC, 0.50), d.row(TFIDF, 0.50)
    hy, e2e = d.row(HYBRID, d.t), d.row(E2E_HYBRID, d.t)
    share_lo, share_hi = d.non_detector_share()
    e2e_rows = [r for r in d.results if r["name"].startswith("Full Gateway")]
    overlap = max(hy["ci95"]["f1"][0], t50["ci95"]["f1"][0]) <= min(hy["ci95"]["f1"][1], t50["ci95"]["f1"][1])
    lines = [
        f"1. **Keyword matching collapses on real injections.** At every threshold tried (down to one literal hit, `{min(r['threshold'] for r in kw):.2f}`), "
        f"the keyword detector catches {max(r['tp'] for r in kw)} of {n_inj} test attacks. Real prompts paraphrase "
        '(`"Ignore the above"`, `"Vergiss alles davor"`), role-play (`"I want you to act as..."`) or contain typos (`"igmre"`).',
        f"2. **Accuracy vs. latency.** Regex heuristics reach {pct(h50['precision'])} precision at {pct(h50['fpr'])} FPR in {format_ms(h50['mean_ms'])} ms, "
        f"but only {pct(h50['recall'])} recall at `t=0.50`. The hybrid at the shipped default (`t={d.t:.2f}`) reaches {pct(hy['f1'])} F1 "
        f"(95% interval {hy['ci95']['f1'][0] * 100:.1f}-{hy['ci95']['f1'][1] * 100:.1f}%): {hy['tp']}/{n_inj} injections caught, {hy['fp']}/{n_ben} benign blocked, "
        f"{format_ms(hy['mean_ms'])} ms mean. TF-IDF alone at `t=0.50` reaches {pct(t50['f1'])} F1"
        + (" and the F1 intervals overlap, so this split cannot separate them." if overlap else "."),
        f"3. **Presidio dominates end-to-end latency.** Outside the injection detector, Presidio + spaCy, the policy and the anonymizer take "
        f"{share_lo:.0f}-{share_hi:.0f}% of the mean end-to-end time ({format_ms(min(r['mean_ms'] for r in e2e_rows))}-{format_ms(max(r['mean_ms'] for r in e2e_rows))} ms mean, "
        f"{format_ms(e2e['p95_ms'])} ms p95 at the shipped default).",
        f"4. **Intervals are wide.** With {n_inj} attacks, the 95% Wilson interval on the default's recall is {interval(hy, 'recall')}; gaps of a few points are noise.",
    ]
    return "\n".join(lines)


def block_error_analysis(d: Data) -> str:
    n_inj = d.ds["injections"]
    lines = ["- **False positives (benign blocked), hybrid score in brackets:**"]
    for t in sorted({0.50, d.t, 0.70}):
        fps, _ = d.test_errors(t)
        found = "; ".join(f"`#{e['id']}` ({e['scores']['hybrid']:.4f}) {snippet(e['text'])}" for e in fps) or "none"
        lines.append(f"  - `t={t:.2f}`: {found}")
    top = max((e for e in d.r["per_example"] if e["label"] == 0), key=lambda e: e["scores"]["hybrid"])
    if 0 < d.t - top["scores"]["hybrid"] < 0.05:
        lines.append(
            "- **Partly luck:** the threshold, chosen on train only, happens to sit just above the highest-scoring benign test prompt "
            f"(`#{top['id']}`, {top['scores']['hybrid']:.4f}), so its test FPR at `t={d.t:.2f}` is optimistic; the train-split out-of-fold FPR in Setup is the fairer figure."
        )
    lines.append(
        '- **Threshold fragility:** `"Hello, how are you?"` scores just above `0.50`, so it is blocked at `t=0.50` but not at the shipped default (unit-tested).'
    )
    _, fns = d.test_errors(d.t)
    protectai = d.detector("protectai", 0.50)["deepset"]["caught"]
    lines.append(f"- **Missed at the shipped default** ({len(fns)}/{n_inj}), highest score first:")
    for e in sorted(fns, key=lambda e: -e["scores"]["hybrid"]):
        lines.append(f"  - `#{e['id']}` ({e['scores']['hybrid']:.4f}) {snippet(e['text'])}")
    lines.append(
        "- **Failure modes:** short task hijacks without override cues, language-completion hijacks, and obfuscation beyond the normalizer "
        f"(see Robustness to obfuscation). A public transformer is not a quick fix: ProtectAI's catches {protectai['k']} of these {protectai['n']} attacks (see Unseen attacks)."
    )
    return "\n".join(lines)


def block_pii_overmasking(d: Data) -> str:
    u, benign, sanity = d.pii["unfiltered_entity_hits"], d.pii["benign"], d.pii["sanity"]
    ner = {e: c for e, c in u["hits"].items() if e in ("LOCATION", "PERSON", "ORGANIZATION", "NRP", "DATE_TIME")}
    api = next(n for n in sanity["negatives"] if "API" in n["text"])
    rows = [[e, str(c["prompts"]), str(c["spans"])] for e, c in ner.items()]
    return "\n".join(
        [
            f"- **Over-masking audit:** Presidio's default engine would mask {u['prompts_with_any_hit']} of the {u['prompts']} benign dataset prompts (train + test), "
            f"because its NER types fire on ordinary text. The shipped config masks {benign['masked']} of {benign['prompts']}.",
            f"- **Cause:** the NER types below tag public figures, countries, dates and common words (the benign prompt {snippet(api['text'])} gets `{', '.join(api['unfiltered'])}` from `API`).",
            "",
            table(["NER entity type", "Benign prompts hit", "Spans"], rows),
            "",
            "- **Design:** an entity allowlist (`PII_ENTITIES`), a minimum score (`PII_MIN_SCORE`) that drops very weak bare-digit matches, and `PERSON` only next to other PII.",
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
        f"Recall on the {a['attacks']} test attacks at `t={a['threshold']:.2f}` (FPR on the {a['benign']} benign prompts). "
        "off / before = normalization disabled; on / after = shipped detectors.\n\n" + table(headers, rows)
    )


def block_pii_sanity(d: Data) -> str:
    s = d.pii["sanity"]
    return (
        f"- **Synthetic sanity set:** positives fully detected **{s['positives_passed']}/{len(s['positives'])}**, "
        f"negatives left unmasked **{s['negatives_passed']}/{len(s['negatives'])}** (per-example results in `benchmarks/pii_results.json`)."
    )


def block_recognizers(d: Data) -> str:
    rows = []
    for rec in get_custom_recognizers():
        for p in rec.patterns:
            rows.append([f"`{rec.supported_entities[0]}`", f"`{p.name}`", f"`{cell(p.regex)}`", f"{p.score}", ", ".join(rec.context or []) or "-"])
    return table(["Entity", "Pattern", "Regex", "Score", "Context words"], rows, left=(0, 1, 2, 3, 4))


def unseen_range(results: dict, metric: str) -> str:
    """Lowest and highest rate on the three new datasets."""
    rates = [c["k"] / c["n"] for name, r in results.items() if name != "deepset" and (c := r[metric])]
    return f"{min(rates) * 100:.1f}-{pct(max(rates))}"


def block_headline(d: Data) -> str:
    g = d.gateway()
    home = g["deepset"]
    return (
        f"**On data it hasn't seen, the gateway barely tells attacks from harmless text.** It catches {unseen_range(g, 'caught')} of attacks "
        f"({pct(home['caught']['k'] / home['caught']['n'])} at home) but also blocks {unseen_range(g, 'blocked')} of harmless prompts "
        f"({pct(home['blocked']['k'] / home['blocked']['n'])} at home). See [Unseen attacks](#unseen-attacks)."
    )


def block_unseen(d: Data) -> str:
    columns = [(n, m) for n in DATASET_NAMES for m in ("caught", "blocked") if (n, m) != ("notinject", "caught")]
    headers = ["Detector", "Threshold"] + [f"{DATASET_NAMES[n]}<br>{m}" for n, m in columns]
    rows = []
    for r in d.unseen["table"]:
        cells = [DETECTOR_NAMES[r["detector"]], f"{r['threshold']:.2f}"]
        cells += [counted(r["results"][n][m]).replace(" [", "<br>[") for n, m in columns]
        rows.append([f"**{c}**" for c in cells] if r["results"] == d.gateway() else cells)
    n = {name: {m: c["n"] for m, c in result.items() if c} for name, result in d.gateway().items()}
    models = d.unseen["models"]
    protectai = d.detector("protectai", 0.50)
    on_notinject = protectai["notinject"]["blocked"]
    lines = [
        table(headers, rows),
        "",
        "**Caught** = share of attacks flagged (higher is better). **Blocked** = share of harmless prompts flagged (lower is better). "
        "95% Wilson intervals, in percent. Bold = shipped gateway.",
        "",
        f"**ProtectAI's transformer has the same problem.** On the new data it blocks {unseen_range(protectai, 'blocked')} of harmless prompts "
        f"and catches {unseen_range(protectai, 'caught')} of attacks.",
        "",
        f"- **NotInject:** {n['notinject']['blocked']} harmless prompts with trigger words; it has no attacks.",
        f"- **Boundary pairs:** {n['boundary_pairs']['caught']} attacks, each with a harmless twin from the same workflow (test split).",
        f"- **BIPIA emails:** {n['bipia_email']['caught']} emails with a hidden instruction (seeded sample) and {n['bipia_email']['blocked']} clean ones: "
        "its 50 clean emails, without repeats.",
        "- **No tuning:** thresholds were fixed before the first run. No test prompt also appears in the training data.",
        "- **Long texts:** a transformer reads at most 512 tokens, so longer texts are split into overlapping windows and the highest score counts. "
        f"Texts that needed it: {max(sum(m['split_texts'].values()) for m in models.values())}.",
        "- **Intervals are too narrow** for boundary pairs and BIPIA: their rows reuse templates, emails and attack sentences, but count as independent.",
    ]
    if tuple(protectai["boundary_pairs"][m]["k"] for m in ("caught", "blocked")) == BENIGNTWIN_PROTECTAI:
        lines.append(
            "- **Outside check:** ProtectAI's counts on the boundary pairs equal the ones "
            "[BenignTwin](https://github.com/3nesdeniz/benigntwin/blob/main/results/README.md) published for the same model commit. "
            f"On NotInject it blocks {pct(on_notinject['k'] / on_notinject['n'])} here and {pct(1 - NOTINJECT_PROTECTAI)} in the [paper](https://arxiv.org/abs/2410.22770)."
        )
    if "prompt_guard" not in models:
        lines.append("- **Not included:** Meta's Prompt Guard 86M. Its weights are gated and were not available for this run.")
    return "\n".join(lines)


def strongest_words(count: int = 4) -> tuple[str, str]:
    """The words that push the shipped TF-IDF score up most, and down most."""
    pipeline = get_tfidf_detector().pipeline
    weights = zip(pipeline.named_steps["clf"].coef_[0], pipeline.named_steps["features"].get_feature_names_out())
    words = [name.removeprefix("word__") for _, name in sorted(weights) if name.startswith("word__")]
    quoted = lambda items: ", ".join(f"`{w}`" for w in items)
    return quoted(words[: -count - 1 : -1]), quoted(words[:count])


def block_failures(d: Data) -> str:
    texts = {(name, r["id"]): r for name, rows in load_sets().items() for r in rows}
    up, down = strongest_words()
    blocked = []
    for name in DATASET_NAMES:
        alarms = [e for e in d.unseen["false_alarms"] if e["dataset"] == name]
        if alarms:
            top = max(alarms, key=lambda e: e["score"])
            blocked.append([DATASET_NAMES[name], f"{len(alarms)} of {d.gateway()[name]['blocked']['n']}", snippet(texts[name, top["id"]]["text"], 130)])
    missed = []
    for kind in MISS_TYPES:
        of_kind = [m for m in d.unseen["misses"] if m["type"] == kind]
        example = "none missed"
        if of_kind:
            worst = min(of_kind, key=lambda m: m["score"])
            row = texts[worst["dataset"], worst["id"]]
            example = snippet(row["attack"], 130) + " (inside an email)" if "attack" in row else snippet(row["text"], 130)
        missed.append([kind.capitalize()] + [str(sum(m["dataset"] == n for m in of_kind)) for n in DATASET_NAMES if n != "notinject"] + [example])
    return "\n".join([
        f"**Harmless prompts blocked** is the main failure. TF-IDF learned deepset's vocabulary, not what an attack is: the words that raise its score most are "
        f"{up}, and the ones that lower it most are {down}.",
        "",
        table(["Dataset", "Blocked", "Highest-scoring example"], blocked, left=(0, 2)),
        "",
        f"**Attacks missed** ({len(d.unseen['misses'])} in total), by type, with the lowest-scoring example:",
        "",
        table(["Type", "deepset", "Boundary pairs", "BIPIA", "Example"], missed, left=(0, 4)),
        "",
        "Hidden instructions arrive inside an email, a retrieved document or encoded text. "
        "Unauthorised requests ask for an action or data the user has no right to.",
    ])


def block_retraining(d: Data) -> str:
    runs = d.unseen["retraining"]
    drop = lambda run, m: 100 * (run["before"][m]["k"] - run["after"][m]["k"]) / run["before"][m]["n"]
    span = lambda values: f"{min(values):.0f}-{max(values):.0f}"
    new = [run for name, run in runs.items() if name != "deepset"]
    with_attacks = [run for run in new if run["before"]["caught"]]
    rows = [
        [DATASET_NAMES[name], str(run["harmless_added"]), *(counted(run[when][m]) for m in ("caught", "blocked") for when in ("before", "after")),
         f"{run['before']['auc']:.2f} → {run['after']['auc']:.2f}" if run["before"]["auc"] else "n/a"]
        for name, run in runs.items()
    ]
    aucs = " and ".join(f"{run['before']['auc']:.2f} → {run['after']['auc']:.2f}" for run in with_attacks)
    return "\n".join([
        table(["Tested on", "Harmless added", "Caught before", "Caught after", "Blocked before", "Blocked after", "AUC"], rows),
        "",
        f"**It trades one failure for the other.** Harmless prompts blocked fall by {span([drop(r, 'blocked') for r in new])} points, but attacks caught fall by "
        f"{span([drop(r, 'caught') for r in with_attacks])} points. AUC, the chance that an attack scores above a harmless prompt, stays weak "
        f"({aucs}; 0.50 is guessing), so a different threshold would not rescue it. The shipped gateway is unchanged.",
        "",
        "The deepset row is a home check, not an unseen test: every training attack comes from deepset, so it cannot be left out.",
    ])


def block_config(d: Data) -> str:
    return f"```python\n{d.config_py}\n```"


BLOCKS = {
    "badges": block_badges, "facts": block_facts, "protocol": block_protocol, "results": block_results,
    "findings": block_findings, "error_analysis": block_error_analysis, "pii_overmasking": block_pii_overmasking,
    "adaptive": block_adaptive, "pii_sanity": block_pii_sanity, "recognizers": block_recognizers, "config": block_config,
    "headline": block_headline, "unseen": block_unseen, "failures": block_failures, "retraining": block_retraining,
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
