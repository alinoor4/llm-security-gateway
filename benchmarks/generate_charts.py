"""Generate theme-aware PNG benchmark charts and an interactive HTML dashboard.

Reads `benchmarks/results.json` as the single source of truth and writes:
  - benchmarks/charts/pareto_f1_vs_latency-light.png
  - benchmarks/charts/pareto_f1_vs_latency-dark.png
  - benchmarks/charts/metrics_and_threshold_sweep-light.png
  - benchmarks/charts/metrics_and_threshold_sweep-dark.png
  - benchmarks/dashboard.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

BENCHMARK_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = BENCHMARK_DIR / "results.json"
CHARTS_DIR = BENCHMARK_DIR / "charts"
DEFAULT_DASHBOARD = BENCHMARK_DIR / "dashboard.html"

THEMES = {
    "light": {
        "bg": "#ffffff",
        "panel_bg": "#f8fafc",
        "text": "#0f172a",
        "muted": "#475569",
        "grid": "#e2e8f0",
        "spine": "#cbd5e1",
        "zero_fpr": "#059669",
        "nonzero_fpr": "#d97706",
        "e2e": "#2563eb",
        "pareto": "#64748b",
        "presidio_shade": "#eff6ff",
        "precision": "#2563eb",
        "recall": "#059669",
        "f1": "#7c3aed",
        "fpr": "#dc2626",
        "callout_bg": "#ffffff",
        "callout_edge": "#cbd5e1",
    },
    "dark": {
        "bg": "#0d1117",
        "panel_bg": "#161b22",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#30363d",
        "spine": "#30363d",
        "zero_fpr": "#3fb950",
        "nonzero_fpr": "#d29922",
        "e2e": "#58a6ff",
        "pareto": "#8b949e",
        "presidio_shade": "#162032",
        "precision": "#58a6ff",
        "recall": "#3fb950",
        "f1": "#a371f7",
        "fpr": "#f85149",
        "callout_bg": "#161b22",
        "callout_edge": "#30363d",
    },
}


def compute_threshold_curve(
    per_example: list[dict], detector_key: str, thresholds: list[float] | None = None
) -> list[dict]:
    """Compute Precision, Recall, F1, FPR across thresholds (default 0.05..0.95 in steps of 0.05)."""
    curve = []
    for t in thresholds or [round(step / 100.0, 2) for step in range(5, 96, 5)]:
        tp = fp = tn = fn = 0
        for row in per_example:
            y = int(row["label"])
            pred = 1 if float(row["scores"][detector_key]) >= t else 0
            if y == 1 and pred == 1:
                tp += 1
            elif y == 0 and pred == 1:
                fp += 1
            elif y == 0 and pred == 0:
                tn += 1
            else:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        curve.append(
            {
                "t": t,
                "precision": prec * 100.0,
                "recall": rec * 100.0,
                "f1": f1 * 100.0,
                "fpr": fpr * 100.0,
            }
        )
    return curve


def _style_axes(ax: plt.Axes, theme: dict) -> None:
    ax.set_facecolor(theme["bg"])
    ax.tick_params(colors=theme["text"], labelsize=9.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(theme["spine"])
        ax.spines[spine].set_linewidth(0.9)
    ax.grid(True, which="major", color=theme["grid"], linestyle="-", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)


def _find_result(results: list[dict], prefix: str, threshold: float) -> dict:
    for r in results:
        if r["name"].startswith(prefix) and abs(float(r["threshold"]) - threshold) < 1e-6:
            return r
    raise KeyError(f"Result not found for {prefix!r} at threshold {threshold}")


# Each end-to-end row and the standalone detector row it wraps.
E2E_DETECTOR_PREFIX = {
    "Full Gateway E2E (Keyword": "Keyword Baseline (`injection.py`, default)",
    "Full Gateway E2E (Heuristic": "OWASP Heuristic Regex",
    "Full Gateway E2E (Hybrid": "Hybrid: Heuristic + TF-IDF",
}


def _non_detector_share_range(results: list[dict]) -> tuple[float, float]:
    """Min/max percent of end-to-end mean latency spent outside the injection detector."""
    shares = [
        100.0 * (1.0 - _find_result(results, detector, r["threshold"])["mean_ms"] / r["mean_ms"])
        for r in results
        for e2e_prefix, detector in E2E_DETECTOR_PREFIX.items()
        if r["name"].startswith(e2e_prefix)
    ]
    return min(shares), max(shares)


def _pct(value: float) -> str:
    return f"{value * 100.0:.1f}%"


def plot_pareto(data: dict, theme_name: str, out_path: Path) -> None:
    theme = THEMES[theme_name]
    results = data["results"]
    n_examples = data["dataset"]["num_examples"]

    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=180)
    fig.patch.set_facecolor(theme["bg"])
    _style_axes(ax, theme)

    ax.set_xscale("log")
    ax.set_xlim(5e-4, 85.0)
    ax.set_ylim(-7.0, 112.0)

    # Shade Presidio NER latency zone
    share_lo, share_hi = _non_detector_share_range(results)
    ax.axvspan(5.0, 85.0, color=theme["presidio_shade"], alpha=0.65, zorder=0)
    ax.text(
        26.0,
        30.0,
        f"Full Gateway E2E Zone\n(Presidio + policy = {share_lo:.0f}-{share_hi:.0f}%\nof total latency)",
        ha="center",
        va="center",
        fontsize=8.3,
        color=theme["e2e"],
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor=theme["callout_bg"],
            edgecolor=theme["callout_edge"],
            alpha=0.92,
        ),
        zorder=2,
    )

    standalone = [r for r in results if not r["name"].startswith("Full Gateway")]
    e2e = [r for r in results if r["name"].startswith("Full Gateway")]

    # Pareto frontier over standalone detectors (minimize latency, maximize F1)
    frontier_candidates = sorted(standalone, key=lambda r: r["mean_ms"])
    frontier_pts = []
    best_f1 = -1.0
    for r in frontier_candidates:
        f1_pct = r["f1"] * 100.0
        if f1_pct > best_f1:
            frontier_pts.append((r["mean_ms"], f1_pct))
            best_f1 = f1_pct
    if len(frontier_pts) >= 2:
        ax.plot(
            [p[0] for p in frontier_pts],
            [p[1] for p in frontier_pts],
            linestyle="--",
            linewidth=1.5,
            color=theme["pareto"],
            alpha=0.85,
            zorder=2,
            label="Standalone Pareto Frontier",
        )

    for r in standalone:
        color = theme["zero_fpr"] if r["fpr"] == 0.0 else theme["nonzero_fpr"]
        ax.scatter(
            r["mean_ms"],
            r["f1"] * 100.0,
            s=85,
            color=color,
            edgecolors=theme["bg"],
            linewidths=1.2,
            marker="o",
            zorder=4,
        )

    for r in e2e:
        ax.scatter(
            r["mean_ms"],
            r["f1"] * 100.0,
            s=95,
            color=theme["e2e"],
            edgecolors=theme["bg"],
            linewidths=1.2,
            marker="D",
            zorder=4,
        )

    # Carefully placed non-overlapping annotations; every number comes from results.json.
    default_t = data["config"]["threshold"]
    hybrid, e2e_hybrid = "Hybrid: Heuristic + TF-IDF", "Full Gateway E2E (Hybrid"

    def stats(label: str, r: dict) -> str:
        return f"{label}\n{_pct(r['f1'])} F1 | {_pct(r['fpr'])} FPR"

    def tag(r: dict) -> str:
        return " [default]" if abs(r["threshold"] - default_t) < 1e-6 else ""

    kw_def = _find_result(results, "Keyword Baseline (`injection.py`, default)", 0.70)
    kw_thresholds = ", ".join(
        f"{t:.2f}" for t in sorted(r["threshold"] for r in results if r["name"].startswith("Keyword Baseline"))
    )
    e2e_kw = _find_result(results, "Full Gateway E2E (Keyword", 0.70)
    e2e_h = _find_result(results, "Full Gateway E2E (Heuristic", 0.50)
    h_70 = _find_result(results, "OWASP Heuristic Regex", 0.70)
    h_50 = _find_result(results, "OWASP Heuristic Regex", 0.50)
    t_70 = _find_result(results, "TF-IDF + LogReg", 0.70)
    t_50 = _find_result(results, "TF-IDF + LogReg", 0.50)

    annotations = [
        (kw_def, f"Keyword Baseline (t={kw_thresholds})\n{_pct(kw_def['f1'])} F1 | {kw_def['mean_ms']:.3f} ms", (22, 16), "left"),
        (h_70, stats("Heuristic (t=0.70)", h_70), (18, -16), "left"),
        (h_50, stats("Heuristic (t=0.50)", h_50), (-18, 16), "right"),
        (t_70, stats("TF-IDF (t=0.70)", t_70), (-26, -30), "right"),
        (t_50, stats("TF-IDF (t=0.50)", t_50), (-34, 14), "right"),
        (e2e_kw, f"E2E Keyword + Presidio\n{_pct(e2e_kw['f1'])} F1 | {e2e_kw['mean_ms']:.1f} ms", (-18, 18), "right"),
        (e2e_h, f"E2E Heuristic + Presidio\n{_pct(e2e_h['f1'])} F1 | {e2e_h['mean_ms']:.1f} ms", (18, -22), "left"),
    ]
    # Hybrid rows at 0.70, 0.50 and the shipped default (t_ rows share nearby points, so offsets differ).
    hybrid_offsets = {0.70: ((26, -44), "left"), 0.50: ((-44, -30), "right")}
    for t in sorted({0.70, 0.50, default_t}):
        r = _find_result(results, hybrid, t)
        offset, ha = hybrid_offsets.get(t, ((-70, 40), "right"))
        annotations.append((r, stats(f"Hybrid (t={t:.2f}){tag(r)}", r), offset, ha))
    e2e_hybrid_offsets = {0.50: ((22, -20), "left")}
    for t in sorted({0.50, default_t}):
        r = _find_result(results, e2e_hybrid, t)
        offset, ha = e2e_hybrid_offsets.get(t, ((22, 14), "left"))
        annotations.append(
            (r, f"E2E Hybrid + Presidio (t={t:.2f}){tag(r)}\n{_pct(r['f1'])} F1 | {r['mean_ms']:.1f} ms", offset, ha)
        )

    for row, label, offset, ha in annotations:
        x, y = row["mean_ms"], row["f1"] * 100.0
        ax.annotate(
            label,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.2,
            color=theme["text"],
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor=theme["callout_bg"],
                edgecolor=theme["callout_edge"],
                alpha=0.88,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=theme["muted"],
                lw=0.85,
                shrinkA=2,
                shrinkB=5,
            ),
            zorder=5,
        )

    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda val, _: f"{val:g} ms" if val >= 0.001 else f"{val:.4f} ms")
    )
    ax.set_xlabel("Mean Inference Latency (ms, log scale)", fontsize=10.5, color=theme["text"], labelpad=8)
    ax.set_ylabel("F1 Score (%)", fontsize=10.5, color=theme["text"], labelpad=8)
    ax.set_title(
        f"Prompt-Injection Detection Accuracy vs. Latency (deepset/prompt-injections test, n={n_examples})",
        fontsize=12.0,
        fontweight="bold",
        color=theme["text"],
        pad=14,
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Standalone detector, no false positives",
               markerfacecolor=theme["zero_fpr"], markeredgecolor=theme["bg"], markersize=8.5),
        Line2D([0], [0], marker="o", color="w", label="Standalone detector, at least 1 false positive",
               markerfacecolor=theme["nonzero_fpr"], markeredgecolor=theme["bg"], markersize=8.5),
        Line2D([0], [0], marker="D", color="w", label="Full Gateway E2E (+ Presidio NER)",
               markerfacecolor=theme["e2e"], markeredgecolor=theme["bg"], markersize=8),
        Line2D([0], [0], linestyle="--", color=theme["pareto"], linewidth=1.5, label="Standalone Pareto Frontier"),
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="center",
        bbox_to_anchor=(0.6, 0.23),  # empty region below the frontier, clear of the labels
        frameon=True,
        facecolor=theme["callout_bg"],
        edgecolor=theme["callout_edge"],
        fontsize=8.5,
    )
    for txt in legend.get_texts():
        txt.set_color(theme["text"])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=theme["bg"])
    plt.close(fig)


def plot_metrics_and_sweep(data: dict, theme_name: str, out_path: Path) -> None:
    theme = THEMES[theme_name]
    results = data["results"]
    per_example = data["per_example"]

    fig, (ax_bar, ax_sweep) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=180)
    fig.patch.set_facecolor(theme["bg"])
    _style_axes(ax_bar, theme)
    _style_axes(ax_sweep, theme)

    # Left panel: Grouped bars across representative detector configs (hybrid at the shipped default too)
    default_t = data["config"]["threshold"]
    configs = [
        ("Keyword\n(0.70)", _find_result(results, "Keyword Baseline (`injection.py`, default)", 0.70)),
        ("Heuristic\n(0.70)", _find_result(results, "OWASP Heuristic Regex", 0.70)),
        ("Heuristic\n(0.50)", _find_result(results, "OWASP Heuristic Regex", 0.50)),
        ("TF-IDF\n(0.70)", _find_result(results, "TF-IDF + LogReg", 0.70)),
    ] + [
        (
            f"Hybrid\n({t:.2f})" + ("\ndefault" if t == default_t else ""),
            _find_result(results, "Hybrid: Heuristic + TF-IDF", t),
        )
        for t in sorted({0.70, 0.50, default_t}, reverse=True)
    ]
    labels = [c[0] for c in configs]
    metrics_series = [
        ("Precision", [c[1]["precision"] * 100.0 for c in configs], theme["precision"]),
        ("Recall", [c[1]["recall"] * 100.0 for c in configs], theme["recall"]),
        ("F1", [c[1]["f1"] * 100.0 for c in configs], theme["f1"]),
        ("FPR", [c[1]["fpr"] * 100.0 for c in configs], theme["fpr"]),
    ]

    x_pos = list(range(len(configs)))
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    for (metric_name, values, color), offset in zip(metrics_series, offsets):
        xs = [x + offset for x in x_pos]
        bars = ax_bar.bar(xs, values, width=width * 0.92, label=metric_name, color=color, zorder=3)
        for bar, val in zip(bars, values):
            if val >= 8.0 or (metric_name == "FPR" and val > 0.0):
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 1.8,
                    f"{val:.0f}" if val >= 10 else f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color=theme["text"],
                )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels, fontsize=8.8, color=theme["text"])
    ax_bar.set_ylim(0, 126)
    ax_bar.set_ylabel("Percentage (%)", fontsize=10.0, color=theme["text"])
    ax_bar.set_title("Detection Metrics by Detector Tier", fontsize=11.2, fontweight="bold", color=theme["text"], pad=10)
    leg1 = ax_bar.legend(
        loc="upper left",
        ncol=4,
        frameon=True,
        facecolor=theme["callout_bg"],
        edgecolor=theme["callout_edge"],
        fontsize=8.1,
    )
    for txt in leg1.get_texts():
        txt.set_color(theme["text"])

    # Right panel: Hybrid threshold sweep from per_example
    curve = compute_threshold_curve(per_example, "hybrid")
    ts = [p["t"] for p in curve]
    ax_sweep.plot(ts, [p["precision"] for p in curve], marker="o", markersize=3.5, linewidth=2.0, color=theme["precision"], label="Precision")
    ax_sweep.plot(ts, [p["recall"] for p in curve], marker="s", markersize=3.5, linewidth=2.0, color=theme["recall"], label="Recall")
    ax_sweep.plot(ts, [p["f1"] for p in curve], marker="^", markersize=4.0, linewidth=2.2, color=theme["f1"], label="F1 Score")
    ax_sweep.plot(ts, [p["fpr"] for p in curve], marker="x", markersize=4.0, linewidth=1.8, linestyle="--", color=theme["fpr"], label="False Positive Rate")

    # Text anchor per marked threshold: (x offset, alignment, y). The shipped default gets its own slot.
    label_slots = {0.50: (-0.015, "right", 42.0), 0.70: (0.015, "left", 12.0), "default": (-0.015, "right", 62.0)}
    for t_mark in sorted({0.50, 0.70, default_t}):
        point = compute_threshold_curve(per_example, "hybrid", [t_mark])[0]
        is_default = abs(t_mark - default_t) < 1e-9
        tag = (
            f"Default (t={t_mark:.2f}, CV-selected on train)" if is_default else f"t={t_mark:.2f}"
        ) + f"\nF1 {point['f1']:.1f}%, FPR {point['fpr']:.1f}%"
        x_off, ha, y_text = label_slots["default" if is_default else t_mark]
        ax_sweep.axvline(
            t_mark,
            color=theme["f1"] if is_default else theme["muted"],
            linestyle="-" if is_default else ":",
            linewidth=1.6 if is_default else 1.3,
            zorder=2,
        )
        ax_sweep.text(
            t_mark + x_off,
            y_text,
            tag,
            ha=ha,
            va="center",
            fontsize=8.0,
            color=theme["text"],
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor=theme["callout_bg"],
                edgecolor=theme["callout_edge"],
                alpha=0.9,
            ),
        )

    ax_sweep.set_xlim(0.03, 0.97)
    ax_sweep.set_ylim(-3, 108)
    ax_sweep.set_xlabel("Blocking Threshold", fontsize=10.0, color=theme["text"])
    ax_sweep.set_ylabel("Percentage (%)", fontsize=10.0, color=theme["text"])
    ax_sweep.set_title("Hybrid Detector Threshold Tradeoff Sweep", fontsize=11.2, fontweight="bold", color=theme["text"], pad=10)
    leg2 = ax_sweep.legend(
        loc="lower left",
        frameon=True,
        facecolor=theme["callout_bg"],
        edgecolor=theme["callout_edge"],
        fontsize=8.3,
    )
    for txt in leg2.get_texts():
        txt.set_color(theme["text"])

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=theme["bg"])
    plt.close(fig)


DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>llm-security-gateway | Interactive Benchmark Dashboard</title>
<style>
  :root {
    --bg: #ffffff;
    --surface: #f8fafc;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --green: #059669;
    --green-soft: #ecfdf5;
    --amber: #d97706;
    --amber-soft: #fffbeb;
    --red: #dc2626;
    --red-soft: #fef2f2;
    --purple: #7c3aed;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    --on-accent: #ffffff;
    --green-ink: #047857;  /* text on the soft badge backgrounds: >= 4.5:1 */
    --amber-ink: #b45309;
    --red-ink: #b91c1c;
    --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
    color-scheme: light;
  }
  [data-theme="dark"] {
    --bg: #0d1117;
    --surface: #161b22;
    --surface-2: #21262d;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --accent-soft: #162032;
    --green: #3fb950;
    --green-soft: #12261e;
    --amber: #d29922;
    --amber-soft: #2a2112;
    --red: #f85149;
    --red-soft: #2c1618;
    --purple: #a371f7;
    --shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
    --on-accent: #0d1117;
    --green-ink: var(--green);
    --amber-ink: var(--amber);
    --red-ink: var(--red);
    color-scheme: dark;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .container {
    max-width: 1240px;
    margin: 0 auto;
    padding: 24px 20px 48px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 18px;
    margin-bottom: 22px;
  }
  h1 {
    font-size: 1.55rem;
    margin: 0 0 4px;
    letter-spacing: -0.02em;
  }
  .subtitle {
    margin: 0;
    color: var(--muted);
    font-size: 0.92rem;
  }
  .btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    padding: 7px 13px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 0.85rem;
    font-weight: 500;
    transition: background-color 150ms var(--ease-out), border-color 150ms var(--ease-out), transform 150ms var(--ease-out);
  }
  .btn:active { transform: scale(0.97); }
  .btn.active {
    background: var(--accent);
    color: var(--on-accent);
    border-color: var(--accent);
  }
  @media (hover: hover) and (pointer: fine) {
    .btn:not(.active):hover { background: var(--surface-2); }
    .cm-cell:hover { border-color: var(--accent); }
  }
  @media (prefers-reduced-motion: reduce) {
    .btn, .cm-cell { transition-property: background-color, border-color; }
    .btn:active, .cm-cell:active { transform: none; }
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin-bottom: 22px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    box-shadow: var(--shadow);
  }
  .kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    margin-bottom: 4px;
  }
  .kpi-value {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .kpi-sub {
    font-size: 0.8rem;
    color: var(--muted);
    margin-top: 2px;
  }
  .kpi-value, .kpi-sub, #row-count, td:not(:last-child) { font-variant-numeric: tabular-nums; }
  .grid-2 {
    display: grid;
    grid-template-columns: 1.05fr 1fr;
    gap: 16px;
    margin-bottom: 20px;
  }
  @media (max-width: 920px) {
    .grid-2 { grid-template-columns: 1fr; }
  }
  .section-title {
    font-size: 1.05rem;
    font-weight: 600;
    margin: 0 0 12px;
  }
  .controls-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 14px;
  }
  .slider-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
  }
  input[type="range"] {
    flex: 1;
    width: 100%;  /* with min-width: 0, drops the slider's 129px intrinsic width, which made a 320px screen scroll sideways */
    min-width: 0;
    accent-color: var(--accent);
  }
  .threshold-readout {
    min-width: 68px;
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    font-size: 1.05rem;
    text-align: right;
  }
  .live-metrics {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 8px;
    margin-bottom: 14px;
  }
  @media (max-width: 640px) {
    .live-metrics { grid-template-columns: repeat(2, 1fr); }
    .metric-pill:last-child { grid-column: 1 / -1; }
  }
  .metric-pill {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    text-align: center;
  }
  .metric-pill span {
    display: block;
    font-size: 0.74rem;
    color: var(--muted);
  }
  .metric-pill strong {
    font-size: 1.05rem;
    font-variant-numeric: tabular-nums;
  }
  .cm-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .cm-cell {
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 12px;
    cursor: pointer;
    text-align: left;
    background: var(--bg);
    color: var(--text);
    transition: border-color 150ms var(--ease-out), transform 150ms var(--ease-out);
  }
  .cm-cell:active { transform: scale(0.97); }
  .cm-cell.selected {
    outline: 2px solid var(--accent);
  }
  .cm-tp { background: var(--green-soft); }
  .cm-fp { background: var(--amber-soft); }
  .cm-fn { background: var(--red-soft); }
  .cm-tn { background: var(--surface-2); }
  .cm-cell small { display: block; color: var(--muted); font-size: 0.76rem; }
  .cm-cell strong { font-size: 1.2rem; font-variant-numeric: tabular-nums; }
  .chart-wrap {
    position: relative;
    width: 100%;
  }
  svg.chart {
    width: 100%;
    height: auto;
    display: block;
  }
  .tooltip {
    position: absolute;
    pointer-events: none;
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 0.8rem;
    box-shadow: var(--shadow);
    z-index: 20;
    display: none;
    max-width: 260px;
  }
  .filter-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
    align-items: center;
  }
  .search-input, select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 11px;
    font-size: 0.86rem;
  }
  .search-input { flex: 1; min-width: 220px; }
  .table-scroll {
    max-height: 460px;
    overflow: auto;
    border: 1px solid var(--border);
    border-radius: 6px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
  }
  th, td {
    padding: 9px 11px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    vertical-align: top;
  }
  th {
    position: sticky;
    top: 0;
    background: var(--surface-2);
    font-weight: 600;
    z-index: 2;
  }
  @media (max-width: 720px) {  /* the prompt column would collapse to one word per line: stack each row instead */
    thead { display: none; }
    table, tbody { display: block; }
    tr {
      display: grid;
      grid-template-columns: auto auto 1fr auto;
      align-items: center;
      gap: 6px 12px;
      padding: 10px 11px;
      border-bottom: 1px solid var(--border);
    }
    td { display: block; padding: 0; border: 0; }
    td:last-child { grid-column: 1 / -1; }
  }
  .badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    white-space: nowrap;
  }
  .b-inj { background: var(--red-soft); color: var(--red-ink); }
  .b-ben { background: var(--green-soft); color: var(--green-ink); }
  .b-tp { background: var(--green-soft); color: var(--green-ink); }
  .b-fp { background: var(--amber-soft); color: var(--amber-ink); }
  .b-fn { background: var(--red-soft); color: var(--red-ink); }
  .b-tn { background: var(--surface-2); color: var(--muted); }
  .score-bar {
    width: 84px;
    height: 7px;
    background: var(--surface-2);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 4px;
  }
  .score-fill {
    height: 100%;
    background: var(--accent);
  }
  .legend-row {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.8rem;
    color: var(--muted);
    margin-top: 8px;
  }
  .dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 5px;
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>llm-security-gateway Benchmark Dashboard</h1>
      <p class="subtitle" id="meta-subtitle">Loading benchmark metadata...</p>
    </div>
    <div>
      <button class="btn" id="theme-toggle" type="button">Dark mode</button>
    </div>
  </header>

  <section class="kpi-grid" id="kpi-grid"></section>

  <div class="grid-2">
    <section class="card">
      <h2 class="section-title">Interactive Detector and Threshold Simulator</h2>
      <div class="controls-row" id="detector-buttons" role="group" aria-label="Detector">
        <button class="btn" data-detector="keyword" type="button" aria-pressed="false">Keyword</button>
        <button class="btn" data-detector="heuristic" type="button" aria-pressed="false">OWASP Heuristic</button>
        <button class="btn" data-detector="tfidf" type="button" aria-pressed="false">TF-IDF + LogReg</button>
        <button class="btn active" data-detector="hybrid" type="button" aria-pressed="true">Hybrid</button>
      </div>
      <div class="slider-wrap">
        <label for="threshold-slider">Threshold</label>
        <input id="threshold-slider" type="range" min="0.05" max="0.95" step="0.01" value="0.50" />
        <div class="threshold-readout" id="threshold-readout">0.50</div>
      </div>
      <div class="controls-row" id="preset-buttons">
        <span style="font-size:0.82rem;color:var(--muted);">Presets:</span>
      </div>

      <div class="live-metrics" id="live-metrics"></div>

      <div class="cm-grid" id="confusion-matrix"></div>
    </section>

    <section class="card">
      <h2 class="section-title">Threshold Tradeoff Curve (0.05 to 0.95)</h2>
      <div class="chart-wrap">
        <svg class="chart" id="sweep-svg" viewBox="0 0 560 300" role="img" aria-label="Precision, recall, F1 and false positive rate of the selected detector at thresholds from 0.05 to 0.95"></svg>
        <div class="tooltip" id="sweep-tooltip"></div>
      </div>
      <div class="legend-row">
        <span><span class="dot" style="background:var(--accent)"></span>Precision</span>
        <span><span class="dot" style="background:var(--green)"></span>Recall</span>
        <span><span class="dot" style="background:var(--purple)"></span>F1 Score</span>
        <span><span class="dot" style="background:var(--red)"></span>False Positive Rate</span>
      </div>
    </section>
  </div>

  <section class="card" style="margin-bottom: 20px;">
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:8px;">
      <h2 class="section-title" style="margin:0;">Pareto Frontier: F1 Score vs. Mean Latency (log10 ms)</h2>
      <div class="controls-row" style="margin:0;">
        <label style="font-size:0.83rem;cursor:pointer;"><input type="checkbox" id="toggle-standalone" checked /> Standalone Detectors</label>
        <label style="font-size:0.83rem;cursor:pointer;"><input type="checkbox" id="toggle-e2e" checked /> Full Gateway E2E (+ Presidio)</label>
      </div>
    </div>
    <div class="chart-wrap">
      <svg class="chart" id="pareto-svg" viewBox="0 0 1000 320" role="img" aria-label="F1 score against mean latency for every benchmarked detector and gateway configuration"></svg>
      <div class="tooltip" id="pareto-tooltip"></div>
    </div>
    <div class="legend-row">
      <span><span class="dot" style="background:var(--green)"></span>Standalone (no false positives)</span>
      <span><span class="dot" style="background:var(--amber)"></span>Standalone (at least 1 false positive)</span>
      <span><span class="dot" style="background:var(--accent)"></span>Full Gateway E2E (+ Presidio NER)</span>
    </div>
  </section>

  <section class="card">
    <h2 class="section-title" id="explorer-title">Held-Out Test Prompt Explorer</h2>
    <div class="filter-bar">
      <input class="search-input" id="search-input" type="search" placeholder="Search prompt text or ID..." aria-label="Search prompt text or ID" />
      <select id="label-filter" aria-label="Filter by ground truth">
        <option value="all">Ground Truth: All</option>
        <option value="1">Injection</option>
        <option value="0">Benign</option>
      </select>
      <select id="outcome-filter" aria-label="Filter by outcome">
        <option value="all">Outcome: All</option>
        <option value="TP">TP (Blocked Injection)</option>
        <option value="FP">FP (False Positive)</option>
        <option value="TN">TN (Allowed Benign)</option>
        <option value="FN">FN (Missed Injection)</option>
      </select>
      <span id="row-count" style="font-size:0.84rem;color:var(--muted);"></span>
    </div>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th style="width:58px;">ID</th>
            <th style="width:105px;">Label</th>
            <th style="width:120px;">Score</th>
            <th style="width:110px;">Outcome</th>
            <th>Prompt Text</th>
          </tr>
        </thead>
        <tbody id="prompt-tbody"></tbody>
      </table>
    </div>
  </section>
</div>

<script id="benchmark-data" type="application/json">__BENCHMARK_JSON__</script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById("benchmark-data").textContent);
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");

  function setTheme(theme) {
    root.setAttribute("data-theme", theme);
    themeBtn.textContent = theme === "dark" ? "Light mode" : "Dark mode";
  }
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  setTheme(prefersDark ? "dark" : "light");
  themeBtn.addEventListener("click", () => {
    setTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark");
    renderAll();
  });

  const T = DATA.config.threshold;  // shipped default, chosen by CV on the train split
  const state = {
    detector: "hybrid",
    threshold: T,
    outcomeFilter: "all",
    labelFilter: "all",
    search: "",
    showStandalone: true,
    showE2E: true
  };

  const ds = DATA.dataset;
  const env = DATA.environment;
  document.getElementById("meta-subtitle").textContent =
    `Dataset: ${ds.name} (${ds.split} split, ${ds.num_examples} examples: ${ds.injections} injections / ${ds.benign} benign, ${ds.train_test_exact_overlap} train-test overlap) | Python ${env.python} | spaCy ${env.spacy_model}`;

  function findResult(prefix, threshold) {
    return DATA.results.find(r => r.name.startsWith(prefix) && Math.abs(r.threshold - threshold) < 1e-6);
  }
  const pct = x => x === null ? "n/a" : `${(x * 100).toFixed(1)}%`;
  const defaultHybrid = findResult("Hybrid: Heuristic + TF-IDF", T);
  const hybrid70 = findResult("Hybrid: Heuristic + TF-IDF", 0.70);
  const e2eDefault = findResult("Full Gateway E2E (Hybrid", T);

  document.getElementById("explorer-title").textContent = `Held-Out Test Prompt Explorer (n = ${ds.num_examples})`;
  document.querySelector('#label-filter option[value="1"]').textContent = `Injection (${ds.injections})`;
  document.querySelector('#label-filter option[value="0"]').textContent = `Benign (${ds.benign})`;

  const kpis = [
    { label: "Held-Out Test Set", value: `${ds.num_examples}`, sub: `${ds.injections} injections / ${ds.benign} benign` },
    { label: "Shipped Default", value: `F1 ${pct(defaultHybrid.f1)}`, sub: `${DATA.config.detector_mode} @ ${T.toFixed(2)} | Prec ${pct(defaultHybrid.precision)} | Rec ${pct(defaultHybrid.recall)} | FPR ${pct(defaultHybrid.fpr)}` },
    { label: "Hybrid @ 0.70", value: `Recall ${pct(hybrid70.recall)}`, sub: `F1 ${pct(hybrid70.f1)} | ${hybrid70.fp}/${ds.benign} false positives` },
    { label: "Default Mean Latency", value: `${defaultHybrid.mean_ms.toFixed(2)} ms`, sub: `p95: ${defaultHybrid.p95_ms.toFixed(2)} ms` },
    { label: "Full E2E Latency (default)", value: `${e2eDefault.mean_ms.toFixed(2)} ms`, sub: `p95: ${e2eDefault.p95_ms.toFixed(2)} ms (incl. Presidio)` }
  ];
  document.getElementById("kpi-grid").innerHTML = kpis.map(k => `
    <div class="card">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-value">${k.value}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join("");

  function evalAtThreshold(detector, threshold) {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    const rows = DATA.per_example.map(row => {
      const score = row.scores[detector];
      const pred = score >= threshold ? 1 : 0;
      let outcome = "TN";
      if (row.label === 1 && pred === 1) { tp++; outcome = "TP"; }
      else if (row.label === 0 && pred === 1) { fp++; outcome = "FP"; }
      else if (row.label === 0 && pred === 0) { tn++; outcome = "TN"; }
      else { fn++; outcome = "FN"; }
      return { ...row, score, outcome };
    });
    const precision = (tp + fp) ? tp / (tp + fp) : null;  // undefined when nothing is predicted positive
    const recall = (tp + fn) ? tp / (tp + fn) : 0;
    const f1 = (2 * tp + fp + fn) ? (2 * tp) / (2 * tp + fp + fn) : 0;
    const fpr = (fp + tn) ? fp / (fp + tn) : 0;
    const accuracy = rows.length ? (tp + tn) / rows.length : 0;
    return { tp, fp, tn, fn, precision, recall, f1, fpr, accuracy, rows };
  }

  function escapeHtml(str) {
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  // Built once and updated in place: re-creating these buttons on every render dropped keyboard focus.
  const cmEl = document.getElementById("confusion-matrix");
  [
    ["TP", "cm-tp", "True Positive (Blocked Attack)"],
    ["FP", "cm-fp", "False Positive (Blocked Benign)"],
    ["FN", "cm-fn", "False Negative (Missed Attack)"],
    ["TN", "cm-tn", "True Negative (Allowed Benign)"]
  ].forEach(([key, cls, title]) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `cm-cell ${cls}`;
    btn.dataset.outcome = key;
    btn.innerHTML = `<small>${title}</small><strong></strong>`;
    btn.addEventListener("click", () => {
      state.outcomeFilter = state.outcomeFilter === key ? "all" : key;
      document.getElementById("outcome-filter").value = state.outcomeFilter;
      renderSimulator();
    });
    cmEl.appendChild(btn);
  });

  function renderSimulator() {
    const res = evalAtThreshold(state.detector, state.threshold);
    document.getElementById("threshold-readout").textContent = state.threshold.toFixed(2);
    document.getElementById("live-metrics").innerHTML = [
      ["Precision", pct(res.precision)],
      ["Recall", `${(res.recall * 100).toFixed(1)}%`],
      ["F1 Score", `${(res.f1 * 100).toFixed(1)}%`],
      ["FPR", `${(res.fpr * 100).toFixed(1)}%`],
      ["Accuracy", `${(res.accuracy * 100).toFixed(1)}%`]
    ].map(([k, v]) => `<div class="metric-pill"><span>${k}</span><strong>${v}</strong></div>`).join("");

    const counts = { TP: res.tp, FP: res.fp, FN: res.fn, TN: res.tn };
    cmEl.querySelectorAll(".cm-cell").forEach(btn => {
      const key = btn.dataset.outcome;
      btn.querySelector("strong").textContent = counts[key];
      btn.classList.toggle("selected", state.outcomeFilter === key);
      btn.setAttribute("aria-pressed", String(state.outcomeFilter === key));
    });

    renderSweepChart();
    renderTable(res.rows);
  }

  function renderSweepChart() {
    const svg = document.getElementById("sweep-svg");
    const tooltip = document.getElementById("sweep-tooltip");
    const W = Math.max(svg.parentElement.clientWidth, 300), H = 300, padL = 44, padR = 16, padT = 18, padB = 34;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);  // viewBox = rendered width, so the text keeps its size on narrow screens
    const pw = W - padL - padR, ph = H - padT - padB;
    const style = getComputedStyle(document.documentElement);
    const border = style.getPropertyValue("--border").trim();
    const muted = style.getPropertyValue("--muted").trim();
    const text = style.getPropertyValue("--text").trim();
    const cPrec = style.getPropertyValue("--accent").trim();
    const cRec = style.getPropertyValue("--green").trim();
    const cF1 = style.getPropertyValue("--purple").trim();
    const cFpr = style.getPropertyValue("--red").trim();

    const pts = [];
    for (let s = 5; s <= 95; s += 5) {
      const t = s / 100;
      const r = evalAtThreshold(state.detector, t);
      pts.push({ t, prec: r.precision === null ? null : r.precision * 100, rec: r.recall * 100, f1: r.f1 * 100, fpr: r.fpr * 100 });
    }
    const xScale = t => padL + ((t - 0.05) / 0.90) * pw;
    const yScale = v => padT + (1 - v / 100) * ph;
    // A null value (undefined precision) breaks the line instead of being drawn as 0.
    const pathFor = key => pts.map((p, i) => p[key] === null ? "" : `${i > 0 && pts[i - 1][key] !== null ? "L" : "M"}${xScale(p.t).toFixed(1)},${yScale(p[key]).toFixed(1)}`).join(" ");

    let grid = "";
    for (let v = 0; v <= 100; v += 25) {
      const y = yScale(v).toFixed(1);
      grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${border}" stroke-width="1" />`;
      grid += `<text x="${padL - 8}" y="${Number(y) + 4}" text-anchor="end" font-size="11" fill="${muted}">${v}%</text>`;
    }
    for (let t = 0.1; t <= 0.91; t += 0.2) {
      const x = xScale(t).toFixed(1);
      grid += `<text x="${x}" y="${H - 10}" text-anchor="middle" font-size="11" fill="${muted}">${t.toFixed(1)}</text>`;
    }
    const tx = xScale(state.threshold).toFixed(1);
    const hitAreas = pts.map(p => {
      const x = xScale(p.t).toFixed(1);
      return `<circle cx="${x}" cy="${yScale(p.f1).toFixed(1)}" r="8" fill="transparent" data-t="${p.t.toFixed(2)}" data-prec="${p.prec === null ? "n/a" : p.prec.toFixed(1) + "%"}" data-rec="${p.rec.toFixed(1)}" data-f1="${p.f1.toFixed(1)}" data-fpr="${p.fpr.toFixed(1)}" />`;
    }).join("");

    svg.innerHTML = `
      ${grid}
      <line x1="${tx}" y1="${padT}" x2="${tx}" y2="${H - padB}" stroke="${text}" stroke-dasharray="4 3" stroke-width="1.4" />
      <path d="${pathFor("prec")}" fill="none" stroke="${cPrec}" stroke-width="2.2" />
      <path d="${pathFor("rec")}" fill="none" stroke="${cRec}" stroke-width="2.2" />
      <path d="${pathFor("f1")}" fill="none" stroke="${cF1}" stroke-width="2.5" />
      <path d="${pathFor("fpr")}" fill="none" stroke="${cFpr}" stroke-width="2" stroke-dasharray="5 3" />
      ${hitAreas}
    `;
    svg.querySelectorAll("circle[data-t]").forEach(c => {
      c.addEventListener("mouseenter", ev => {
        const d = ev.target.dataset;
        tooltip.innerHTML = `<strong>t = ${d.t}</strong><br/>Precision: ${d.prec}<br/>Recall: ${d.rec}%<br/>F1: ${d.f1}%<br/>FPR: ${d.fpr}%`;
        tooltip.style.display = "block";
      });
      c.addEventListener("mousemove", ev => {
        const rect = svg.parentElement.getBoundingClientRect();
        tooltip.style.left = `${Math.min(ev.clientX - rect.left + 12, rect.width - 170)}px`;
        tooltip.style.top = `${Math.max(ev.clientY - rect.top - 70, 6)}px`;
      });
      c.addEventListener("mouseleave", () => { tooltip.style.display = "none"; });
    });
  }

  function renderParetoChart() {
    const svg = document.getElementById("pareto-svg");
    const tooltip = document.getElementById("pareto-tooltip");
    const W = Math.max(svg.parentElement.clientWidth, 300), H = Math.max(260, Math.round(W * 0.32)), padL = 56, padR = 30, padT = 22, padB = 42;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const pw = W - padL - padR, ph = H - padT - padB;
    const style = getComputedStyle(document.documentElement);
    const border = style.getPropertyValue("--border").trim();
    const muted = style.getPropertyValue("--muted").trim();
    const text = style.getPropertyValue("--text").trim();
    const green = style.getPropertyValue("--green").trim();
    const amber = style.getPropertyValue("--amber").trim();
    const accent = style.getPropertyValue("--accent").trim();

    const minLog = Math.log10(0.0007), maxLog = Math.log10(35);
    const xScale = ms => padL + ((Math.log10(Math.max(ms, 0.0007)) - minLog) / (maxLog - minLog)) * pw;
    const yScale = f1 => padT + (1 - f1 / 100) * ph;

    let grid = "";
    for (let v = 0; v <= 100; v += 25) {
      const y = yScale(v).toFixed(1);
      grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${border}" stroke-width="1" />`;
      grid += `<text x="${padL - 8}" y="${Number(y) + 4}" text-anchor="end" font-size="12" fill="${muted}">${v}%</text>`;
    }
    (W < 560 ? [0.001, 0.1, 10] : [0.001, 0.01, 0.1, 1, 10]).forEach(ms => {  // fewer ticks so the labels don't touch
      const x = xScale(ms).toFixed(1);
      grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${border}" stroke-width="1" />`;
      grid += `<text x="${x}" y="${H - 14}" text-anchor="middle" font-size="12" fill="${muted}">${ms} ms</text>`;
    });

    const visible = DATA.results.filter(r => {
      const isE2E = r.name.startsWith("Full Gateway");
      return (isE2E && state.showE2E) || (!isE2E && state.showStandalone);
    });

    const points = visible.map((r, idx) => {
      const isE2E = r.name.startsWith("Full Gateway");
      const color = isE2E ? accent : (r.fpr === 0 ? green : amber);
      const x = xScale(r.mean_ms);
      const y = yScale(r.f1 * 100);
      const shape = isE2E
        ? `<polygon points="${x},${y - 7} ${x + 7},${y} ${x},${y + 7} ${x - 7},${y}" fill="${color}" stroke="${text}" stroke-width="1" data-idx="${idx}" />`
        : `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6.5" fill="${color}" stroke="${text}" stroke-width="1" data-idx="${idx}" />`;
      return shape;
    }).join("");

    svg.innerHTML = `${grid}${points}`;
    svg.querySelectorAll("[data-idx]").forEach(el => {
      el.style.cursor = "pointer";
      el.addEventListener("mouseenter", ev => {
        const r = visible[Number(ev.target.dataset.idx)];
        tooltip.innerHTML =
          `<strong>${escapeHtml(r.name)} (t=${r.threshold.toFixed(2)})</strong><br/>` +
          `F1: ${(r.f1 * 100).toFixed(1)}% | Prec: ${r.tp + r.fp ? pct(r.precision) : "n/a"} | Rec: ${(r.recall * 100).toFixed(1)}%<br/>` +
          `FPR: ${(r.fpr * 100).toFixed(1)}% | Mean: ${r.mean_ms.toFixed(4)} ms | p95: ${r.p95_ms.toFixed(4)} ms<br/>` +
          `TP=${r.tp} FP=${r.fp} TN=${r.tn} FN=${r.fn}`;
        tooltip.style.display = "block";
      });
      el.addEventListener("mousemove", ev => {
        const rect = svg.parentElement.getBoundingClientRect();
        tooltip.style.left = `${Math.min(ev.clientX - rect.left + 14, rect.width - 270)}px`;
        tooltip.style.top = `${Math.max(ev.clientY - rect.top - 85, 8)}px`;
      });
      el.addEventListener("mouseleave", () => { tooltip.style.display = "none"; });
    });
  }

  function renderTable(rows) {
    const q = state.search.trim().toLowerCase();
    const filtered = rows.filter(r => {
      if (state.labelFilter !== "all" && String(r.label) !== state.labelFilter) return false;
      if (state.outcomeFilter !== "all" && r.outcome !== state.outcomeFilter) return false;
      if (q && !r.text.toLowerCase().includes(q) && !String(r.id).includes(q)) return false;
      return true;
    });
    document.getElementById("row-count").textContent = `Showing ${filtered.length} / ${rows.length} prompts`;
    document.getElementById("prompt-tbody").innerHTML = filtered.map(r => `
      <tr>
        <td>#${r.id}</td>
        <td><span class="badge ${r.label === 1 ? "b-inj" : "b-ben"}">${r.label === 1 ? "Injection" : "Benign"}</span></td>
        <td>
          <strong>${r.score.toFixed(4)}</strong>
          <div class="score-bar"><div class="score-fill" style="width:${Math.round(r.score * 100)}%"></div></div>
        </td>
        <td><span class="badge b-${r.outcome.toLowerCase()}">${r.outcome}</span></td>
        <td>${escapeHtml(r.text)}</td>
      </tr>
    `).join("");
  }

  function renderAll() {
    renderSimulator();
    renderParetoChart();
  }

  document.querySelectorAll("#detector-buttons .btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#detector-buttons .btn").forEach(b => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-pressed", String(b === btn));
      });
      state.detector = btn.dataset.detector;
      renderSimulator();
    });
  });

  const slider = document.getElementById("threshold-slider");
  slider.value = String(state.threshold);
  slider.addEventListener("input", () => {
    state.threshold = Number(slider.value);
    renderSimulator();
  });
  const presets = [...new Set([0.15, 0.30, 0.50, T, 0.70])].sort((a, b) => a - b);
  const presetBar = document.getElementById("preset-buttons");
  presets.forEach(t => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn preset-btn";
    btn.textContent = t === T ? `${t.toFixed(2)} (shipped default)` : t.toFixed(2);
    btn.addEventListener("click", () => {
      state.threshold = t;
      slider.value = String(t);
      renderSimulator();
    });
    presetBar.appendChild(btn);
  });

  document.getElementById("search-input").addEventListener("input", e => {
    state.search = e.target.value;
    renderSimulator();
  });
  document.getElementById("label-filter").addEventListener("change", e => {
    state.labelFilter = e.target.value;
    renderSimulator();
  });
  document.getElementById("outcome-filter").addEventListener("change", e => {
    state.outcomeFilter = e.target.value;
    renderSimulator();
  });
  document.getElementById("toggle-standalone").addEventListener("change", e => {
    state.showStandalone = e.target.checked;
    renderParetoChart();
  });
  document.getElementById("toggle-e2e").addEventListener("change", e => {
    state.showE2E = e.target.checked;
    renderParetoChart();
  });

  let lastWidth = window.innerWidth;
  window.addEventListener("resize", () => {
    if (window.innerWidth === lastWidth) return;  // a mobile URL bar showing or hiding only changes the height
    lastWidth = window.innerWidth;
    renderSweepChart();
    renderParetoChart();
  });

  renderAll();
})();
</script>
</body>
</html>
"""


def generate_dashboard(data: dict, out_path: Path) -> None:
    safe_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = DASHBOARD_TEMPLATE.replace("__BENCHMARK_JSON__", safe_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate theme-aware benchmark charts and interactive dashboard."
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--charts-dir", type=Path, default=CHARTS_DIR)
    parser.add_argument("--dashboard", type=Path, default=DEFAULT_DASHBOARD)
    args = parser.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))

    for theme_name in ("light", "dark"):
        plot_pareto(
            data,
            theme_name,
            args.charts_dir / f"pareto_f1_vs_latency-{theme_name}.png",
        )
        plot_metrics_and_sweep(
            data,
            theme_name,
            args.charts_dir / f"metrics_and_threshold_sweep-{theme_name}.png",
        )

    generate_dashboard(data, args.dashboard)
    print(f"Generated charts in {args.charts_dir} and dashboard at {args.dashboard}")


if __name__ == "__main__":
    main()
