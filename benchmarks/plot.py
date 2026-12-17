"""Render benchmark charts from benchmarks/results.json into docs/benchmark.png."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = json.loads((ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))
OUT = ROOT / "docs" / "benchmark.png"

LC_COLOR = "#c9d6e3"
FAST_COLOR = "#e4572e"


def main():
    workloads = RESULTS["workloads"]
    names = list(workloads)
    labels = [workloads[n]["label"] for n in names]
    speedups = [
        workloads[n]["langchain"]["wall_s"] / workloads[n]["fast"]["wall_s"] for n in names
    ]
    order = sorted(range(len(names)), key=lambda i: speedups[i])
    sorted_labels = [labels[i] for i in order]
    sorted_speedups = [speedups[i] for i in order]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16, 7.2), gridspec_kw={"width_ratios": [1, 1.15]}
    )
    fig.patch.set_facecolor("white")

    # Speedup chart (log scale because values span ~1x to ~300x)
    y = range(len(sorted_labels))
    ax1.barh(y, sorted_speedups, color=FAST_COLOR, height=0.65)
    ax1.set_yticks(list(y), sorted_labels, fontsize=9)
    ax1.set_xscale("log")
    ax1.set_xlim(0.5, 800)
    ax1.axvline(1, color="#555555", linestyle="--", linewidth=1)
    ax1.set_xlabel("Speedup (langchain wall time / fast-langchain wall time, log scale)")
    ax1.set_title("Runtime speedup", fontsize=12, fontweight="bold")
    ax1.grid(axis="x", which="both", alpha=0.25)
    for i, v in enumerate(sorted_speedups):
        ax1.text(min(v * 1.12, 700), i, f"{v:.2f}x", va="center", fontsize=8.5)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)

    # Peak RSS chart
    mem_labels = [workloads[n]["label"] for n in names]
    lc_peak = [workloads[n]["langchain"]["peak_rss_mb"] for n in names]
    fast_peak = [workloads[n]["fast"]["peak_rss_mb"] for n in names]
    yy = range(len(names))
    height = 0.36
    ax2.barh(
        [i + height / 2 for i in yy],
        lc_peak,
        height=height,
        color=LC_COLOR,
        label="langchain",
    )
    ax2.barh(
        [i - height / 2 for i in yy],
        fast_peak,
        height=height,
        color=FAST_COLOR,
        label="fast-langchain",
    )
    ax2.set_yticks(list(yy), mem_labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Peak process RSS (MB)")
    ax2.set_title("Peak memory usage", fontsize=12, fontweight="bold")
    ax2.set_xlim(0, 105)
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="lower right", frameon=False)
    for i in yy:
        ax2.text(lc_peak[i] + 1, i + height / 2, f"{lc_peak[i]:.1f}", va="center", fontsize=8)
        ax2.text(fast_peak[i] + 1, i - height / 2, f"{fast_peak[i]:.1f}", va="center", fontsize=8)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)

    base = RESULTS["baseline_rss_mb_median"]
    fig.suptitle(
        "fast-langchain vs langchain-core benchmark (median of 4 runs after warmup)\n"
        f"Baseline RSS after import/setup: langchain {base['langchain']:.1f} MB vs "
        f"fast-langchain {base['fast']:.1f} MB",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
