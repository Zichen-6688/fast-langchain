"""Render benchmark charts from benchmarks/results.json into docs/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
RESULTS = json.loads((ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))
DOCS = ROOT / "docs"
SPEEDUP_OUT = DOCS / "benchmark_speedup.png"
MEMORY_OUT = DOCS / "benchmark_memory.png"

LC_COLOR = "#c9d6e3"
FAST_COLOR = "#e4572e"

CHINESE_LABELS = {
    "messages_create": "消息创建（4 万条）",
    "message_to_dict": "message_to_dict（2 万次）",
    "prompt_format": "PromptTemplate.format（3 万次）",
    "chat_prompt_format": "ChatPromptTemplate.invoke（1.5 万次）",
    "runnable_chain": "Prompt | Lambda | Parser（2 万次）",
    "runnable_parallel_batch": "RunnableParallel.batch（6000 项 × 3 分支）",
    "output_parse_json": "JsonOutputParser.parse（3 万次）",
    "output_parse_pydantic": "PydanticOutputParser.parse（8000 次）",
    "text_split": "RecursiveCharacterTextSplitter（25 次）",
    "vector_add": "InMemoryVectorStore.add_texts（1200 条）",
    "vector_search": "InMemoryVectorStore.similarity_search（120 次，k=5）",
}


def setup_chinese_font():
    for path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.family"] = [name, "sans-serif"]
            plt.rcParams["axes.unicode_minus"] = False
            return
    plt.rcParams["axes.unicode_minus"] = False


def style_axes(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_speedup(workloads):
    names = list(workloads)
    speedups = {
        n: workloads[n]["langchain"]["wall_s"] / workloads[n]["fast"]["wall_s"]
        for n in names
    }
    order = sorted(names, key=lambda n: speedups[n])
    labels = [CHINESE_LABELS[n] for n in order]
    values = [speedups[n] for n in order]

    fig, ax = plt.subplots(figsize=(11, 6.6))
    fig.patch.set_facecolor("white")
    y = range(len(labels))
    ax.barh(y, values, color=FAST_COLOR, height=0.62)
    ax.set_yticks(list(y), labels, fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 800)
    ax.axvline(1, color="#555555", linestyle="--", linewidth=1)
    ax.set_xlabel("加速比（langchain 耗时 / fast-langchain 耗时，对数坐标）", fontsize=11)
    ax.set_title("运行速度对比（4 次正式运行中位数）", fontsize=14, fontweight="bold", pad=12)
    ax.grid(axis="x", which="both", alpha=0.25)
    for i, v in enumerate(values):
        ax.text(min(v * 1.12, 700), i, f"{v:.2f}x", va="center", fontsize=9)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(SPEEDUP_OUT, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {SPEEDUP_OUT}")


def plot_memory(workloads, baseline):
    names = list(workloads)
    labels = [CHINESE_LABELS[n] for n in names]
    lc_peak = [workloads[n]["langchain"]["peak_rss_mb"] for n in names]
    fast_peak = [workloads[n]["fast"]["peak_rss_mb"] for n in names]
    yy = range(len(names))
    height = 0.36

    fig, ax = plt.subplots(figsize=(11, 6.6))
    fig.patch.set_facecolor("white")
    ax.barh(
        [i + height / 2 for i in yy],
        lc_peak,
        height=height,
        color=LC_COLOR,
        label="langchain",
    )
    ax.barh(
        [i - height / 2 for i in yy],
        fast_peak,
        height=height,
        color=FAST_COLOR,
        label="fast-langchain",
    )
    ax.set_yticks(list(yy), labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("进程峰值 RSS（MB）", fontsize=11)
    ax.set_title("峰值内存占用对比", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlim(0, 110)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=False)
    for i in yy:
        ax.text(lc_peak[i] + 1, i + height / 2, f"{lc_peak[i]:.1f}", va="center", fontsize=8.5)
        ax.text(fast_peak[i] + 1, i - height / 2, f"{fast_peak[i]:.1f}", va="center", fontsize=8.5)
    style_axes(ax)
    fig.text(
        0.5,
        0.01,
        "导入并完成初始化后的基线 RSS：langchain 约 "
        f"{baseline['langchain']:.1f} MB，fast-langchain 约 {baseline['fast']:.1f} MB"
        "（降低约 68%）",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(MEMORY_OUT, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {MEMORY_OUT}")


def main():
    setup_chinese_font()
    DOCS.mkdir(parents=True, exist_ok=True)
    workloads = RESULTS["workloads"]
    plot_speedup(workloads)
    plot_memory(workloads, RESULTS["baseline_rss_mb_median"])


if __name__ == "__main__":
    main()
