"""Benchmark fast_langchain against langchain-core / langchain-text-splitters.

Each (implementation, workload) pair runs in a fresh subprocess so memory
measurements are not polluted across libraries.

Usage:
    python benchmarks/bench.py --worker fast text_split --trials 4
    python benchmarks/bench.py --all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

WORKLOADS = [
    "messages_create",
    "message_to_dict",
    "prompt_format",
    "chat_prompt_format",
    "runnable_chain",
    "runnable_parallel_batch",
    "output_parse_json",
    "output_parse_pydantic",
    "text_split",
    "vector_add",
    "vector_search",
]


def _digest(obj) -> str:
    import re

    text = json.dumps(obj, sort_keys=True, default=repr)
    text = re.sub(r"lc_[0-9a-f-]+", "lc_id", text)
    return hashlib.md5(text.encode("utf-8", "replace")).hexdigest()[:12]


class _RssSampler(threading.Thread):
    def __init__(self, proc: psutil.Process, interval: float = 0.002):
        super().__init__(daemon=True)
        self.proc = proc
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak = 0

    def run(self):
        while not self.stop_event.is_set():
            try:
                rss = self.proc.memory_info().rss
                if rss > self.peak:
                    self.peak = rss
            except psutil.Error:
                break
            time.sleep(self.interval)


class FakeEmbeddings:
    def __init__(self, dim: int = 64):
        self.dim = dim

    def _vec(self, text: str):
        h = 2166136261
        for ch in text:
            h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
        return [((h >> (i % 24)) & 0xFF) / 255.0 + 0.01 for i in range(self.dim)]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def _load(impl: str):
    if impl == "fast":
        from fast_langchain import messages, output_parsers, prompts, runnables
        from fast_langchain.text_splitters import RecursiveCharacterTextSplitter
        from fast_langchain.vectorstores import InMemoryVectorStore
    else:
        from langchain_core import messages, output_parsers, prompts, runnables
        from langchain_core.vectorstores import InMemoryVectorStore
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    return {
        "messages": messages,
        "prompts": prompts,
        "runnables": runnables,
        "output_parsers": output_parsers,
        "InMemoryVectorStore": InMemoryVectorStore,
        "RecursiveCharacterTextSplitter": RecursiveCharacterTextSplitter,
    }


def build_workload(impl: str, name: str):
    mods = _load(impl)

    if name == "messages_create":
        M = mods["messages"]

        def run(scale=1):
            n = 20000 * scale
            last = None
            for i in range(n):
                h = M.HumanMessage(content=f"question {i}: " + "x" * 32)
                a = M.AIMessage(content=f"answer {i}")
                last = (h.type, a.type, h.content, a.content)
            return last

        return run, 1, "messages_create"

    if name == "message_to_dict":
        M = mods["messages"]
        msgs = [M.HumanMessage(content="hello"), M.AIMessage(content="world")] * 500

        def run(scale=1):
            out = None
            for _ in range(20 * scale):
                for m in msgs:
                    out = M.message_to_dict(m)
            return out

        return run, 1, "message_to_dict"

    if name == "prompt_format":
        P = mods["prompts"]
        tpl = P.PromptTemplate.from_template(
            "Hello {name}, you are {age} years old. Bio: {bio}"
        )
        bio = "lorem ipsum dolor sit amet " * 8

        def run(scale=1):
            out = ""
            for i in range(30000 * scale):
                out = tpl.format(name=f"user{i}", age=30, bio=bio)
            return out

        return run, 1, "prompt_format"

    if name == "chat_prompt_format":
        P = mods["prompts"]
        tpl = P.ChatPromptTemplate.from_messages(
            [("system", "You are a helpful {role}."), ("human", "Question: {q}")]
        )

        def run(scale=1):
            out = None
            for i in range(15000 * scale):
                v = tpl.invoke({"role": "assistant", "q": f"question {i}"})
                out = [m.content for m in v.to_messages()]
            return out

        return run, 1, "chat_prompt_format"

    if name == "runnable_chain":
        P = mods["prompts"]
        R = mods["runnables"]
        OP = mods["output_parsers"]
        tpl = P.PromptTemplate.from_template("Question: {q}")
        chain = (
            tpl
            | R.RunnableLambda(lambda v: v.to_string().upper())
            | OP.StrOutputParser()
        )

        def run(scale=1):
            out = ""
            for i in range(20000 * scale):
                out = chain.invoke({"q": f"hello world {i}"})
            return out

        return run, 1, "runnable_chain"

    if name == "runnable_parallel_batch":
        R = mods["runnables"]
        par = R.RunnableParallel(
            {
                "double": R.RunnableLambda(lambda x: x["n"] * 2),
                "inc": R.RunnableLambda(lambda x: x["n"] + 1),
                "square": R.RunnableLambda(lambda x: x["n"] * x["n"]),
            }
        )
        items = [{"n": i} for i in range(6000)]

        def run(scale=1):
            out = []
            for _ in range(scale):
                out = par.batch(items)
            return out[-1], len(out)

        return run, 1, "runnable_parallel_batch"

    if name == "output_parse_json":
        OP = mods["output_parsers"]
        parser = OP.JsonOutputParser()
        text = '{"name": "Alice", "age": 30, "items": [1,2,3], "nested": {"ok": true, "s": "hello"}}'

        def run(scale=1):
            out = None
            for _ in range(30000 * scale):
                out = parser.parse(text)
            return out

        return run, 1, "output_parse_json"

    if name == "output_parse_pydantic":
        from typing import List

        from pydantic import BaseModel

        class Item(BaseModel):
            name: str
            age: int
            tags: List[str]

        OP = mods["output_parsers"]
        parser = OP.PydanticOutputParser(pydantic_object=Item)
        text = '{"name": "Alice", "age": 30, "tags": ["a", "b", "c"]}'

        def run(scale=1):
            out = None
            for _ in range(8000 * scale):
                out = parser.parse(text)
            return (type(out).__name__, out.name, out.age, out.tags)

        return run, 1, "output_parse_pydantic"

    if name == "text_split":
        TS = mods["RecursiveCharacterTextSplitter"]
        text = (
            "Section paragraph sentence with several words to split and merge. " * 20
            + "\n\n"
        ) * 50
        splitter = TS(chunk_size=200, chunk_overlap=20)

        def run(scale=1):
            docs = []
            for _ in range(25 * scale):
                docs = splitter.split_text(text)
            return len(docs), docs[0][:40], docs[-1][-40:]

        return run, 1, "text_split"

    if name in ("vector_add", "vector_search"):
        Store = mods["InMemoryVectorStore"]
        emb = FakeEmbeddings(64)
        store = Store(embedding=emb)
        docs = [
            f"document number {i} about topic {(i * 37) % 100} and keywords alpha beta gamma {i % 17}"
            for i in range(1200)
        ]
        ids = [f"id-{i}" for i in range(len(docs))]
        if name == "vector_add":

            def run(scale=1):
                out = ""
                for _ in range(scale):
                    fresh = Store(embedding=emb)
                    out = fresh.add_texts(docs, ids=ids)[-1]
                return out

            return run, 1, "vector_add"

        store.add_texts(docs, ids=ids)
        queries = [f"topic {i} alpha beta keywords {i % 17}" for i in range(120)]

        def run(scale=1):
            out = []
            for _ in range(scale):
                for q in queries:
                    hits = store.similarity_search(q, k=5)
                    out.append(hits[0].id)
            return out[:5], len(out)

        return run, 1, "vector_search"

    raise ValueError(f"unknown workload: {name}")


def run_worker(impl: str, name: str, trials: int) -> dict:
    proc = psutil.Process()
    run, scale, label = build_workload(impl, name)
    baseline_rss = proc.memory_info().rss
    run(scale)  # warmup
    wall_times = []
    cpu_times = []
    peak_deltas = []
    peak_rss_values = []
    result_digest = None

    for _ in range(trials):
        rss_before = proc.memory_info().rss
        sampler = _RssSampler(proc)
        sampler.start()
        c0 = time.process_time()
        w0 = time.perf_counter()
        result = run(scale)
        w1 = time.perf_counter()
        c1 = time.process_time()
        sampler.stop_event.set()
        sampler.join()
        result_digest = _digest(result)
        wall_times.append(w1 - w0)
        cpu_times.append(c1 - c0)
        peak_deltas.append(max(0, sampler.peak - rss_before))
        peak_rss_values.append(sampler.peak)

    return {
        "impl": impl,
        "workload": label,
        "trials": trials,
        "median_wall_s": statistics.median(wall_times),
        "median_cpu_s": statistics.median(cpu_times),
        "baseline_rss_mb": baseline_rss / (1024 * 1024),
        "peak_rss_mb": max(peak_rss_values) / (1024 * 1024),
        "median_peak_delta_mb": statistics.median(peak_deltas) / (1024 * 1024),
        "digest": result_digest,
    }


def run_all(trials: int):
    script = str(Path(__file__).resolve())
    results = {}
    for wl in WORKLOADS:
        for impl in ("langchain", "fast"):
            cmd = [
                sys.executable,
                script,
                "--worker",
                impl,
                wl,
                "--trials",
                str(trials),
            ]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(out.stdout.strip().splitlines()[-1])
            results[(wl, impl)] = data

    header = (
        f"{'workload':<26}{'langchain wall':>15}{'fast wall':>12}{'speedup':>9}"
        f"{'lc cpu':>10}{'fast cpu':>10}"
        f"{'lc peakMB':>11}{'fast peakMB':>12}{'lc dMB':>8}{'fast dMB':>9}"
    )
    print(header)
    print("-" * len(header))
    for wl in WORKLOADS:
        lc = results[(wl, "langchain")]
        fa = results[(wl, "fast")]
        speedup = lc["median_wall_s"] / fa["median_wall_s"] if fa["median_wall_s"] else 0
        flag = "" if lc["digest"] == fa["digest"] else " !digest"
        print(
            f"{wl:<26}{lc['median_wall_s']:>15.4f}{fa['median_wall_s']:>12.4f}"
            f"{speedup:>8.2f}x{lc['median_cpu_s']:>10.4f}{fa['median_cpu_s']:>10.4f}"
            f"{lc['peak_rss_mb']:>11.1f}{fa['peak_rss_mb']:>12.1f}"
            f"{lc['median_peak_delta_mb']:>8.2f}{fa['median_peak_delta_mb']:>9.2f}{flag}"
        )
    print()
    print(json.dumps({f"{wl}:{impl}": d for (wl, impl), d in results.items()}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=2, metavar=("IMPL", "WORKLOAD"))
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.worker:
        impl, wl = args.worker
        print(json.dumps(run_worker(impl, wl, args.trials)))
    elif args.all:
        run_all(args.trials)
    else:
        ap.error("pass --worker IMPL WORKLOAD or --all")


if __name__ == "__main__":
    main()
