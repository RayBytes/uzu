"""Local, seeded coding benchmark. Each run owns one loopback-only cli server."""

import argparse
import hashlib
import http.client
import json
import os
import re
import socket
import subprocess
import tempfile
import time
from pathlib import Path

TASKS = {
    "rust": (
        "disabled",
        "Implement a generic concurrent bounded MPMC queue using only Rust std Mutex and Condvar. Include close and timeouts and unit tests. Return only complete Rust.",
    ),
    "debug": (
        "high",
        "I have a persistent B+ tree. Concurrent readers take a root snapshot, writers copy paths and publish with CAS. Deleted pages go into a free list. A very slow reader occasionally returns unrelated values. Derive a minimal failing schedule, then design reclamation and give Rust pseudocode.",
    ),
    "python": (
        "disabled",
        "Write a Python 3 incremental UTF-8 CSV parser taking iterable byte chunks. Handle escaped quotes, embedded CRLF, and errors with offsets. Include a unittest suite testing every split boundary. Code only.",
    ),
    "algo": (
        "high",
        "Count subarrays where the median equals k. Values may repeat, and the median is the lower middle. Derive and prove an O(n log n) or better solution, discuss pitfalls and implement in C++.",
    ),
    "ts": (
        "disabled",
        "Write a TypeScript client for a paginated JSON API with retries, cancellation, async iteration, and a typed error hierarchy. Include tests using a mocked fetch. Code only.",
    ),
    "sql": (
        "high",
        "Design a transactional job queue using Postgres. Workers may crash, jobs have dependencies, and high priority jobs may starve others. Explain the races and write schema, claim, renew and retry SQL.",
    ),
    "go": (
        "disabled",
        "Implement a TTL cache with a bounded size in Go with expiration using container/heap, safe concurrent access, and tests for replacing and evicting entries. Code only.",
    ),
    "sync": (
        "high",
        "Two replicas record events offline. Clocks can drift by hours, users can edit or delete the same record, messages can be delayed or duplicated. Propose a deterministic merge algorithm, justify convergence, and implement in Python.",
    ),
    "ui": (
        "disabled",
        "Write a complete React virtualized list component in TSX with keyboard navigation, dynamic heights measured via ResizeObserver, scroll anchoring and a demo. Code only.",
    ),
    "graph": (
        "high",
        "A weighted directed graph has distinct positive edge costs. Find the shortest path that uses exactly one reversed edge, with no repeated vertices. Is running Dijkstra over two layers correct? Prove or disprove it, then give an exact algorithm.",
    ),
    "swift": (
        "disabled",
        "Build a Swift actor that deduplicates concurrent image downloads, supports per-caller cancellation and evicts cached results by size. Use URLSession and include tests. Code only.",
    ),
    "review": (
        "high",
        "Review this C++ ring buffer used from multiple producer and consumer threads: push(x){a[w.fetch_add(1)%N]=x;} pop(){if(r.load()==w.load()) return {};return a[r.fetch_add(1)%N];} Give failing schedules, explain why memory ordering alone may not suffice, and implement a fix.",
    ),
    "edit": (
        "disabled",
        "Rename the constant REFIT_CYCLES to REFIT_INTERVAL throughout the Rust source below. Return the entire file with just this rename, byte for byte otherwise. No Markdown fences or explanation.\n\n",
    ),
    "audit": (
        "high",
        "Review the Rust stream code above. Trace the lifetime of the KV cache on cancellation partway through a proposed tree, identify possible off-by-one errors, and propose tests.",
    ),
    "tests": (
        "disabled",
        "Write a complete Rust property test module for plan_ngram_prefill_chunks and prefill_token_chunks from the code above. Use proptest and cover all branches, with regression tests. Code only.",
    ),
    "lexer": (
        "disabled",
        "Write a complete zero-copy lexer for a small SQL dialect in Rust. Include line and block comments, escaped strings, numeric literals, spans, recoverable errors, and tests. Code only.",
    ),
    "race": (
        "high",
        "An async Python service stores pending tasks by key. Each caller uses wait_for on the shared task and clears the entry in a finally block. Diagnose intermittent duplicate work and cancellation cascades. Give minimal schedules, a robust implementation and tests.",
    ),
    "merge": (
        "disabled",
        "Write Python code for an external merge sort of newline-delimited JSON objects by timestamp using a fixed memory budget and bounded file descriptors. Include cleanup and unit tests. Code only.",
    ),
    "path": (
        "high",
        "Given a large immutable directory tree with symlinks and relative paths containing .., implement a virtual realpath that reports cycles without rejecting valid repeated links. Explain the algorithm, complexity and corner cases with examples.",
    ),
    "hooks": (
        "disabled",
        "Implement a TypeScript React hook for undoable edits to a nested document, grouped transactions, bounded history, and redo. Include tests with renderHook and a small editor component. Code only.",
    ),
    "window": (
        "high",
        "Maintain the sum of the k smallest values in a sliding window online. There are duplicates and k changes by one after each update. Prove an amortized time bound and give a C++ implementation.",
    ),
    "pool": (
        "disabled",
        "Write a Go worker pool with adaptive concurrency, backpressure, clean shutdown and per-job cancellation. Include table driven tests for the edge cases. Code only.",
    ),
    "logs": (
        "high",
        "Design a log compactor that is safe when the process crashes between any two operations. Readers hold offsets and files may be renamed while open. Explain the recovery invariants and implement the critical steps in Rust.",
    ),
    "diff": (
        "disabled",
        "Write a complete Python library that generates and applies unified text diffs with context lines. Include tests for empty files, missing final newlines, and repeated lines. Code only.",
    ),
    "lease": (
        "high",
        "A scheduler uses a Redis lock with a TTL to elect one writer for files in an object store. Two writers sometimes overwrite each other despite lock renewal. Work out possible failure timelines and a correct design. Include TypeScript pseudocode.",
    ),
    "ini": (
        "disabled",
        "Implement an INI config file reader and writer in C++17. Preserve comments, whitespace and duplicate keys, and allow edits and section renames. Include tests and return only code.",
    ),
    "plan": (
        "high",
        "Given task durations and directed dependencies, can I schedule jobs on two CPUs to finish by deadline D? Determine complexity and design an exact algorithm with pruning. Prove it and implement in Rust.",
    ),
    "ring": (
        "disabled",
        "Write a Rust no_std fixed-capacity deque using const generics with front and back operations, safe iterators, drop and tests. Show the full implementation. Code only.",
    ),
    "rebase": (
        "high",
        "Two clients concurrently edit a plain text document with range replacements. The server assigns revisions but clients apply changes optimistically. Derive a deterministic transformation policy, handle overlaps and Unicode, and implement in Swift.",
    ),
    "form": (
        "disabled",
        "Build a React TypeScript multi-step checkout form with field validation, async address lookup, cancellation, keyboard navigation and tests using Testing Library. Return only code.",
    ),
    "clock": (
        "high",
        "Design an in-process Go timer wheel handling millions of short timers and rare long ones. Derive the bounds and cancellation invariants, handle wrapping and stalls, then give code.",
    ),
}
STATS = re.compile(
    rb"prompt (\d+) tok .*?ttft ([\d.]+)s, decode (\d+) tok @ ([\d.]+) tok/s, spec [\d.]+ tok/pass \((\d+) passes\)"
)


def request(port, model, effort, prompt, temp, seed, limit, log, *, conversation=None, tools=None):
    offset = log.stat().st_size
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    body = dict(
        model=model,
        reasoning_effort=effort,
        max_tokens=limit,
        temperature=temp,
        top_k=20,
        top_p=0.95,
        seed=seed,
        messages=conversation if conversation is not None else [dict(role="user", content=prompt)],
    )
    if tools:
        body["tools"] = tools
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    if response.status != 200:
        raise RuntimeError(data[:500])
    msg = json.loads(data)["choices"][0]["message"]
    digest = hashlib.sha256(json.dumps(msg, sort_keys=True).encode()).hexdigest()[:16]
    for _ in range(100):
        with log.open("rb") as f:
            f.seek(offset)
            stats = STATS.search(f.read())
        if stats:
            prompt_len, ttft, out, tps, passes = stats.groups()
            return (
                dict(
                    prompt=int(prompt_len),
                    ttft=float(ttft),
                    tokens=int(out),
                    tps=float(tps),
                    passes=int(passes),
                    digest=digest,
                ),
                msg,
            )
        time.sleep(0.02)
    raise RuntimeError("Missing server decode stats")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--cli", default="target/release/cli")
    p.add_argument("--coding", action="store_true", help="Use the coding.json selector profile")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS)[:6])
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--temp", nargs="+", type=float, default=[1.0])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefix", type=Path, help="Prepend a local source file for long-context runs")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not args.model.is_dir():
        p.error("model must be a local model directory")
    env = os.environ.copy()
    if args.coding:
        env["UZU_TFM_SHAPE"] = Path(__file__).with_name("coding.json").read_text()
    prefix = args.prefix.read_text() + "\n\n" if args.prefix else ""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        with log.open("wb") as f:
            proc = subprocess.Popen(
                [
                    args.cli,
                    "server",
                    "--model",
                    str(args.model.resolve()),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
            )
        try:
            for _ in range(1200):
                if proc.poll() is not None:
                    raise RuntimeError("Server exited")
                with socket.socket() as s:
                    if s.connect_ex(("127.0.0.1", port)) == 0:
                        break
                time.sleep(0.1)
            else:
                raise TimeoutError("Server did not start within two minutes")
            for temp in args.temp:
                request(port, args.model.name, "high", "Write a merge sort.", temp, 11, 64, log)
                rows = []
                for task in args.tasks:
                    effort, prompt = TASKS[task]
                    if task == "edit":
                        source = (
                            Path(__file__).resolve().parents[2]
                            / "crates/uzu-engine/src/speculators/selector_calibration.rs"
                        ).read_text()
                        prompt += source
                    row, msg = request(
                        port, args.model.name, effort, prefix + prompt, temp, args.seed, args.tokens, log
                    )
                    if task == "edit":
                        expected = source.replace("REFIT_CYCLES", "REFIT_INTERVAL")
                        content = msg.get("content") or ""
                        row["exact_edit"] = content == expected
                        row["edit_lines_match"] = content.splitlines() == expected.splitlines()
                    row.setdefault("seed", args.seed)
                    row.update(task=task, temp=temp, effort=effort, coding=args.coding)
                    print(json.dumps(row), flush=True)
                    if args.out:
                        with args.out.open("a") as f:
                            print(json.dumps(row), file=f)
                    rows.append(row)
                efforts = sorted({r["effort"] for r in rows})
                for effort in (efforts if len(efforts) > 1 else []) + [None]:
                    group = [r for r in rows if effort is None or r["effort"] == effort]
                    tokens = sum(r["tokens"] for r in group)
                    passes = sum(r["passes"] for r in group)
                    seconds = sum(r["tokens"] / r["tps"] for r in group)
                    label = f" effort={effort}" if effort else ""
                    print(
                        f"T={temp}{label}: {tokens} tokens, {tokens/seconds:.2f} tok/s, "
                        f"{tokens/passes:.3f} tok/pass, {1000*seconds/passes:.3f} ms/pass",
                        flush=True,
                    )
        except Exception:
            print(log.read_text(errors="replace")[-1600:])
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
