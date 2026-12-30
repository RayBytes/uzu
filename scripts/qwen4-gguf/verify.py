#!/usr/bin/env python3
"""Loopback-only functional checks and an optional small, fixed-length decode probe."""

import argparse
import ast
import http.client
import json
import random
import statistics
import time


PROBES = {
    "python": (
        False,
        "Write idiomatic Python 3.12 to parse a CSV string of start,stop,label rows and merge touching or overlapping half-open intervals independently by label. Validate inputs. Include pytest cases. Only code.",
    ),
    "jugs": (
        True,
        "I have a 9 liter and a 4 liter jug, a tap and a drain. Find a shortest procedure to get exactly 6 liters of water. Give the sequence and justify minimality.",
    ),
    "rust": (
        False,
        "Implement a Rust std-only iterator that fairly interleaves a vector of possibly empty iterators, removing exhausted ones in O(1) amortized time. Include unit tests and discuss edge cases.",
    ),
    "queue": (
        True,
        "Six students A B C D E F form a queue. A must precede B and C. D must stand immediately after E, but neither may stand first. How many queues? Show work.",
    ),
}
CODE = "Write a Python function ordered_unique(xs) that returns a list with duplicates removed, preserving order. Include three short assert examples. Return only Python code."


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


class Client:
    def __init__(self, port):
        self.port = port
        self.model = json.load(self.request("/v1/models"))["data"][0]["id"]
        require("Q5_K_M" in self.model, f"unexpected model at port {port}: {self.model}")
        print(self.model, flush=True)

    def request(self, endpoint, **payload):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        if payload:
            conn.request("POST", endpoint, json.dumps(payload), {"Content-Type": "application/json"})
        else:
            conn.request("GET", endpoint)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError((response.status, response.read()[:500]))
        return response

    def chat(self, messages, thinking=False, **options):
        return self.request(
            "/v1/chat/completions",
            model=self.model,
            temperature=0,
            messages=messages,
            chat_template_kwargs={"enable_thinking": thinking},
            **options,
        )

    def stream(self, label, prompt, thinking=False, limit=256):
        start = time.perf_counter()
        res = self.chat(
            [{"role": "user", "content": prompt}],
            thinking=thinking,
            max_tokens=limit,
            stream=True,
            stream_options={"include_usage": True},
        )
        first = last = None
        content = []
        usage = {}
        stop = None
        for line in res:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            obj = json.loads(line[5:])
            require("error" not in obj, str(obj.get("error")))
            usage = obj.get("usage") or usage
            for choice in obj.get("choices", []):
                delta = choice.get("delta", {})
                stop = choice.get("finish_reason") or stop
                if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                    last = time.perf_counter()
                    first = first or last
                content.append(delta.get("content") or "")
        require(first and last and last > first and stop, f"incomplete stream: {label}")
        count = usage["completion_tokens"]
        rate = (count - 1) / (last - first)
        print(
            f"{label:10} prompt={usage['prompt_tokens']:5} generated={count:3} ttft={first-start:.3f}s "
            f"decode={rate:.1f} tok/s finish={stop}",
            flush=True,
        )
        return "".join(content), rate, count

    def check_tools(self):
        tool = {
            "type": "function",
            "function": {
                "name": "issue_info",
                "description": "Look up one issue by ticket ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"ticket_id": {"type": "string"}},
                    "required": ["ticket_id"],
                    "additionalProperties": False,
                },
            },
        }
        messages = [
            {
                "role": "user",
                "content": "Use issue_info to get ticket UZ-214. After the tool result, give only the owner's name.",
            }
        ]

        def turn():
            return json.load(self.chat(messages, tools=[tool], stream=False, max_tokens=150))["choices"][0][
                "message"
            ]

        msg = turn()
        call = msg["tool_calls"][0]
        require(call["function"]["name"] == "issue_info", "wrong tool")
        require(json.loads(call["function"]["arguments"]) == {"ticket_id": "UZ-214"}, "wrong tool arguments")
        # Synthetic result only. Neither tools nor generated code are executed.
        messages.extend(
            [
                msg,
                {
                    "role": "tool",
                    "name": "issue_info",
                    "tool_call_id": call["id"],
                    "content": '{"ticket_id":"UZ-214","owner":"Anne Rivera","state":"open"}',
                },
            ]
        )
        require("Anne Rivera" in turn()["content"], "tool response ignored")
        print("Tool round trip passed", flush=True)

    def long(self):
        rng = random.Random(2035)
        rows = [
            f"COMP-{i}: shard={rng.randrange(1,90)}; user=dev-{rng.randrange(11,99)}; import=src/tools/file{i%19}.rs"
            for i in range(175)
        ]
        prefix = "Inspect these issue records.\n" + "\n".join(rows)
        for j in (73, 139):
            prompt = prefix + f"\n\nFor COMP-{j} only, return the exact line from the records. No commentary."
            answer, _, _ = self.stream(f"COMP-{j}", prompt, limit=80)
            require(rows[j] in answer, f"missed record {j}")

    def bench(self, repeats):
        samples = {key: [] for key in PROBES}
        for i in range(repeats):
            labels = list(PROBES)
            for key in labels if i % 2 == 0 else labels[::-1]:
                thinking, prompt = PROBES[key]
                _, speed, n = self.stream(key, prompt, thinking, 512)
                require(n == 512, f"{key} ended early; not a matched run")
                samples[key].append(speed)
        rates = {k: statistics.median(v) for k, v in samples.items()}
        print("Median client decode (tok/s):", json.dumps({k: round(v, 1) for k, v in rates.items()}))
        # All four prompts have the same output length, so aggregate by time.
        for label, thinking in (("coding", False), ("reasoning", True), ("all", None)):
            selected = [v for k, v in rates.items() if thinking is None or PROBES[k][0] == thinking]
            print(f"{label:10} {statistics.harmonic_mean(selected):.1f} tok/s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8016)
    p.add_argument("--bench", type=int, default=0, metavar="REPEATS")
    p.add_argument("--long", action="store_true")
    p.add_argument("--tools", action="store_true")
    args = p.parse_args()
    if not 1 <= args.port <= 65535 or args.bench < 0:
        p.error("expected a valid TCP port and nonnegative repeat count")
    client = Client(args.port)
    code, _, _ = client.stream("code", CODE)
    module = ast.parse(code.replace("\x60\x60\x60python", "").replace("\x60\x60\x60", "").strip())
    require(
        any(isinstance(n, ast.FunctionDef) and n.name == "ordered_unique" for n in module.body),
        "function missing",
    )
    require(sum(isinstance(n, ast.Assert) for n in module.body) == 3, "three assertions expected")
    answer, _, _ = client.stream(
        "reason",
        "The sum of two positive integers is 62. One is 8 larger than the other. What are they? Return just the pair, smaller first.",
        True,
        360,
    )
    require("27" in answer and "35" in answer, "incorrect pair")
    if args.tools:
        client.check_tools()
    if args.long:
        client.long()
    if args.bench:
        client.bench(args.bench)
