"""Anthropic Messages API in front of uzu's OpenAI chat completions, for Claude Code.

    bridge.py [--port 8015] [--upstream http://127.0.0.1:8013] [--model Qwen4-35B-A3B-M] [--log FILE]

Claude Code speaks /v1/messages; `uzu server` speaks /v1/chat/completions. This translates requests
(system, text, images, tool calls and results, thinking, effort) and streams replies back as Anthropic
SSE events. Any model name is accepted and served by the one model uzu has loaded. One JSON line per
request goes to --log: time to first token, streamed span, tokens, stop reason.
"""

import argparse, http.client, json, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8015)
ap.add_argument("--upstream", default="http://127.0.0.1:8013")
ap.add_argument("--model", default="Qwen4-35B-A3B-M")
ap.add_argument("--log")
args = ap.parse_args()
UP = urlsplit(args.upstream)
# Claude Code's efforts to those uzu's Qwen4 takes (low, high, xhigh), as Mirai's own benchmarks map them.
EFFORTS = {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
log_lock = threading.Lock()


def log(record):
    if args.log:
        with log_lock, open(args.log, "a") as f:
            f.write(json.dumps(record) + "\n")


# ---------- Anthropic request -> OpenAI request ----------

def text_of(content):
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content or [] if block.get("type") == "text")


def image_part(block):
    source = block.get("source", {})
    url = source.get("url") if source.get("type") == "url" else f"data:{source.get('media_type')};base64,{source.get('data')}"
    return {"type": "image_url", "image_url": {"url": url}}


def to_openai(req):
    messages = []
    system = text_of(req.get("system") or "")
    if system:
        messages.append({"role": "system", "content": system})
    for message in req["messages"]:
        content = message["content"] if isinstance(message["content"], list) else [{"type": "text", "text": message["content"]}]
        if message["role"] == "assistant":
            out = {"role": "assistant", "content": "".join(b.get("text", "") for b in content if b["type"] == "text")}
            # Past reasoning goes back as uzu's reasoning channel, which keeps its prefix cache matching.
            reasoning = "".join(b.get("thinking", "") for b in content if b["type"] == "thinking")
            if reasoning:
                out["reasoning_content"] = reasoning
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b.get("input", {}))}}
                     for b in content if b["type"] == "tool_use"]
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
            continue
        parts, result_images = [], []
        for block in content:
            if block["type"] == "tool_result":
                inner = block.get("content")
                inner = inner if isinstance(inner, list) else [{"type": "text", "text": inner or ""}]
                text = text_of(inner)
                messages.append({"role": "tool", "tool_call_id": block["tool_use_id"],
                                 "content": ("Error: " + text) if block.get("is_error") else text})
                result_images += [image_part(x) for x in inner if x.get("type") == "image"]
            elif block["type"] == "text":
                parts.append({"type": "text", "text": block["text"]})
            elif block["type"] == "image":
                parts.append(image_part(block))
        # Tool messages carry text only: images a tool returned follow them in a user message.
        parts = result_images + parts
        if parts:
            messages.append({"role": "user", "content": parts})
    out = {"model": args.model, "messages": messages, "stream": True, "stream_options": {"include_usage": True}}
    if req.get("max_tokens"):
        out["max_tokens"] = req["max_tokens"]
    for key in ("temperature", "top_p", "top_k"):
        if key in req:
            out[key] = req[key]
    tools = [t for t in req.get("tools") or [] if "input_schema" in t]
    if tools:
        out["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                          "parameters": t["input_schema"]}} for t in tools]
        choice = req.get("tool_choice") or {}
        if choice.get("type") == "any":
            out["tool_choice"] = "required"
        elif choice.get("type") == "tool":
            out["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
        elif choice.get("type") == "none":
            out["tool_choice"] = "none"
    effort = (req.get("output_config") or {}).get("effort")
    if (req.get("thinking") or {}).get("type") == "disabled":
        out["reasoning_effort"] = "disabled"
    elif effort in EFFORTS:
        out["reasoning_effort"] = EFFORTS[effort]
    return out


def sse(writer, event, data):
    writer.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
    writer.flush()


def anthropic_error(status, message):
    kind = {400: "invalid_request_error", 404: "not_found_error", 429: "rate_limit_error"}.get(status, "api_error")
    return {"type": "error", "error": {"type": kind, "message": message}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def reply_json(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0].rstrip("/") in ("/v1/models", "/models"):
            return self.reply_json(200, {"data": [{"type": "model", "id": f"uzu/{args.model}", "display_name": f"uzu {args.model}"}]})
        self.reply_json(404, anthropic_error(404, self.path))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        path = self.path.split("?")[0]
        if path.endswith("/v1/messages/count_tokens"):
            # uzu has no counting endpoint; about four characters a token.
            return self.reply_json(200, {"input_tokens": len(json.dumps(body.get("messages", ""))) // 4 + len(json.dumps(body.get("system", ""))) // 4})
        if not path.endswith("/v1/messages"):
            return self.reply_json(404, anthropic_error(404, path))
        self.messages(body)

    def messages(self, req):
        t0 = time.time()
        try:
            connection = http.client.HTTPConnection(UP.hostname, UP.port, timeout=24 * 3600)
            connection.request("POST", "/v1/chat/completions", json.dumps(to_openai(req)).encode(),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
        except OSError as error:
            return self.reply_json(529, anthropic_error(529, f"uzu is not reachable at {args.upstream}: {error}"))
        if response.status != 200:
            text = response.read().decode(errors="replace")
            log(dict(t0=t0, status=response.status, error=text[:500]))
            return self.reply_json(response.status if response.status in (400, 404, 413, 429) else 500,
                                   anthropic_error(response.status, text[:2000]))
        if not req.get("stream"):
            return self.blocking(req, response, t0)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        result = self.translate(req, response, self.wfile)
        first_at = result.pop("first_at", None)
        log(dict(t0=t0, wall=time.time() - t0, ttft=(first_at - t0) if first_at else None, **result))

    def blocking(self, req, response, t0):
        """Collect the stream into one Messages response (Claude Code streams; other clients may not)."""
        events = []

        class Collector:
            def write(self, data):
                for chunk in data.decode().split("\n\n"):
                    if chunk.startswith("event: "):
                        events.append(json.loads(chunk.split("data: ", 1)[1]))

            def flush(self):
                pass

        result = self.translate(req, response, Collector())
        if result.get("error"):
            return self.reply_json(500, anthropic_error(500, result["error"]))
        message = events[0]["message"]
        blocks = {}
        for event in events:
            if event["type"] == "content_block_start":
                blocks[event["index"]] = dict(event["content_block"])
            elif event["type"] == "content_block_delta":
                block, delta = blocks[event["index"]], event["delta"]
                if delta["type"] == "text_delta":
                    block["text"] += delta["text"]
                elif delta["type"] == "thinking_delta":
                    block["thinking"] += delta["thinking"]
                elif delta["type"] == "signature_delta":
                    block["signature"] = delta["signature"]
                elif delta["type"] == "input_json_delta":
                    block["_json"] = block.get("_json", "") + delta["partial_json"]
            elif event["type"] == "message_delta":
                message.update(event["delta"])
                message["usage"] = event["usage"]
        for block in blocks.values():
            if block["type"] == "tool_use":
                block["input"] = json.loads(block.pop("_json", "") or "{}")
        message["content"] = [blocks[i] for i in sorted(blocks)]
        result.pop("first_at", None)
        log(dict(t0=t0, wall=time.time() - t0, **result))
        self.reply_json(200, message)

    def translate(self, req, response, writer):
        sse(writer, "message_start", {"type": "message_start", "message": {
            "id": "msg_" + uuid.uuid4().hex[:24], "type": "message", "role": "assistant", "model": req.get("model"),
            "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
        index, open_kind, tools = -1, None, {}
        first = last = finish = None
        usage, chunks, error = {}, 0, None

        def open_block(kind, block):
            nonlocal index, open_kind
            close_block()
            index += 1
            open_kind = kind
            sse(writer, "content_block_start", {"type": "content_block_start", "index": index, "content_block": block})

        def close_block():
            nonlocal open_kind
            if open_kind is None:
                return
            if open_kind == "thinking":
                sse(writer, "content_block_delta", {"type": "content_block_delta", "index": index,
                                                    "delta": {"type": "signature_delta", "signature": "uzu"}})
            sse(writer, "content_block_stop", {"type": "content_block_stop", "index": index})
            open_kind = None

        def delta(kind, payload):
            sse(writer, "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": kind, **payload}})

        buffer = b""
        while True:
            chunk = response.read1(65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                event = json.loads(line[5:])
                if event.get("error"):
                    error = (event["error"] or {}).get("message") or json.dumps(event["error"])
                    continue
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    d = choice.get("delta") or {}
                    finish = choice.get("finish_reason") or finish
                    if d.get("reasoning_content") or d.get("content") or d.get("tool_calls"):
                        now = time.time()
                        first = first or now
                        last = now
                        chunks += 1
                    if d.get("reasoning_content"):
                        if open_kind != "thinking":
                            open_block("thinking", {"type": "thinking", "thinking": "", "signature": ""})
                        delta("thinking_delta", {"thinking": d["reasoning_content"]})
                    if d.get("content"):
                        if open_kind != "text":
                            open_block("text", {"type": "text", "text": ""})
                        delta("text_delta", {"text": d["content"]})
                    for call in d.get("tool_calls") or []:
                        position = call.get("index", len(tools))
                        function = call.get("function") or {}
                        if position not in tools:
                            open_block(f"tool{position}", {"type": "tool_use", "id": call.get("id") or "toolu_" + uuid.uuid4().hex[:20],
                                                           "name": function.get("name"), "input": {}})
                            tools[position] = index
                        if function.get("arguments"):
                            sse(writer, "content_block_delta", {"type": "content_block_delta", "index": tools[position],
                                                                "delta": {"type": "input_json_delta", "partial_json": function["arguments"]}})
        close_block()
        if error:
            sse(writer, "error", anthropic_error(500, error))
            return dict(error=error)
        stop = "tool_use" if tools else {"length": "max_tokens"}.get(finish, "end_turn")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        output = usage.get("completion_tokens") or chunks
        sse(writer, "message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                      "usage": {"input_tokens": (usage.get("prompt_tokens") or 0) - cached,
                                                "cache_read_input_tokens": cached, "output_tokens": output}})
        sse(writer, "message_stop", {"type": "message_stop"})
        return dict(prompt=usage.get("prompt_tokens"), cached=cached, output=output, stop=stop, finish=finish,
                    first_at=first, span=(last - first) if first else None)


ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
