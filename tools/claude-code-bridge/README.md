# Claude Code bridge

`bridge.py` puts the Anthropic Messages API (`/v1/messages`, which Claude Code speaks) in front of `uzu server`'s
OpenAI chat completions. It translates system prompts, text, images, tool calls and results, thinking and effort,
and streams replies back as Anthropic events. Standard library only.

```sh
target/release/cli server --model models/Qwen4-35B-A3B-M-inco --port 8013   # see docs/inco-dflash2.md
tools/claude-code-bridge/claude-uzu.sh                                       # starts the bridge on :8015, runs claude
```

Claude Code's `medium` effort maps to `high`, as uzu's Qwen4 has no `medium`. Web search is disabled (the local model
has none). `--log FILE` on `bridge.py` writes one JSON line per request: time to first token, tokens, stop reason.
