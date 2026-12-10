#!/bin/sh
# Claude Code on a running `uzu server` (default :8013), through the bridge (default :8015).
#   tools/claude-code-bridge/claude-uzu.sh [claude args...]
set -eu
UZU_PORT="${UZU_PORT:-8013}"
BRIDGE_PORT="${UZU_BRIDGE_PORT:-8015}"
MODEL="${UZU_CLAUDE_MODEL:-uzu/Qwen4-35B-A3B-M}"
here=$(cd "$(dirname "$0")" && pwd)

curl -s -m 2 "localhost:$UZU_PORT/v1/models" >/dev/null 2>&1 \
    || { echo "No uzu server on :$UZU_PORT. Start one: cli server --model DIR --port $UZU_PORT" >&2; exit 1; }
if ! curl -s -m 2 "localhost:$BRIDGE_PORT/v1/models" >/dev/null 2>&1; then
    python3 "$here/bridge.py" --port "$BRIDGE_PORT" --upstream "http://127.0.0.1:$UZU_PORT" </dev/null >/dev/null 2>&1 &
    n=0; until curl -s -m 2 "localhost:$BRIDGE_PORT/v1/models" >/dev/null 2>&1; do
        n=$((n + 1)); [ "$n" -gt 20 ] && { echo "The bridge didn't start" >&2; exit 1; }; sleep 1
    done
fi

unset ANTHROPIC_API_KEY
export ANTHROPIC_BASE_URL="http://127.0.0.1:$BRIDGE_PORT" ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL="$MODEL" ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL" ANTHROPIC_SMALL_FAST_MODEL="$MODEL"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="${CLAUDE_CODE_MAX_CONTEXT_TOKENS:-262144}"
export CLAUDE_CODE_AUTO_COMPACT_WINDOW="${CLAUDE_CODE_AUTO_COMPACT_WINDOW:-$CLAUDE_CODE_MAX_CONTEXT_TOKENS}"
export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-131072}"
# uzu keeps one conversation's cache: side requests would evict it and cost the next turn a full prompt read.
export DISABLE_NON_ESSENTIAL_MODEL_CALLS=1
exec claude --model "$MODEL" --disallowedTools WebSearch "$@"
