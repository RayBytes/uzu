#!/usr/bin/env bash
# Use native Weaver; --hybrid also proposes long exact copies from the token history.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=${WEAVER_DIR:-"$HOME/models/Qwen4-35B-A3B-M-1208"}
if [[ ${1:-} == --r20 ]]; then
    model=${WEAVER_DIR:-"$here/../../../weaver-r20"}
    if [[ ! -f "$model/fit.json" || ! -f "$model/speculator/model.safetensors" ]]; then
        printf 'Missing trained R20 checkpoint in %s\n' "$model" >&2
        exit 1
    fi
fi
if [[ ! -f "$model/speculator/config.json" ]] || ! grep -q '"WeaverConfig"' "$model/speculator/config.json"; then
    printf 'Set WEAVER_DIR to a local checkpoint with a Weaver speculator: %s\n' "$model" >&2
    exit 1
fi
unset UZU_TFM_SHAPE
if [[ ${1:-} == --hybrid ]]; then
    shift
    export UZU_TFM_SHAPE="$(<"$here/hybrid.json")"
elif [[ ${1:-} == --r20 || ${1:-} == --budget || ${1:-} == --c21 ]]; then
    unset UZU_WEAVER_CANDIDATES UZU_CANDIDATE_ONLY
    if [[ $1 == --c21 ]]; then
        export UZU_WEAVER_CANDIDATES="$here/c21.f32"
    fi
    shift
    unset UZU_TERMINAL_MODEL
    export UZU_TFM_SHAPE="$(<"$here/weaver-r20.json")"
    export UZU_WEAVER_FLOOR8=0.09
fi
exec "$here/../../target/release/cli" server --model "$model" --host 127.0.0.1 "$@"
