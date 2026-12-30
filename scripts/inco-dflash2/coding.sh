#!/usr/bin/env bash
# Use the coding profile without editing the model or its default shapes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export UZU_TFM_SHAPE="$(<"$here/coding.json")"
exec "$here/../../target/release/cli" server --model "${MIRAI_DIR:-$HOME/models/Qwen4-35B-A3B-M-inco-w4}" "$@"
