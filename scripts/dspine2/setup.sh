#!/usr/bin/env bash
# Assemble the text-only Mirai-M hybrid without touching a stock checkpoint.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?"Usage: bash scripts/dspine2/setup.sh /path/to/new-model-directory"}
if [[ -e "$out" || -L "$out" ]]; then
    printf 'Choose a fresh directory, not an existing checkpoint: %s\n' "$out" >&2
    exit 1
fi
command -v hf >/dev/null || { echo 'Install the Hugging Face CLI (hf) first.' >&2; exit 1; }
python3 -c 'import numpy'
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(cd "$out" && pwd)
base="$out/source"
mkdir -p "$base/assets"
if [[ -n ${MIRAI_DIR:-} ]]; then
    target=$(cd "$MIRAI_DIR" && pwd)
    for name in model.safetensors tokenizer.json config.json; do
        [[ -f "$target/$name" ]] || { echo "Missing $target/$name" >&2; exit 1; }
        ln -s "$target/$name" "$base/$name"
    done
else
    hf download trymirai/Qwen4-35B-A3B-M model.safetensors tokenizer.json config.json \
        --revision 4d3b9b022df37ee41034b8bf0f52a42b442197ec --local-dir "$base"
fi
printf '%s\n' '{"type":"hanashi","name":"qwen4"}' > "$base/encoding.json"
hf download RayBytes/Qwen4-35B-A3B-DFlash2-uzu model.safetensors config.json LICENSE \
    --revision db547555137998864d35875b999b70d61fa92abb --local-dir "$base/speculator"
hf download tencent/Qwen4-35B-A3B-DSpine2-b8 model.safetensors config.json LICENSE.txt \
    --revision 8b1d19b17fe6ca9231eee11a6302c3782d5c97b7 --local-dir "$out/tencent"
python3 "$here/../inco-dflash2/compact.py" "$base" "$out/inco-light"
python3 "$here/pack.py" "$out/tencent" "$out/inco-light" "$out/dspine2" --refine
printf 'Ready: INCO_DIR=%q DSPINE_DIR=%q\n' "$out/inco-light" "$out/dspine2"
