#!/usr/bin/env bash
# Assembles a uzu model folder for Qwen4-35B-A3B: Mirai's Qwen4-35B-A3B-M checkpoint with Inco's DFlash2 draft
# (4-bit, with its candidate selector) as the speculator.
#
#   scripts/inco-dflash2/setup.sh [OUTPUT_DIR]          (default: models/Qwen4-35B-A3B-M-inco)
#
# Needs the Hugging Face CLI (`hf`) and about 32 GB of disk. MIRAI_DIR=/path/to/Qwen4-35B-A3B-M links a checkpoint
# you already have instead of downloading it (31 GB).
set -euo pipefail

out=${1:-models/Qwen4-35B-A3B-M-inco}
speculator_repo=${SPECULATOR_REPO:-RayBytes/Qwen4-35B-A3B-DFlash2-uzu}

mkdir -p "$out/assets"
out=$(cd "$out" && pwd)

# 1. The target checkpoint.
if [ -n "${MIRAI_DIR:-}" ]; then
    for file in model.safetensors tokenizer.json; do
        ln -sfn "$(cd "$MIRAI_DIR" && pwd)/$file" "$out/$file"
    done
    cp "$MIRAI_DIR/config.json" "$out/config.json"
else
    hf download trymirai/Qwen4-35B-A3B-M --local-dir "$out" --exclude 'speculator/*' 'assets/*'
fi
# A local folder needs its chat encoding named (the registry supplies it otherwise).
echo '{"type":"hanashi","name":"qwen4"}' > "$out/encoding.json"

# 2. The speculator: Inco's draft converted for uzu (see docs/inco-dflash2.md), with the tree uzu grows from it.
rm -rf "$out/speculator"
hf download "$speculator_repo" config.json model.safetensors shapes.json --local-dir "$out/speculator"
rm -rf "$out/speculator/.cache"

# 3. Qwen4 can end a long reasoning block with <|endoftext|> (248044) mid-thought; only <|im_end|> ends a turn.
python3 - "$out/config.json" <<'EOF'
import json, sys
path = sys.argv[1]
config = json.load(open(path))
config["generation_config"]["banned_tokens"] = [248044]
json.dump(config, open(path, "w"))
EOF

echo "Ready: $out"
echo "Serve it: target/release/cli server --model $out --port 8013"
