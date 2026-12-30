# Qwen4 35B Q5_K_M on Uzu

This is a **text-only** loader for the Spellbreak Qwen4-35B-A3B-uncensored
Q5_K_M GGUF on an M5 Mac. It is not a generic GGUF importer. This optional
adapter is **not** the Mirai-M model used for the Fast results.

## Launch

After [preparation](#rebuild), from the checkout root, run:

```sh
q5="$HOME/models/q5-uzu"
INCO_DIR="$q5/Qwen4-35B-A3B-uncensored-Q5_K_M" DSPINE_DIR="$q5/dspine2" \
  bash scripts/inco-dflash2/dual.sh --c30-cache --port 8016
```

Use `--c30` to disable prefix checkpoints. Use **Ctrl+C** to unload the
model. Do not run another large model alongside it on a 48 GB Mac.

- OpenAI base URL: `http://127.0.0.1:8016/v1`
- Model: `Qwen4-35B-A3B-uncensored-Q5_K_M`
- Localhost only. Clients that require an API key can use `local`.
- Check the runtime ID via `GET /v1/models`.

In another terminal, from the checkout root:

```sh
python3 scripts/qwen4-gguf/verify.py --port 8016 --tools --long
```

This checks a streamed Python response via AST, a reasoning answer, a
synthetic tool-call round trip and two lookups in a shared 4.5k-token prefix.
It never executes generated code or invokes a real tool. The script expects
the Q5 model ID, not the diagnostic `plain` alias. Add `--bench 3` for four
512-token probes. Use `--port 8014` to measure Splash separately with Uzu
stopped. Never load both at once.

## What runs

- The original GGUF supplies all target weights. The adapter leaves **241
  packed tensors** in that file and writes a **3.23 GB** safetensors
  companion plus an index of absolute GGUF byte ranges. Keep both files.
- The 40 target layers use Q5_K gate/up, mixed Q5_K and Q6_K down, and
  Q8_0 shared experts. Metal repacks the routed experts into 16 x 256 tiles
  at load without requantizing. The Q5_0 n-gram table stays on disk and
  only requested rows expand to BF16. MXU support is required.
- The prepared `--w8` adapter keeps the dense Q8_0 integer codes with
  Uzu BF16 scales and uses BF16/F32 for the other dense parameters.
  This is not a W4 conversion or a bit-exact replica of another runtime.
- The reference directory supplies configuration, tokenizer, token-row
  permutation and the Weaver drafter. `inco-light` supplies the other
  drafter. Keep these directories in place. The
  GGUF's extra MTP layer and vision input are not used.
- Original file:
  `40845880032` bytes, SHA-256
  `7f9d553eaec1afe0d5ddbfaac249113a7aa0e5120013883bd6b87f7428392a9c`.

## Rebuild

Start with the [hybrid setup](../dspine2/README.md). Use a fresh adapter
directory and a full Mirai-M reference including the stock speculator
and `encoding.json`. The preparation environment used Python 3.13,
NumPy 2.5.5 and gguf 0.19.0.

```sh
q5="$HOME/models/q5-uzu"
python3 scripts/qwen4-gguf/prepare.py \
  --gguf "$HOME/models/Qwen4-35B-A3B-uncensored-Q5_K_M.gguf" \
  --reference "$HOME/models/Qwen4-35B-A3B-M-1208" \
  --inco "$HOME/models/uzu-c30/inco-light" --output "$q5" --w8
```

For C30 only, after preparing the adapter, build a matching draft pack
in an unused directory. The input embeddings are in token order and
the readout is permuted. Both use Q8_0 groups of 32, so the Mirai-M
draft pack is not interchangeable even though token IDs match.

```sh
python3 scripts/dspine2/pack.py "$HOME/models/uzu-c30/tencent" "$q5/inco" "$q5/dspine2" --refine
```

For **engine-only** changes, do not regenerate the adapter:

```sh
cargo +nightly build --locked --release -p cli
cargo +nightly test --locked --release -p uzu-engine --lib -- gguf --test-threads=1
```

## Measurements

On this M5 Pro, one matched comparison with Splash 1.9.2 produced:

| Decode (tok/s) | Uzu Q5 dual | Splash Q5 |
| --- | ---: | ---: |
| Coding | 160.0 | 143.6 |
| Reasoning | 144.3 | 141.3 |
| Combined | 151.8 | 142.5 |

These are harmonic means of per-prompt median client decode rates (three
greedy streams per prompt, equal output lengths, first to last text or
reasoning delta). They measure speed, not quality, and are **not** Mirai
suite results. The reasoning difference is small. Splash had a lower first
token latency on the initial 4,553-token lookup (1.37 vs 2.10 seconds);
for a new question on that same prefix Uzu reused 4,480 tokens (0.096 vs
1.48 seconds). Timings vary with other work and the OS file cache.
