# Inco's DFlash2 drafter for Qwen4-35B-A3B in uzu

This fork runs [Inco's DFlash2 draft](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (RadixArk's Qwen4 draft
fine-tuned on long contexts) as the speculator of Mirai's
[Qwen4-35B-A3B-M](https://huggingface.co/trymirai/Qwen4-35B-A3B-M), in place of the checkpoint's own Weaver
speculator. Decoding stays lossless: the target verifies every proposed token, so greedy output is unchanged and
sampling keeps its distribution.

## Results

Decode tok/s after the first token, and tokens per verify pass.

| | Mirai's speculator (stock uzu) | Inco DFlash2 + selector (this fork) |
| --- | --- | --- |
| Mirai's release benchmark (`oneoff/london-summary^+3`, `spec:mirai-mixture-fast^3`) | ~149 tok/s, 3.5–3.6 tok/pass | **~160 tok/s**, 3.4–3.5 tok/pass |
| 6 short prompts, greedy (M5 Pro) | 128.7 tok/s, 2.99 tok/pass | **152 tok/s**, 3.53 tok/pass |
| 97K-token prompt, sampled at temperature 1 (M5 Pro) | 142.0 tok/s, 3.55 tok/pass | **152.9 tok/s**, 3.68 tok/pass |

M5 Pro: Apple M5 Pro (16-core GPU, 48 GB). Tokens per pass depend on the model, draft and prompts, not the machine.
Run-to-run variation is a few percent; thermal soak can cost more, so compare runs whose prefill tok/s (which the
drafter does not touch) agree.

## What it adds

- **DFlash2's candidate selector** (`DFlash2SelectorConfig` adapter, `Selector` tree construction): the draft's top 16
  candidates per position are re-scored after their predecessor with DFlash2's low-rank transition, and a best-first
  tree grows over that lattice in one threadgroup kernel (`DFlash2SelectorTree`, Metal and CPU), writing uzu's verify
  trie directly. For a stochastic target it adds the sampler's own Gumbel noise of each depth, so the draft predicts
  the token the target will sample.
- **Next-layer-mix capture** (`target_hidden_reduction: next_layer_mix`): SGLang-trained drafts of Qwen4 read, at each
  target layer id, the mix of the residual streams that the next layer's mixer reads, not the streams' mean. Reading
  the right rows took this draft from 3.09 to 3.83 tokens a pass.
- **An online acceptance model**: each tree grows by calibrated chances,
  `logit(p) = slope * logit(q) + intercept[position]`, refit every 64 trees to the nodes under the paths the target
  accepted (after Splash's `VerifyBudget`), separately for greedy and stochastic targets.
- **`draft_rows`** (off by default): the draft reads only the readout's first stored rows. Mirai's checkpoints store
  common tokens first, so this cuts the draft's readout; it measured +3% greedy and no gain sampled.
- Fixes: literal special-token text in messages (`<|im_end|>`, `<|image_pad|>`, ...) stays text, and a model's
  `generation_config.banned_tokens` is honored (used to ban Qwen4's mid-reasoning `<|endoftext|>`).

The ready speculator is on Hugging Face at
[FygcJoe/Qwen4-35B-A3B-DFlash2-uzu](https://huggingface.co/FygcJoe/Qwen4-35B-A3B-DFlash2-uzu) (Apache-2.0, as Inco's
draft). It was converted with Mirai's [lalamo](https://github.com/trymirai/lalamo), extended to export DFlash2's
selector, record the capture mode and quantize the draft to 4 bits (MLX integers over Hadamard-rotated rows and
columns, as Mirai's speculators store theirs):
`lalamo speculator convert incoai/Qwen4-35B-A3B-DFlash2 --num-target-layers 40 --target-hidden-reduction next_layer_mix --weight-bits 4`.

## Set up

Needs Rust (the toolchain in `rust-toolchain.toml`), Xcode's Metal tools and the Hugging Face CLI (`hf`). Then:

```sh
cargo build --release -p cli
scripts/inco-dflash2/setup.sh models/Qwen4-35B-A3B-M-inco    # downloads Mirai-M (31 GB) and the speculator
target/release/cli server --model models/Qwen4-35B-A3B-M-inco --port 8013
```

`MIRAI_DIR=/path/to/Qwen4-35B-A3B-M` reuses a checkpoint you already have. The server speaks the OpenAI chat
completions API at `http://127.0.0.1:8013/v1`.

### Tree shape

`speculator/shapes.json` (or `UZU_TFM_SHAPE` with the same JSON) sets the tree:

```json
{"default":{"tree_budget":8,"max_tree_depth":8,"dflash_depth_override":8,
            "construction_method":{"type":"Selector","candidates":16,"max_children":4}}}
```

Eight nodes is the sweet spot on this model: fewer accept less at the same step cost, and more cost much more per
step (each tree row routes to its own experts). Add `"draft_rows":97887` to try the narrow draft vocabulary.

## Clients

**OpenCode** (`~/.config/opencode/opencode.json`):

```json
{"provider":{"uzu":{"npm":"@ai-sdk/openai-compatible","name":"uzu","options":{"baseURL":"http://127.0.0.1:8013/v1","apiKey":"local"},
  "models":{"Qwen4-35B-A3B-M":{"reasoning":true,"tool_call":true,"limit":{"context":262144,"output":131072},
    "variants":{"none":{"reasoningEffort":"disabled"},"low":{"reasoningEffort":"low"},"high":{"reasoningEffort":"high"},"xhigh":{"reasoningEffort":"xhigh"}}}}}}}
```

**Pi** (`~/.pi/agent/models.json`, then `pi --provider uzu --model Qwen4-35B-A3B-M`):

```json
{"providers":{"uzu":{"baseUrl":"http://127.0.0.1:8013/v1","api":"openai-completions","apiKey":"local",
  "models":[{"id":"Qwen4-35B-A3B-M","reasoning":true,"input":["text"],"contextWindow":262144,"maxTokens":131072,
    "thinkingLevelMap":{"off":"disabled","minimal":"low","medium":"high","xhigh":"xhigh"}}]}}}
```

uzu's Qwen4 takes reasoning efforts `disabled`, `low`, `high` and `xhigh`. It keeps one conversation's cache, so side
requests (such as a client generating a title) cost the next turn a full prompt read.

**Claude Code**: uzu has no Anthropic endpoint; [`tools/claude-code-bridge`](../tools/claude-code-bridge) translates.
