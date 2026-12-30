# Inco's DFlash2 drafter for Qwen4-35B-A3B in uzu

For the M5 Pro hybrid with Tencent DSpine2, start with the
[C30 setup and measurements](../scripts/dspine2/README.md).
The standalone Inco setup and results below are the earlier configuration.

This fork runs [Inco's DFlash2 draft](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (RadixArk's Qwen4 draft
fine-tuned on long contexts) as the speculator of Mirai's
[Qwen4-35B-A3B-M](https://huggingface.co/trymirai/Qwen4-35B-A3B-M), in place of the checkpoint's own Weaver
speculator. Decoding stays lossless: the target verifies every proposed token, so greedy output is unchanged and
sampling keeps its distribution.

## Trained candidate heads (experimental)

From the checkout, with the same local model directories as below:

```sh
bash scripts/inco-dflash2/dual.sh --c22 --port 8013
```

This combines the original compact Inco and native Weaver transformers with
two small trained scoring networks. The target and target sampler are unchanged.
The files next to the launcher are little-endian float32 arrays:
`c21.f32` (8 rows of 5 weights, bias and output weight) and `c22.f32`
(8x8 input layer, 8 biases, 8 output weights and an output bias).
The 512-way Weaver network runs before the four-child bottleneck at T=1,
top-k 20 and top-p .95. The 32-way Inco network includes an off-list outcome
and blends at 55% at T=1. Each route still generates just one tree per pass.

For prompts at least as long as the 4096-token routing window, including
cached prefix tokens, the launcher pins the request to the eight-row
Weaver budget policy instead of extrapolating from a partial prompt.
It still maintains the dual state, so this is not a promise of identical latency.
Use `terminal.sh --budget` as the comparison and rollback, or
`terminal.sh --c21` for the isolated Weaver experiment. Without the flags
or environment overrides, the new heads are disabled.

### C29 for the M5 Pro

From this checkout, after rebuilding the release CLI:

```sh
bash scripts/inco-dflash2/dual.sh --c29 --port 8013
```

This is an opt-in profile. It uses the original compact Inco and Weaver,
the C21/C22 heads and C23 routing, **not** the C28 overlay. It adds
pipelined verification, fused gated residuals, M5 Pro matrix tiles,
direct draft feature gathering, finite-window prefill trimming and
target-verified context copies that can realign after small edits.
There is no new target quantization or change to sampling parameters.
Do not expect bit-identical output across builds: atomic floating-point
reductions can vary even between runs of the same binary.

`--c29-cache` also enables a bounded rollback checkpoint for retries
and edits near the end of long text prompts. This can use up to 128 MiB
extra and split the last prefill chunk. A retry must match every token
up to the checkpoint, and always runs a fresh suffix. No sampled reply
is cached. Use plain `--c29` for independent prompts or
`--no-prefix-cache` to disable all cross-request reuse.

Running `--c23` **on a rebuilt binary** selects the previous flags
but includes shared engine backports. Use the preserved previous
release via `INCO_CLI` to reproduce an original-binary comparison.

### C28 parent scoring (experimental)

Run `bash scripts/inco-dflash2/dual.sh --c28 --port 8013` from this
checkout. This uses C27-pipe's runtime settings and the separate
`../inco-parent28` overlay instead of Race26. It replaces only the
BF16 projection used by Inco's candidate transitions, not the target,
target readout, Inco body or Weaver. Use `--c23` for the control.
This experimental overlay is not distributed with the hybrid.
The Fast averages do not establish a 5% gain on every workload.

### C27 compact scoring and Weaver bursts (experimental)

Run `bash scripts/inco-dflash2/dual.sh --c27 --port 8013` from this
checkout. This profile needs the separate `../inco-race26` draft overlay
(not distributed) and `student26.f32` beside the launcher. The overlay
and Weaver must refer to the same target file. Return to `--c23` for the
original Inco weights and controller. `--c27-pipe` combines C27 with the
C25 schedule below. Neither variant consistently beat C23 across tasks.

* `UZU_SMALL_SCORE=1` permits learned selection for a five-node verifier
  with the original seven lookahead positions. Keep the score weights
  after all seven depth tuples, regardless of the number of nodes verified.
  The original stochastic, temperature and shortlist checks still apply.
* `UZU_QUICK_BURST=1` with elastic Weaver tries a deep first pass on the
  unguarded structured route. Use 16 rows after at least six accepted
  tokens, eight after at most three, otherwise retain the last choice.
  Long-context guards and remaining-capacity checks still win.

This improves the measured coding/agent mean, not every workload.
No changes to the default, sampler, target verification or input routing.

### Pipelined verifier (experimental)

Run `bash scripts/inco-dflash2/dual.sh --c25 --port 8013`. Use `--c23`
to roll back. C25 uses C23's two heads, readout widths, routing and
sampler. It does not enable the C24 selector or change verification depth.

* `UZU_PIPELINED_NGRAM=1` starts the n-gram read after recording the
  first eight decoder steps. Record through step 15 during the read.
  Submit the dependent buffer only after filling the rows, then record
  the rest while those steps run. Only for deep schedules with the
  first n-gram at step 1. Prefill keeps its original schedule.
* `UZU_LINEAR_HAZARDS=1` checks recent buffer ranges for conflicting
  accesses between dispatches. Long independent runs get a conservative
  extra barrier. `UZU_EVENT_WAIT=1` awaits Metal's completion callback
  rather than polling on the inference thread.
* Also enables the existing M5 low-tile and parallel injection paths
  (`UZU_MOE_LOW_TILE=1`, `UZU_PARALLEL_INJECTION=1`).

This helps most when CPU encoding cannot keep the GPU busy. On four
paired, mixed-load Mirai Fast seeds on M5 Pro, mean decode speed rose
4.38% versus C23, but five of 21 tasks were slower. This is not a
guarantee of improvement on an idle Mac or of identical sampled replies.
Keep C23 for long agent sessions: a separate 18-seed replay per task
showed -6.96% on DeepSWE and +1.56% on AppWorld.

### Contextual selector (experimental)

Run `bash scripts/inco-dflash2/dual.sh --c24 --port 8013`. Roll back with
`--c23`. This uses the same target, draft transformers, 97,920-row draft
readouts, long-context routing and Weaver floors as C23. It replaces the
short Inco transition scorer, not the full DFlash transformer.

At temperature 1 on a seven-row, 32-candidate Inco lattice with eight
verification nodes, the new scorer uses the neighboring draft rows to
estimate position ambiguity. It also uses the proposed parent's previous
row score, repeats, candidate margins and transition strength. The model
predicts a distribution over the 32 candidates plus an off-list miss.
Nothing reads future verified tokens. `lattice24.f32` contains 289 little-endian
float32 values: a 16x16 row-major matrix, 16 biases, 16 output coefficients
and one bias. The first layer uses ReLU. `UZU_LATTICE_WEIGHTS` selects
the checkpoint, with `UZU_ACCEPT_BLEND=1` for the full learned score.

The launcher also enables consensus copies on the primary route
(`UZU_SHARED_SPANS=1`), parallel residual injection and `UZU_MOE_LOW_TILE=1`.
For Mirai-M 2048x512 experts on the 16-row Metal matrix path with 5-8
input rows, the latter reuses the low input for the discarded high half
of a matrix tile. Both halves of the weight tile are still needed.
These changes are opt-in. Speed depends on the prompt and generated
text; this is not a quality comparison.

### Adaptive long requests

Run `bash scripts/inco-dflash2/dual.sh --c23 --port 8013` to try the long
request policy. Return to `--c22` to pin long requests to Weaver. No weight
files or sampling parameters change. This is a routing experiment, not a
new trained checkpoint.

The profiles use the same policy below 4096 input tokens and on single-turn
inputs. For longer ChatML histories containing a completed assistant turn,
including a reused prefix, C23 starts on eight-row Weaver.
Each target pass moves a score by the accepted prefix length (capped at
six) minus three. The score saturates at +/-6. At -3 it selects the
five-row Inco verifier; at +3 it returns to Weaver. Five rows use Inco's
existing calibration, not the eight-row transition network. Both caches
track all committed tokens. The inactive draft can batch up to 64 rows
by default and flushes before use.

After a miss on ordinary exact lookup, C23 can also propose a continuation
if two disjoint earlier spans agree: five suffix tokens and seven following
tokens, or three and four. The sampled root is not counted in those following
tokens. The target verifies the proposal using the ordinary per-position
seeds. No tool is executed by the benchmark. Throughput does not grade the
generated solution, and sampled responses need not be byte-identical.

## Single Weaver, eight-row budget

For the local M5 Pro build, run **one** of the following from this checkout:

```sh
scripts/inco-dflash2/terminal.sh --budget --port 8013
scripts/inco-dflash2/terminal.sh --r20 --port 8013
```

Both use seven expansion rounds, four nodes per round, 97,920 draft readout
rows, and prompt lookup. The first uses the original weights. The second requires
the local fine-tune at `../weaver-r20` (or set `WEAVER_DIR` to its directory).
Don't point `WEAVER_DIR` at the fine-tune for a stock-weight comparison.
No extra model or checkpoint is downloaded.

On sampled Weaver trees with a confidence head, `UZU_WEAVER_FLOOR8=0.09`
stops adding branches when even the highest remaining path probability falls
below 9%. The root and best available child are retained. The existing padding
path skips routed expert work on unused rows. This setting is independent of
`UZU_WEAVER_FLOOR` for sixteen-row trees. Both are off by default. The target
still verifies the proposed tokens; changing the tree can change sampled text.
Restart without either option for ordinary Weaver.

## Switching drafts during chat

Opt-in, from this checkout, with the original Weaver checkpoint and a compact Inco
directory that links to the **same** target weights:

```sh
INCO_DIR="$PWD/../inco-light" WEAVER_DIR="$HOME/models/Qwen4-35B-A3B-M-1208" \
  scripts/inco-dflash2/dual.sh --port 8013
```

Stop any other model server first. The launcher uses native draft shapes, not a shared
`UZU_TFM_SHAPE`. It sets `UZU_TERMINAL_MODEL` to the Weaver directory. The two
checkpoints must resolve to the same target weights path. Use these matching drafts
only: the engine checks the vocabulary and feature counts but cannot verify training
compatibility. Do not run parallel instances on a memory-constrained device.

### Long rewrites and command output on M5 Pro

For source-to-source rewrites:

```sh
UZU_EDIT_LOOKUP=1 UZU_WIDE_LOOKUP=1 scripts/inco-dflash2/dual.sh --port 8013
```

On Metal, after the target accepts at least 14 tokens, a successful prompt lookup can
propose a 32-row chain instead of 16. The recurrent verifier uses a 32-row tile only
for the larger pass. Short acceptances or fewer than 32 remaining positions restore
the ordinary lookup limit. This does not widen the neural draft. Expect the largest
benefit on long unchanged stretches, not on new code.

For structured terminal output, independently:

```sh
UZU_ELASTIC_WEAVER=1 UZU_TERMINAL_ROWS=97920 UZU_WEAVER_FLOOR=0.12 \
  scripts/inco-dflash2/dual.sh --port 8013
```

Only the secondary Weaver uses the shorter physical draft readout. A bounded score
accumulates accepted rows above five and falls on shorter passes. At three points
it switches from 8 to 16 nodes until the score returns to zero. The confidence
floor applies only to stochastic 16-node Weaver trees with a confidence head.
The root and first available child survive; below-floor paths become padding,
which the Metal routed experts skip. Returning to Inco resets the score.
The target still samples from the full vocabulary. Different batch shapes can
change floating-point rounding; do not assume identical output at a fixed seed.

For experimental idle-draft batching, prefix the launch command with
`UZU_IDLE_BATCH=64`. Default 0 keeps eager updates. The limit is in accepted
rows, capped at 128. The idle draft stores packed target features in a
bounded GPU buffer instead of projecting each pass immediately. It projects
pending rows before overflow, a new prefill, or its next prediction. The
active draft still projects immediately. At 64 rows with five 2,048-wide
BF16 captures this adds at most 1.25 MiB per draft per chat state. A switch
may require an extra projection batch. Smaller pass times have not reliably
translated to faster end-to-end decoding; this is not a recommended default.

There is one target and one target KV cache. At each pass only one draft proposes.
The target captures the five next-layer mixes for Inco and the five stream means
for Weaver; both draft caches advance on the same accepted rows. This avoids a
second target pass or a history replay **for a draft switch**, at a cost in memory
and projection time even if the current turn never switches. Ordinary prefix-cache
misses can still cause a fresh prefill.

The initial choice is a heuristic on the last text chunk (up to 4,096 tokens):
structured JSON commands favor Weaver; other work starts on Inco. During generation,
roughly every 48 accepted tokens the last 64 tokens are checked for command keys,
code fences and tool-call endings. This is not a general tool classifier. Set
`UZU_DRAFT_TRACE=1` to log choices without prompt contents. Neither draft executes
commands. A long matching suffix can propose a copied span in either mode.

For comparison, `terminal.sh` uses Weaver alone and `terminal.sh --hybrid`
adds copy proposals without a second draft. An experimental optional Weaver
`draft_rows` setting ranks only a prefix of a permuted readout, then remaps
candidate IDs to logical token order. It is off by default: the lower projection
cost did not consistently compensate for missed candidates.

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
[RayBytes/Qwen4-35B-A3B-DFlash2-uzu](https://huggingface.co/RayBytes/Qwen4-35B-A3B-DFlash2-uzu) (Apache-2.0, as Inco's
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
Pass just the inner shape object, without the `default` key, when using `UZU_TFM_SHAPE`.

### Coding profile (opt-in)

After the release build, run this from the checkout. The launcher only sets the shape for its child process.
It defaults to `~/models/Qwen4-35B-A3B-M-inco-w4`. Override it with the **assembled** model directory:

```sh
MIRAI_DIR=models/Qwen4-35B-A3B-M-inco scripts/inco-dflash2/coding.sh --port 8013
```

[coding.json](../scripts/inco-dflash2/coding.json) is specific to the Inco draft and the Mirai-M readout order.
It keeps the eight-row target pass, reads 97,920 physical vocabulary rows in the draft only, and considers 32
candidates for each lookahead position. The target still reads the entire vocabulary. The narrow head can miss
rare identifiers and non-English tokens. To use the full head, remove `draft_rows` from a copy of the shape.

The selector uses `temperature * noise_gain / (1 + depth * noise_decay)` to weight the target's Gumbel draw.
The depth is zero for the first proposal. The coding profile uses gain 0.8 and decay 0.2: further from the root,
the draft is less certain about the logits the target will sample from. These are proposal parameters, not changes
to the target temperature, random seeds or filters. Existing shapes default to 1 and 0.

For sampled proposals the coding profile caps each Gumbel draw at `noise_cap: 4.0` before scaling and
multiplies the predecessor correction by `sampled_transition_gain: 0.75`. It keeps the first child and
stops growing the tree when the best remaining path has less than `sampled_min_path: 0.06` estimated
probability of acceptance. This is a path probability, not a per-token cutoff. The verifier still runs
an eight-row pass, but Metal's grouped MoE kernel skips routed expert work for padded rows in batches
of up to eight. Dense layers and shared experts still run, so a higher cutoff can lose more accepted
tokens than it saves in time. Omit these three settings to restore uncapped draws, unit gain and no
pruning. They are ignored for greedy proposals.

For cost-aware stopping, `sampled_repeat_cost` in [0, 1] multiplies the path floor
when the next best token already appears in the current tree, including the root.
Repeated tokens can reuse routed expert weights even across different branches.
The default multiplier is 1 (unchanged). This changes only when to stop, not
candidate order, the first expansion, or target routing. For example a floor
of 0.12 with a multiplier of 0.8 requires 0.096 on a repeat. No expert IDs or
additional target passes are needed at inference.

The optional `sampled_yield_guard` reverts these three settings for predictable spans. The coding
profile sets it to 3.5 tokens per pass. Each stream starts with an estimate of four; the most recent
accepted length receives a weight of 1/16 when returning to the draft. This adapts to switches between
reasoning and code without inspecting text, requiring a particular chat template or changing the
user's reasoning setting. Remove the guard to apply the same scoring settings throughout a request.

Experimental: set `UZU_DEPTH_PROFILE=unpruned` before starting the server to use separate proposal
weights and noise bounds for the first, second, middle and late positions when the path floor is zero.
With the coding guard this follows recent acceptance per pass. With no guard and a zero floor it is
always active for eligible trees. Set `UZU_DEPTH_PROFILE=1` to also use a separate schedule for pruned
trees. Both options only affect sampled selector trees with seven lookahead rows and budget eight;
they override the corresponding proposal settings, not the target sampler. Leave unset for the
original schedule. Gains varied by seed and workload, particularly on reasoning.

An alternative experiment, `UZU_ACCEPT_BLEND=0.5`, interpolates the calibrated log acceptance
with an 81-parameter estimator trained on sampled target continuations. The estimator allows
for a miss outside the 32 candidates. It applies only at temperature 1, seven lookahead rows,
budget eight, and when the depth schedule above is inactive. Values outside [0,1] disable it.
Leave unset by default: repository coding improved in one run, but two paired Mirai fast
runs showed flat mean speed and lower pooled throughput.

Experimental bandwidth control: `UZU_BRANCH_FLOOR=0.12` filters an eight-node sampled
selector tree with seven lookahead rows **after** expansion. It retains the root and first
proposal, then works from the leaves back to the root. Tokens repeated in the original
tree or at depth four and beyond use 45% of the floor. Every retained descendant keeps
its full path. Discarded rows become ordinary trie padding so the verifier need not fetch
their routed experts. This never removes individual experts from a live token. It can reduce
accepted length, and sampled outputs need not be identical. Unset or zero disables it.

With `prompt_lookup: true`, an exact 32-token suffix match in earlier input or output with a complete continuation
can skip the draft. The target verifies a chain of 16 rows including the current root, accepts only the matching
prefix, and updates both caches. The stream falls back to DFlash when there is no such match or not enough context
left. This mainly helps file rewrites, not novel code. Other shapes default to lookup off. Independently of shape,
the disk-backed n-gram table caches up to 16 MiB of immutable records per table, including tags.

For copy-heavy rewrites, try `UZU_EDIT_LOOKUP=1 scripts/inco-dflash2/dual.sh --port 8013`.
This requires prompt lookup. After the initial 32-token match, a request-local cursor can
resume from a unique eight-token match within eight tokens of its projected position.
It expires after 40 new tokens without a match. Two matching observed substitutions of
one to eight tokens let it propose the replacement on later occurrences. This only
changes proposals: every token still goes through the target. No text or substitution
is retained by the cursor across requests. Leave it unset for general use; coincidental
matches can waste a pass, and changing the verification tree can affect sampled outputs.

### Compact coding draft

For the Mirai-M output stack, you can keep just the successor vectors for the 97,920 physical
columns actually scored by the coding draft. This saves about 73 MiB of BF16 selector data, not
73 MiB per pass: only shortlisted rows are fetched during a pass. No approximate quantization or
additional shortlist restriction is involved. Root tokens still use the entire predecessor table.

```sh
python3 scripts/inco-dflash2/compact.py ~/models/Qwen4-35B-A3B-M-inco-w4 ../inco-light
MIRAI_DIR="$PWD/../inco-light" scripts/inco-dflash2/coding.sh --port 8013
```

Use a fresh destination. Keep the source target installed: the new directory links to it. Only
the speculator files are copied/repacked. The compact draft requires this fork, the same physical
vocabulary order, and the same prefix length as when it was packed. The loader checks the token
mapping before running any kernels. Use the original checkpoint for other draft widths.

For a smaller **lossy** alternative, use a Python environment with NumPy and pass
`--q8` to the packer. Start from the original W4 model, not the already packed directory:

```sh
python3 scripts/inco-dflash2/compact.py ~/models/Qwen4-35B-A3B-M-inco-w4 ../inco-q8 --q8
MIRAI_DIR="$PWD/../inco-q8" scripts/inco-dflash2/coding.sh --port 8013
```

The Q8 option changes only the two selector tables. Each row contains signed int8
coefficients followed by a little-endian BF16 scale (rank must be even). CPU and
Metal read these rows directly. Both formats retain every predecessor, including
roots outside the proposal vocabulary. For this model the draft file is 245 MB
instead of 333 MB. This does not quantize the target or imply a decode speedup.

### Measuring changes

On Metal, `UZU_PARALLEL_INJECTION=1` selects a smaller output tile for deep BF16
8-by-4 residual projections. It spreads the 32 independent dots over 32 workgroups
instead of two without changing the K reduction. This improves isolated M5 Pro
kernel latency, but whole-request results are mixed. It is off by default.
For an isolated A/B check run
`cargo test --release --offline -p uzu-engine --lib -- measure_residual_injection --ignored --nocapture`.
Set the flag before starting the server, not between requests.

```sh
model=~/models/Qwen4-35B-A3B-M-inco-w4
bench=scripts/inco-dflash2/bench.py
python3 "$bench" "$model" --coding --tasks go sync ui graph swift review --seed 101 --tokens 768 --temp 1 0
python3 "$bench" "$model" --coding --tasks diff lease ini plan ring rebase form clock --seed 803 --tokens 1024
python3 "$bench" "$model" --coding --tasks lexer race merge path hooks window pool logs --seed 1511 --tokens 1024
python3 "$bench" "$model" --coding --tasks edit --tokens 3400 --temp 0
python3 "$bench" "$model" --coding --tasks audit tests --tokens 1200 --seed 227 \
    --prefix crates/uzu-engine/src/engine/language_model/stream/stream.rs
```

For an engine comparison, repeat without `--coding` and pass `--cli /path/to/original/cli` (unset
`UZU_TFM_SHAPE` first). Without either option this exercises the current binary with the model's own shape.
The script uses one local server, a warm-up per temperature, top-k 20 and top-p 0.95. It reports server decode
throughput as total decoded tokens divided by total decode time; TTFT is separate. `--out FILE` appends
per-request JSON including a message digest. The edit task also checks the expected rename. Compare several
runs and tokens per verify pass, not just tok/s. A seed is not a guarantee of byte-identical output on Metal.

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
