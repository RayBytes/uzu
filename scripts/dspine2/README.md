# Qwen4-35B-A3B DSpine2-b8 v2 on Metal

This port uses the [181-tensor Tencent checkpoint](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8/tree/8b1d19b17fe6ca9231eee11a6302c3782d5c97b7)
and the [DSpine implementation](https://github.com/Tencent/DSpine/tree/bf22f17d1d86766fe5c5d696a2ce0aa94d68d7d5)
as references. It supports the Mirai-M Qwen4 target and the
[prepared Spellbreak adapter](../qwen4-gguf/README.md) with its own
target-specific pack. It is not a loader
for the older 244-tensor prototype, arbitrary GGUFs or other model families.

## Set up the hybrid

Start with the [build and launch commands](../../README.md#run-the-hybrid).
[setup.sh](setup.sh) pins the target, the Uzu conversion of Inco DFlash2
and the Tencent v2 checkpoint. It builds both draft packs locally. No
target or draft checkpoints are supplied in this repository. The tiny
selector coefficients next to the launcher are part of the engine.

To reuse [the benchmarked Mirai-M checkpoint](https://huggingface.co/trymirai/Qwen4-35B-A3B-M/tree/4d3b9b022df37ee41034b8bf0f52a42b442197ec)
instead of downloading 31 GB again, run this **instead of** the setup
step in the root README:

```sh
MIRAI_DIR=/path/to/Qwen4-35B-A3B-M bash scripts/dspine2/setup.sh "$HOME/models/uzu-c30"
```

Keep the source in place. The script links the original target, keeps
its generation settings and makes a text-only configuration. It does not
require a stock Weaver draft. It refuses to overwrite an existing directory.

## M5 Pro results

Mean decode tokens/s on a MacBook Pro (16 GPU cores, 48 GB), same
Mirai-M target weights and tokenizer. The hybrid includes the fork's
Metal and verifier changes. This is not an isolated swap of drafters.

| Mirai Fast | Stock uzu 0.7.16 | Uzu fork (`--c30`) | Change |
|---|---:|---:|---:|
| All 21 prompts | 150.5 | 179.9 | +19.5% |
| Coding/agents (5) | 178.5 | 214.2 | +20.0% |
| High/xhigh reasoning (16) | 147.0 | 181.0 | +23.1% |
| DeepSWE and AppWorld (2) | 129.9 | 182.8 | +40.7% |

The [0.7.16 release protocol](https://github.com/trymirai/uzu/blob/0.7.16/scripts/benchmarks/release_summary.py)
used the [Fast mixture](https://huggingface.co/datasets/trymirai/benchmarks-mixture)
with three sampled generations per prompt, temperature 1, top-k 20,
top-p 0.95, native caps, no prefix checkpoint and separate sequential
engine runs. Each prompt contributes equally. The stock result is one
sweep; the fork result averages two sweeps (175.6 and 184.2 tok/s)
on the same build with C31 disabled. The earlier direct comparison
measured 176.6 tok/s on the preceding C30 build. Rates exclude prefill.

The subsets overlap. Coding includes TerminalBench 2.1, Science and 3,
DeepSWE and AppWorld. The aggregate is not a promise for every prompt:
LTB fell from 144.1 to 125.0 tok/s. These are not results for Mirai Slow.

## Make just the DSpine2 pack

Skip this if you used setup.sh. With an existing compact Inco target,
set the paths for your layout. From the checkout root with Python 3
and NumPy:

```sh
python3 scripts/dspine2/pack.py /path/to/tencent /path/to/inco-light /path/to/new-pack --refine
```

The source directory contains the pinned model.safetensors, config.json and
LICENSE.txt. The packer checks the checkpoint digest, checks that the two
target row permutations are complete and consumes all source tensors. Use
a **fresh** output directory. This is a one-time conversion, not a startup
step. Do not reuse the result after changing the target weights: its 8,192
core input/output rows and 97,920-row gather head come from the target.
The default uses W4 affine groups of 64 for the draft projections, W8 for
the small core readout, and a dense BF16 table only for sparse tail gathers.
The target is never written to.

## Serving

From the checkout root, choose **one** of the following:

```sh
export INCO_DIR="$HOME/models/uzu-c30/inco-light"
export DSPINE_DIR="$HOME/models/uzu-c30/dspine2"
# C30: compact Inco for short prompts, DSpine2 for long contexts and commands.
bash scripts/inco-dflash2/dual.sh --c30 --port 8013
# Same policy, with a reusable checkpoint for long prompt prefixes.
bash scripts/inco-dflash2/dual.sh --c30-cache --port 8013
# C31: opt-in, experimental hardware-aware trees. Rebuild the CLI first.
bash scripts/inco-dflash2/dual.sh --c31-cache --port 8013
# Force DSpine2 for every speculative request, without loading Inco.
bash scripts/inco-dflash2/dual.sh --dspine2 "$DSPINE_DIR" --port 8013
```

These launchers use the locally built CLI and bind to loopback. For a
different layout set `INCO_DIR` to the target with its Inco speculator
and `DSPINE_DIR` to the converted pack. Stop any other loaded 35B server
first. Use the model ID from `GET /v1/models` (here `inco-light`).

The hybrid chooses once at prefill using total prompt length, including
any restored prefix. At 2,048 tokens or more it uses DSpine2. Below that
it starts with Inco unless the existing command-format detector fires.
It can hand off to DSpine2 on committed structured output. Neither the
benchmark identifier nor a prompt list is an input. It does not run two
drafts per step or load Weaver. The supported compact capture is exactly
the five mixer inputs already used by Inco. Other captures fail at load.

## Model contract

The proposal reads five normalized mixer inputs, three committed boundary
rows of each of two GDN layers, recurrent states and five target QSA caches.
The private history is 11 BF16 rows. Draft attention borrows uncommitted
suffix slots only; verification overwrites them. Above the dense window it
reuses the last committed target row's sparse block IDs. It drops local and
provisional IDs before appending a fresh 128-token window and the causal
part of the current draft. No second index scoring or top-k is required.
The two token-bridge hops use the top 16 of 8,192 target words.
The tail evaluates multiple predecessor hypotheses in one 16-row batch.
The target verifier still samples every accepted edge, including any
continuation from earlier context. No speculative score substitutes for
a target logit. Different verifier shapes and floating-point reduction
order mean fixed seeds do not guarantee byte-identical generated text.

The learned confidence head is a proposal-only 12-16-1 MLP fitted on
non-Mirai traces. The released tree reserves eight rows. Only padding may
be removed to hit the five-row kernel tier. A complete single chain may
forecast eight more tokens if its last six IDs match a prior continuation.
This is separate from C29's copy path over already committed matches.

## C31: cost-aware trees (experimental)

`--c31` and `--c31-cache` use the C30 pack, target, routing and verifier.
For sampled eight-row trees only, both selectors compare the normal tree
against four learned ways to exchange one or two leaves, plus a one-leaf
extension when padding is available. No second draft or extra readback.
The replacement must retain all internal nodes, the first edge and at
least 99% of **predicted** yield. Complete eight-token chains bypass the
policy. DSpine2 will not grow from five to six rows and lose the smaller
verifier tier. Greedy requests keep the original selector.

The decision uses estimated committed tokens per millisecond, not measured
router IDs from the current pass. The small tables in `common/c31_weights.h`
and `dflash2_selector/c31_weights.rs` are generated together by
[`fit_c31.py`](fit_c31.py). The input is the archived **training** portion
of the M5 Pro repository route capture, not Mirai. These training traces
are not distributed or required to run the checked-in selectors.
Mask bits are best-first ranks, not preorder rows. The four alternatives
are fitted on observed cores; costs and acceptance of *unexecuted* edges
are estimates. Neither candidate probabilities nor expert estimates can
override the target sampler. This is not a performance or quality result.

Set `C31_ROUTE=spine` or `C31_ROUTE=inco` to change just one route.
Both are enabled by default for C31. The launcher rejects stale CLIs.
Use `--c30` on the same binary as the control.

## Device checks

The tests with no real-model dependency cover pack layout, history,
recurrent mixing, sparse blocks, conditional and marginal probabilities
against the PyTorch reference, tree shape and continuation behavior. The opt-in snapshot
test requires the installed target and pack, and runs with the GPU free:

```sh
python3 -m unittest discover -s scripts/dspine2
cargo test --release --offline -p uzu-engine --lib -- dspine2 --test-threads=1
cargo test --release --offline -p uzu-engine --lib -- lookup --test-threads=1
TEST_MODEL="$INCO_DIR" UZU_DSPINE2="$DSPINE_DIR" \
  UZU_WIDE_LOOKUP=1 UZU_SPINE_VERIFY=1 UZU_FUSED_GATED=1 UZU_LINEAR_HAZARDS=1 \
  cargo test --release --offline -p uzu-engine --lib -- --ignored dspine2_preserves_committed_target --test-threads=1
```

For profiling, `UZU_SPINE_TRACE=1` writes route, tree size, live rows,
accepted length and timing to stderr, not proposal-token contents.
