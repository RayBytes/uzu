//! Metal implementation of Tencent's 181-tensor Qwen4 DSpine2-b8.
//! Reuses Uzu linears, the target vocabulary, and native packed attention.
//! See scripts/dspine2/pack.py for the corresponding on-disk format.

use std::path::Path;

use super::{
    MetalKernels, SpineBlocksMetalKernel, SpineChoicesMetalKernel, SpineConfidenceMetalKernel, SpineContextMetalKernel,
    SpineConvMetalKernel, SpineEntryMetalKernel, SpineExpectMetalKernel, SpineGdnConvMetalKernel,
    SpineGdnGateMetalKernel, SpineGdnScanMetalKernel, SpineParentsMetalKernel, SpinePointMetalKernel,
    SpineRescoreMetalKernel, SpineRmsMetalKernel, SpineRotateMetalKernel, SpineTailInputMetalKernel,
    SpineTokenAttentionMetalKernel, SpineTreeMetalKernel,
};
use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, Context, Kernels,
            gpu_types::{qkv_norm::QKVNormParams, rope::RoPEKind, trie::TrieNode},
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, AttentionPrepareKernel,
                attention::KeyBlocks, matmul::MatmulA, radix_top_k_small::RadixTopKSmall,
            },
        },
        metal::{Metal, command_buffer::MetalCommandBufferEncoding as Cb, context::MetalContext},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        embedding::Embedding,
        linear::{InputAccess, InputPreparationMode, Linear, OutputBasis, OutputRows, OutputStack},
        mixer::{MixerState, attention::AttentionState, delta_net::DeltaNetState},
        sampling::{PRng, SamplingMethod},
        transformer::TransformerState,
    },
    safetensors::{ParameterLoader, ParameterTree},
    speculators::{
        dflash_tfm::{DFlashSpeculatorLoadError, DFlashTreeError, TreeProposal},
        dspine2::{DSpine2, History},
    },
    utils::file,
};

mod weights;

#[cfg(test)]
#[path = "../../../../../unit/backends/metal/kernel/dspine2_test.rs"]
mod tests;

type Global = <Metal as Backend>::GlobalGpuBuffer;
type Scratch = <Metal as Backend>::ScratchBuffer;
struct Matrix {
    stack: OutputStack<Metal>,
    cols: u32,
}
type Attention = <MetalKernels as Kernels>::AttentionKernel;
type Prepare = <MetalKernels as Kernels>::AttentionPrepareKernel;
type TopK = <MetalKernels as Kernels>::RadixTopKSmall;
type LoadError = DFlashSpeculatorLoadError<Metal>;
type Error = DFlashTreeError<Metal>;
type Result<T> = std::result::Result<T, Error>;
const H: u32 = 2048;
const ROW: usize = H as usize * 2;
const B: u32 = 7;

struct Conv {
    norm: Global,
    base: Global,
    projection: Matrix,
}

struct Gdn {
    qkv: Matrix,
    zab: Matrix,
    conv: Global,
    decay: Option<Global>,
    norm: Global,
    out: Matrix,
}

struct Layer {
    inject: Matrix,
    attn: Conv,
    mlp: Conv,
    qkvg: Matrix,
    qk_norm: Global,
    q_scale: Global,
    sink: Global,
    out: Matrix,
    adapter_down: Matrix,
    adapter_up: Matrix,
    gdn: Option<Gdn>,
    gu: Matrix,
    down: Matrix,
}

struct Hop {
    read_norm: Global,
    state_norm: Global,
    emb_norm: Global,
    gu: Matrix,
    up: Matrix,
    write: Matrix,
}

struct Weights {
    aux_norm: Global,
    aux_down: Matrix,
    aux_up: Matrix,
    eh_norm: Global,
    mtp: Matrix,
    slots: Matrix,
    slot_up: Vec<Matrix>,
    slot_embed: Global,
    ctx: Matrix,
    ctx_norm: Global,
    fusion: Global,
    layers: Vec<Layer>,
    final_norm: Global,
    lm_core: Matrix,
    emb_core: Global,
    beta: Global,
    pfx_q: Matrix,
    pfx_kv: Matrix,
    hops: Vec<Hop>,
    tail_norm: Global,
    tail_gu: Matrix,
    tail_down: Matrix,
    tail_head: Global,
    tokens: Global,
}

struct Ops {
    rms: SpineRmsMetalKernel,
    point: SpinePointMetalKernel,
    context: SpineContextMetalKernel,
    entry: SpineEntryMetalKernel,
    conv: SpineConvMetalKernel,
    rotate: SpineRotateMetalKernel,
    prepare: Prepare,
    attention: Attention,
    blocks: SpineBlocksMetalKernel,
    gdn_conv: SpineGdnConvMetalKernel,
    gdn_scan: [SpineGdnScanMetalKernel; 2],
    gdn_gate: SpineGdnGateMetalKernel,
    top: TopK,
    expect: SpineExpectMetalKernel,
    token_attention: SpineTokenAttentionMetalKernel,
    parents: SpineParentsMetalKernel,
    tail_input: SpineTailInputMetalKernel,
    rescore: SpineRescoreMetalKernel,
    choices: SpineChoicesMetalKernel,
    confidence: SpineConfidenceMetalKernel,
    tree: [SpineTreeMetalKernel; 2],
}

struct Params {
    cols: u32,
    k: u32,
    width: u32,
    budget: u32,
    noise: f32,
    decay: f32,
    cap: f32,
    inv_temp: f32,
    blend: f32,
    floor: f32,
    cost: f32,
    learn: bool,
}

pub struct MetalDSpine2 {
    ops: Ops,
    w: Weights,
    params: Params,
}

fn load_err(e: impl std::fmt::Display) -> LoadError {
    LoadError::DSpine2(e.to_string())
}

fn err(e: impl std::fmt::Display) -> Error {
    Error::DSpine2(e.to_string())
}

fn temp(
    cb: &mut Cb,
    len: usize,
) -> Result<Scratch> {
    cb.allocate_scratch(len).map_err(Error::Backend)
}

// Some projections share normalized inputs or read consecutive slices.
// Borrow those directly rather than allocating and blitting temporary rows.
fn project_ref(
    cb: &mut Cb,
    w: &Matrix,
    x: impl BufferRef<Backend = Metal>,
    n: u32,
) -> Result<Scratch> {
    w.stack.encode_input(MatmulA::full_precision(x), n, OutputRows::<&Scratch>::Prefix(w.cols), cb).map_err(err)
}

fn project(
    cb: &mut Cb,
    w: &Matrix,
    x: Scratch,
    n: u32,
) -> Result<Scratch> {
    w.stack.encode(x, n, cb).map_err(err)
}

impl Ops {
    fn rms(
        &self,
        cb: &mut Cb,
        x: impl BufferRef<Backend = Metal>,
        weight: &Global,
        n: u32,
        per_row: bool,
    ) -> Result<Scratch> {
        let mut out = temp(cb, n as usize * ROW)?;
        self.rms.encode(
            x,
            weight,
            &mut out,
            n,
            if per_row {
                H / 4
            } else {
                0
            },
            cb,
        );
        Ok(out)
    }

    fn point(
        &self,
        cb: &mut Cb,
        a: impl BufferRef<Backend = Metal>,
        b: impl BufferRef<Backend = Metal>,
        op: u32,
        dim: u32,
        n: u32,
    ) -> Result<Scratch> {
        let mut y = temp(cb, (n * dim * 2) as usize)?;
        self.point.encode(a, b, &mut y, op, dim / 4, n, cb);
        Ok(y)
    }

    fn silu(
        &self,
        cb: &mut Cb,
        a: &Scratch,
        dim: u32,
        n: u32,
    ) -> Result<Scratch> {
        self.point(cb, a, a, 0, dim, n)
    }

    fn mlp(
        &self,
        cb: &mut Cb,
        input: &Scratch,
        gu: &Matrix,
        down: &Matrix,
        dim: u32,
        n: u32,
    ) -> Result<Scratch> {
        let gate_up = project_ref(cb, gu, input, n)?;
        let hidden = self.point(cb, &gate_up, &gate_up, 1, dim, n)?;
        project(cb, down, hidden, n)
    }

    fn conv_pre(
        &self,
        cb: &mut Cb,
        conv: &Conv,
        h: &Scratch,
    ) -> Result<(Scratch, Scratch)> {
        let x = self.rms(cb, h, &conv.norm, B, false)?;
        let k = project_ref(cb, &conv.projection, &x, B)?;
        let mut y = temp(cb, B as usize * ROW)?;
        self.conv.encode(&x, &k, &conv.base, h, &mut y, 0, cb);
        Ok((y, k))
    }

    fn conv_post(
        &self,
        cb: &mut Cb,
        conv: &Conv,
        x: &Scratch,
        k: &Scratch,
        h: &Scratch,
    ) -> Result<Scratch> {
        let mut y = temp(cb, B as usize * ROW)?;
        self.conv.encode(x, k, &conv.base, h, &mut y, 1, cb);
        Ok(y)
    }

    fn topk(
        &self,
        cb: &mut Cb,
        x: &Scratch,
        rows: u32,
        cols: u32,
        k: u32,
    ) -> Result<(Scratch, Scratch)> {
        let mut ids = temp(cb, (rows * k * 4) as usize)?;
        let mut scores = temp(cb, (rows * k * 4) as usize)?;
        self.top.encode(x, &mut ids, &mut scores, rows, cols, k, true, cb).map_err(Error::Backend)?;
        Ok((ids, scores))
    }
}

impl MetalDSpine2 {
    fn entry(
        &self,
        cb: &mut Cb,
        history: &History<Metal>,
        hidden: impl BufferRef<Backend = Metal>,
        root_emb: &Scratch,
    ) -> Result<(Scratch, Scratch)> {
        let cb = &mut *cb.debug_group("dspine entry");
        let (w, op) = (&self.w, &self.ops);
        let mut taps = temp(cb, 6 * ROW)?;
        cb.encode_copy(history.rows.subrange(..5 * ROW), taps.subrange_mut(..5 * ROW));
        cb.encode_copy(hidden, taps.subrange_mut(5 * ROW..));

        let aux = op.rms(cb, &taps, &w.aux_norm, 5, true)?;
        let down = project(cb, &w.aux_down, aux, 1)?;
        let lat = op.silu(cb, &down, 512, 1)?;
        let delta = project(cb, &w.aux_up, lat, 1)?;
        let fused = op.point(cb, hidden, &delta, 2, H, 1)?;
        let mut eh = temp(cb, 4 * ROW)?;
        for i in [0, 2] {
            cb.encode_copy(root_emb, eh.subrange_mut(i * ROW..(i + 1) * ROW));
            cb.encode_copy(&fused, eh.subrange_mut((i + 1) * ROW..(i + 2) * ROW));
        }
        let eh = op.rms(cb, &eh, &w.eh_norm, 4, true)?;
        let mtp = project_ref(cb, &w.mtp, eh.subrange(..2 * ROW), 1)?;
        let slots = project_ref(cb, &w.slots, eh.subrange(2 * ROW..), 1)?;
        let lat = op.silu(cb, &slots, 512, 6)?;
        let mut tail = temp(cb, 6 * ROW)?;
        for (i, up) in w.slot_up.iter().enumerate() {
            let out = project_ref(cb, up, lat.subrange(1024 * i..1024 * (i + 1)), 1)?;
            cb.encode_copy(&out, tail.subrange_mut(i * ROW..(i + 1) * ROW));
        }
        let mut h = temp(cb, B as usize * ROW)?;
        op.entry.encode(root_emb, &mtp, &tail, &w.slot_embed, &mut h, cb);

        let base = project_ref(cb, &w.ctx, &taps, 1)?;
        let mut ctx = temp(cb, 5 * ROW)?;
        op.context.encode(&taps, &base, &w.fusion, &mut ctx, cb);
        Ok((h, op.rms(cb, &ctx, &w.ctx_norm, 5, false)?))
    }

    fn sparse(
        &self,
        cb: &mut Cb,
        target: &AttentionState<Metal>,
        pos: u32,
    ) -> Result<Option<KeyBlocks<Scratch>>> {
        // The last accepted target row has already selected the distant
        // blocks. Reuse those IDs, masking every local or provisional ID.
        // The full 32-row verifier trie fits inside the fresh local window.
        const LOCAL: u32 = 128;
        if pos < 2052 {
            return Ok(None);
        }
        let index = target.indexer.as_ref().unwrap();
        let Some((selected, last)) = &index.draft_blocks else {
            return Ok(None);
        };
        let width = selected.blocks_per_query;
        let total = (width + LOCAL / 4 + 2).next_multiple_of(8);
        let mut blocks = temp(cb, ((total + 4) * B) as usize * size_of::<u32>())?;
        let stride = width as usize * size_of::<u32>();
        let start = *last as usize * stride;
        let ids = &selected.query_blocks;
        self.ops.blocks.encode(ids.subrange(start..start + stride), &mut blocks, pos, width, total, LOCAL, cb);
        Ok(Some(KeyBlocks {
            query_blocks: blocks,
            blocks_per_query: total,
        }))
    }

    fn qsa(
        &self,
        cb: &mut Cb,
        layer: &Layer,
        target: &mut AttentionState<Metal>,
        x: Scratch,
    ) -> Result<Scratch> {
        let cb = &mut *cb.debug_group("dspine target QSA");
        let op = &self.ops;
        let cache = target.cache();
        let pos = cache.prefix_len();
        let blocks = self.sparse(cb, target, pos)?;
        let mut qkvg = project(cb, &layer.qkvg, x, B)?;
        op.rotate.encode(&mut qkvg, &layer.qk_norm, &layer.q_scale, pos, cb);

        // Borrow the disposable suffix, not another prefix KV cache. No cache
        // advance: the verifier overwrites these slots before accepting a row.
        target.prepare(pos, B).map_err(Error::Backend)?;
        let kv = &mut target.kv;
        assert_eq!(kv.layout, op.attention.kv_layout());
        let mut q = temp(cb, (B * 4096) as usize)?;
        let mut scales = temp(cb, (B * 16 * 2) as usize)?;
        let no = None::<&Global>;
        let no_out = None::<&mut Global>;
        op.prepare.encode(
            &qkvg,
            Some(&mut q),
            Some(&mut scales),
            Some(kv.k_codes.as_mut()),
            Some(kv.k_scales.as_mut()),
            Some(kv.v_codes.as_mut()),
            Some(kv.v_scales.as_mut()),
            no,
            no,
            no,
            no,
            no,
            no_out,
            QKVNormParams::default(),
            16,
            None,
            None,
            None,
            None,
            pos,
            9216,
            B,
            B * 8,
            None,
            no,
            None::<&mut Global>,
            cb,
        );
        let o = op
            .attention
            .encode(
                AttentionInput {
                    query_codes: &q,
                    query_scales: &scales,
                    k_codes: kv.k_codes.as_ref(),
                    k_scales: kv.k_scales.as_ref(),
                    v_codes: kv.v_codes.as_ref(),
                    v_scales: kv.v_scales.as_ref(),
                },
                AttentionArguments {
                    suffix_length: B,
                    trie: no,
                    key_blocks: blocks.as_ref().map(|b| KeyBlocks {
                        query_blocks: &b.query_blocks,
                        blocks_per_query: b.blocks_per_query,
                    }),
                    sinks: Some(&layer.sink),
                    cache,
                    gate: Some(qkvg.subrange(5120 * 2..)),
                },
                cb,
            )
            .map_err(err)?;
        let raw = project(cb, &layer.out, o, B)?;
        let d = project_ref(cb, &layer.adapter_down, &raw, B)?;
        let act = op.silu(cb, &d, 256, B)?;
        let u = project(cb, &layer.adapter_up, act, B)?;
        op.point(cb, &raw, &u, 2, H, B)
    }

    fn gdn(
        &self,
        cb: &mut Cb,
        g: &Gdn,
        state: &DeltaNetState<Metal>,
        history: &History<Metal>,
        start: usize,
        x: &Scratch,
    ) -> Result<Scratch> {
        let cb = &mut *cb.debug_group("dspine target GDN");
        let op = &self.ops;
        let update = g.decay.is_some();
        let heads = if update {
            64
        } else {
            16
        };
        let mut seq = temp(cb, (3 + B as usize) * ROW)?;
        cb.encode_copy(history.rows.subrange(start * ROW..(start + 3) * ROW), seq.subrange_mut(..3 * ROW));
        cb.encode_copy(x, seq.subrange_mut(3 * ROW..));
        let projected = project(cb, &g.qkv, seq, 3 + B)?;
        let zab = project_ref(cb, &g.zab, x, B)?;
        let mut qkv = temp(cb, (heads * 128 * B * 4) as usize)?;
        op.gdn_conv.encode(&projected, &g.conv, &mut qkv, heads, cb);
        let mut y = temp(cb, (4096 * B * 4) as usize)?;
        op.gdn_scan[usize::from(update)].encode(
            &state.ssm_state,
            &qkv,
            &zab,
            g.decay.as_ref().unwrap_or(&state.ssm_state),
            &mut y,
            cb,
        );
        let mut gated = temp(cb, (4096 * B * 2) as usize)?;
        op.gdn_gate.encode(
            &y,
            &zab,
            &g.norm,
            &mut gated,
            if update {
                1040
            } else {
                1024
            },
            cb,
        );
        project(cb, &g.out, gated, B)
    }

    fn bridge(
        &self,
        cb: &mut Cb,
        i: usize,
        h: &Scratch,
        root_emb: &Scratch,
    ) -> Result<Scratch> {
        let cb = &mut *cb.debug_group("dspine token spine");
        let (w, op) = (&self.w, &self.ops);
        let hop = &w.hops[i];
        let hn = op.rms(cb, h, &hop.read_norm, 6, false)?;
        let delta = op.mlp(cb, &hn, &hop.gu, &hop.up, 384, 6)?;
        let query = op.point(cb, &hn, &delta, 2, H, 6)?;
        let logits = project(cb, &w.lm_core, query, 6)?;
        let (ids, scores) = op.topk(cb, &logits, 6, 8192, 16)?;
        let mut e = temp(cb, B as usize * ROW)?;
        op.expect.encode(&ids, &scores, &w.emb_core, root_emb, &w.beta, &mut e, i as u32, cb);
        let q_input = op.rms(cb, h, &hop.state_norm, B, false)?;
        let kv_input = op.rms(cb, &e, &hop.emb_norm, B, false)?;
        let q = project(cb, &w.pfx_q, q_input, B)?;
        let kv = project(cb, &w.pfx_kv, kv_input, B)?;
        let mut u = temp(cb, B as usize * 512 * 2)?;
        op.token_attention.encode(&q, &kv, &mut u, cb);
        let write = project(cb, &hop.write, u, B)?;
        op.point(cb, h, &write, 4, H, B)
    }

    fn layers(
        &self,
        cb: &mut Cb,
        state: &mut TransformerState<Metal>,
        history: &History<Metal>,
        mut h: Scratch,
        ctx: Scratch,
        root_emb: &Scratch,
    ) -> Result<Scratch> {
        let op = &self.ops;
        for (i, l) in self.w.layers.iter().enumerate() {
            let cb = &mut *cb.debug_group("dspine layer");
            let inject = project_ref(cb, &l.inject, ctx.subrange(i * ROW..(i + 1) * ROW), 1)?;
            h = op.point(cb, &h, &inject, 3, H, B)?;
            let (x, k) = op.conv_pre(cb, &l.attn, &h)?;
            let gdn = if let Some(g) = &l.gdn {
                let (layer, boundary) = if i == 4 {
                    (38, 8)
                } else {
                    (34, 5)
                };
                Some(self.gdn(cb, g, state.spine_mixer(layer), history, boundary, &x)?)
            } else {
                None
            };
            let mut a = self.qsa(cb, l, state.spine_mixer(23 + 4 * i), x)?;
            if let Some(value) = gdn {
                a = op.point(cb, &a, &value, 2, H, B)?;
            }
            h = op.conv_post(cb, &l.attn, &a, &k, &h)?;
            if i >= 3 {
                h = self.bridge(cb, i - 3, &h, root_emb)?;
            }
            let (x, k) = op.conv_pre(cb, &l.mlp, &h)?;
            let y = op.mlp(cb, &x, &l.gu, &l.down, 6144, B)?;
            h = op.conv_post(cb, &l.mlp, &y, &k, &h)?;
        }
        op.rms(cb, &h, &self.w.final_norm, B, false)
    }
}

impl DSpine2<Metal> for MetalDSpine2 {
    async fn load(
        path: &Path,
        embedding: &Embedding<Metal>,
        context: &MetalContext,
    ) -> std::result::Result<Self, LoadError> {
        Self::from_pack(path, embedding, context).await
    }

    fn propose(
        &self,
        state: &mut TransformerState<Metal>,
        history: &History<Metal>,
        hidden: impl BufferRef<Backend = Metal>,
        root: impl BufferRef<Backend = Metal>,
        embedding: &Embedding<Metal>,
        sampling: &SamplingMethod,
        rng: &PRng,
        cb: &mut Cb,
    ) -> Result<TreeProposal<Metal>> {
        let (p, op, w) = (&self.params, &self.ops, &self.w);
        let pos = state.context_length();
        let root_emb = embedding.encode_lookup(root, 1, cb).map_err(err)?;
        let (h, ctx) = self.entry(cb, history, hidden, &root_emb)?;
        let out = self.layers(cb, state, history, h, ctx, &root_emb)?;
        let cb = &mut *cb.debug_group("dspine shortlist and parallel tail");
        let logits = embedding.encode_readout_physical_prefix(&out, B, p.cols, cb).map_err(err)?;
        let (ids, scores) = op.topk(cb, &logits, B, p.cols, p.k)?;
        let temperature = match sampling {
            SamplingMethod::Greedy => None,
            SamplingMethod::Stochastic {
                temperature,
                ..
            } => Some(temperature.unwrap_or(1.0)),
        };
        let seeds: [u64; 8] = std::array::from_fn(|i| rng.derive(u64::from(pos) + i as u64));
        let depths = cb.allocate_constant_from_slice(&seeds).map_err(Error::Backend)?;
        let noise = temperature.unwrap_or(0.) * p.noise;
        let n = if p.width == 0 {
            16
        } else {
            1 + 6 * p.width
        };
        let mut prev = temp(cb, n as usize * 4)?;
        op.parents.encode(&ids, &scores, &w.tokens, root, &depths, &mut prev, p.width, p.k, noise, cb);
        let emb = embedding.encode_lookup(&prev, n, cb).map_err(err)?;
        let mut input = temp(cb, n as usize * 2 * ROW)?;
        op.tail_input.encode(&out, &emb, &w.tail_norm, &mut input, p.width, n, cb);
        let delta = op.mlp(cb, &input, &w.tail_gu, &w.tail_down, 4096, n)?;
        let mut rescore = temp(cb, (n * p.k * 4) as usize)?;
        op.rescore.encode(&ids, &w.tail_head, &out, &delta, &mut rescore, p.width, p.k, n, cb);
        let mut choices = temp(cb, (n + 7) as usize * 4 * 8)?;
        if p.learn && p.k == 64 {
            op.confidence.encode(
                &ids,
                &scores,
                &rescore,
                &w.tokens,
                &depths,
                &mut choices,
                p.width,
                n,
                noise,
                p.decay,
                p.cap,
                p.blend,
                cb,
            );
        } else {
            op.choices.encode(
                &ids,
                &scores,
                &rescore,
                &w.tokens,
                &depths,
                &mut choices,
                p.width,
                p.k,
                n,
                noise,
                p.decay,
                p.cap,
                p.inv_temp,
                p.blend,
                cb,
            );
        }
        let budget = p.budget;
        let mut nodes =
            cb.context().create_buffer_gpu(budget as usize * size_of::<TrieNode>()).map_err(Error::Backend)?;
        let mut token_ids = cb.context().create_buffer_gpu(budget as usize * 4).map_err(Error::Backend)?;
        let mut seeds = temperature
            .map(|_| cb.context().create_buffer_gpu(budget as usize * 8))
            .transpose()
            .map_err(Error::Backend)?;
        op.tree[usize::from(temperature.is_some())].encode(
            &prev,
            &choices,
            &depths,
            &mut nodes,
            &mut token_ids,
            seeds.as_mut(),
            p.width,
            n,
            budget,
            p.floor,
            p.cost,
            cb,
        );
        Ok(TreeProposal {
            topology: BatchTopology::trie(nodes, budget, false),
            token_ids,
            seeds,
            feedback: None,
        })
    }
}
