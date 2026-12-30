use std::{env, result::Result, str::FromStr};

use super::*;

#[derive(serde::Deserialize)]
struct Manifest {
    format: u32,
    revision: String,
    rows: u32,
}

fn option<T: FromStr + PartialOrd>(
    key: &str,
    default: T,
    lo: T,
    hi: T,
) -> Result<T, LoadError> {
    match env::var(format!("UZU_SPINE_{key}")) {
        Ok(value) => value
            .parse::<T>()
            .ok()
            .filter(|x| *x >= lo && *x <= hi)
            .ok_or_else(|| load_err(format!("invalid UZU_SPINE_{key}: {value}"))),
        Err(_) => Ok(default),
    }
}

impl Params {
    fn new(rows: u32) -> Result<Self, LoadError> {
        let cols = option("COLS", rows.min(97920), 12416, rows)?;
        let k = option("K", 64, 32, 512)?;
        if cols % 128 != 0 || k % 32 != 0 {
            return Err(load_err("COLS must be a multiple of 128, K a multiple of 32"));
        }
        Ok(Self {
            cols,
            k,
            width: option("WIDTH", 0, 0, 8)?,
            budget: option("BUDGET", 8, 2, 16)?,
            noise: option("NOISE", 0.85, 0., 2.)?,
            decay: option("DECAY", 0.08, 0., 1.)?,
            cap: option("CAP", 4.5, 0., 20.)?,
            inv_temp: 1. / option("TEMP", 1.0, 0.1, 4.)?,
            blend: option("BLEND", 0.78, 0., 1.5)?,
            floor: option("FLOOR", 0.105f32, 0., 1.)?.ln(),
            cost: option("COST", 0., 0., 2.)?,
            learn: option("LEARN", 1u32, 0, 1)? != 0,
        })
    }
}

impl Ops {
    fn new(
        c: &MetalContext,
        portfolio: bool,
    ) -> Result<Self, LoadError> {
        let attention = Attention::new(
            c,
            AttentionKernelConfig {
                head_dim: 256,
                num_groups: 2,
                num_q_heads: 16,
                has_sinks: true,
                gate_row_stride: Some(9216),
                is_kv_cache_ring: false,
                is_causal: true,
                sliding_window_size: None,
                scale: None,
                data_type: DataType::BF16,
                sparse_compression_ratio: Some(4),
            },
        )
        .map_err(load_err)?;
        let prepare = Prepare::new(
            c,
            DataType::BF16,
            256,
            RoPEKind::None,
            2,
            attention.kv_layout().backend_opaque_layout,
            true,
            true,
            false,
            false,
            false,
            false,
            0,
            false,
        )
        .map_err(load_err)?;
        Ok(Self {
            rms: SpineRmsMetalKernel::new(c).map_err(load_err)?,
            point: SpinePointMetalKernel::new(c).map_err(load_err)?,
            context: SpineContextMetalKernel::new(c).map_err(load_err)?,
            entry: SpineEntryMetalKernel::new(c).map_err(load_err)?,
            conv: SpineConvMetalKernel::new(c).map_err(load_err)?,
            rotate: SpineRotateMetalKernel::new(c).map_err(load_err)?,
            prepare,
            attention,
            blocks: SpineBlocksMetalKernel::new(c).map_err(load_err)?,
            gdn_conv: SpineGdnConvMetalKernel::new(c).map_err(load_err)?,
            gdn_scan: [
                SpineGdnScanMetalKernel::new(c, false).map_err(load_err)?,
                SpineGdnScanMetalKernel::new(c, true).map_err(load_err)?,
            ],
            gdn_gate: SpineGdnGateMetalKernel::new(c).map_err(load_err)?,
            top: TopK::new(c).map_err(load_err)?,
            expect: SpineExpectMetalKernel::new(c).map_err(load_err)?,
            token_attention: SpineTokenAttentionMetalKernel::new(c).map_err(load_err)?,
            parents: SpineParentsMetalKernel::new(c).map_err(load_err)?,
            tail_input: SpineTailInputMetalKernel::new(c).map_err(load_err)?,
            rescore: SpineRescoreMetalKernel::new(c).map_err(load_err)?,
            choices: SpineChoicesMetalKernel::new(c).map_err(load_err)?,
            confidence: SpineConfidenceMetalKernel::new(c).map_err(load_err)?,
            tree: [
                SpineTreeMetalKernel::new(c, false, false).map_err(load_err)?,
                SpineTreeMetalKernel::new(c, true, portfolio).map_err(load_err)?,
            ],
        })
    }
}

struct Reader<'a> {
    t: ParameterTree<'a, Metal>,
    c: &'a MetalContext,
}

impl Reader<'_> {
    async fn bf(
        &self,
        key: &str,
        shape: &[u32],
    ) -> Result<Global, LoadError> {
        Ok(self.t.read_buffer(key, shape, DataType::BF16).await?)
    }

    async fn lin(
        &self,
        key: &str,
        dim_in: u32,
        dim_out: u32,
    ) -> Result<Matrix, LoadError> {
        let weights = self.t.subtree(key).subtree("weights");
        let (stack, _) = OutputStack::load(
            dim_in,
            dim_out,
            DataType::BF16,
            DataType::BF16,
            DataType::BF16,
            weights.metadata("spec")?,
            &weights,
            None,
            InputPreparationMode::InLinear,
            InputAccess::Preserve,
            OutputBasis::Original,
            self.c,
        )
        .await
        .map_err(load_err)?;
        Ok(Matrix {
            stack,
            cols: dim_out,
        })
    }

    async fn conv(
        &self,
        part: &str,
    ) -> Result<Conv, LoadError> {
        Ok(Conv {
            norm: self.bf(&format!("{part}_norm"), &[H]).await?,
            base: self.bf(&format!("{part}_base"), &[2, 2, H]).await?,
            projection: self.lin(&format!("{part}_conv"), H, 512).await?,
        })
    }

    async fn gdn(
        &self,
        update: bool,
    ) -> Result<Gdn, LoadError> {
        let qkv = if update {
            8192
        } else {
            H
        };
        Ok(Gdn {
            qkv: self.lin("gqkv", H, qkv).await?,
            zab: self
                .lin(
                    "gzab",
                    H,
                    if update {
                        4160
                    } else {
                        4096
                    },
                )
                .await?,
            conv: self.bf("gconv", &[qkv, 4]).await?,
            decay: if update {
                Some(self.t.read_buffer("decay", &[2, 32], DataType::F32).await?)
            } else {
                None
            },
            norm: self.bf("gnorm", &[128]).await?,
            out: self.lin("gout", 4096, H).await?,
        })
    }

    async fn layer(
        &self,
        index: u32,
    ) -> Result<Layer, LoadError> {
        Ok(Layer {
            inject: self.lin("inject", H, H).await?,
            attn: self.conv("attn").await?,
            mlp: self.conv("mlp").await?,
            qkvg: self.lin("qkvg", H, 9216).await?,
            qk_norm: self.t.read_buffer("qk_norm", &[2, 256], DataType::F32).await?,
            q_scale: self.bf("q_scale", &[16, 256]).await?,
            sink: self.bf("sinks", &[16]).await?,
            out: self.lin("out", 4096, H).await?,
            adapter_down: self.lin("adapt_d", H, 256).await?,
            adapter_up: self.lin("adapt_u", 256, H).await?,
            gdn: if index >= 2 {
                Some(self.gdn(index > 2).await?)
            } else {
                None
            },
            gu: self.lin("gu", H, 12288).await?,
            down: self.lin("down", 6144, H).await?,
        })
    }

    async fn hop(&self) -> Result<Hop, LoadError> {
        Ok(Hop {
            read_norm: self.bf("read_norm", &[H]).await?,
            state_norm: self.bf("state_norm", &[H]).await?,
            emb_norm: self.bf("emb_norm", &[H]).await?,
            gu: self.lin("gu", H, 768).await?,
            up: self.lin("up", 384, H).await?,
            write: self.lin("write", 512, H).await?,
        })
    }

    async fn load(
        &self,
        tokens: Global,
        rows: u32,
    ) -> Result<Weights, LoadError> {
        let mut slot_up = Vec::new();
        for j in 0..6 {
            slot_up.push(self.lin(&format!("slot{j}"), 512, H).await?);
        }
        let mut layers = Vec::new();
        for j in 0..5 {
            let r = Reader {
                t: self.t.subtree(&format!("layer{j}")),
                c: self.c,
            };
            layers.push(r.layer(j).await?);
        }
        let mut hops = Vec::new();
        for j in 0..2 {
            let r = Reader {
                t: self.t.subtree(&format!("hop{j}")),
                c: self.c,
            };
            hops.push(r.hop().await?);
        }
        Ok(Weights {
            aux_norm: self.bf("aux_norm", &[5, H]).await?,
            aux_down: self.lin("aux_down", H * 5, 512).await?,
            aux_up: self.lin("aux_up", 512, H).await?,
            eh_norm: self.bf("eh_norm", &[4, H]).await?,
            mtp: self.lin("mtp", H * 2, H).await?,
            slots: self.lin("slots", H * 2, 3072).await?,
            slot_up,
            slot_embed: self.bf("slot_embed", &[6, H]).await?,
            ctx: self.lin("context", 6 * H, H).await?,
            ctx_norm: self.bf("ctx_norm", &[H]).await?,
            fusion: self.bf("fusion", &[5, 6]).await?,
            layers,
            final_norm: self.bf("final_norm", &[H]).await?,
            lm_core: self.lin("lm_core", H, 8192).await?,
            emb_core: self.bf("emb_core", &[8192, H]).await?,
            beta: self.t.read_buffer("beta", &[2], DataType::F32).await?,
            pfx_q: self.lin("pfx_q", H, 512).await?,
            pfx_kv: self.lin("pfx_kv", H, 1024).await?,
            hops,
            tail_norm: self.bf("tail_norm", &[2, H]).await?,
            tail_gu: self.lin("tail_gu", 2 * H, 8192).await?,
            tail_down: self.lin("tail_down", 4096, H).await?,
            tail_head: self.t.read_buffer("tail_head", &[rows, 2 * H], DataType::U8).await?,
            tokens,
        })
    }
}

impl MetalDSpine2 {
    pub(super) async fn from_pack(
        path: &Path,
        embedding: &Embedding<Metal>,
        c: &MetalContext,
    ) -> Result<Self, LoadError> {
        let meta: Manifest = serde_json::from_slice(&file::read(path.join("config.json")).await?)?;
        if meta.format != 1
            || meta.revision != "8b1d19b17fe6ca9231eee11a6302c3782d5c97b7"
            || !(12416..=248320).contains(&meta.rows)
            || meta.rows % 128 != 0
            || embedding.readout_input_hadamard_factors().is_some()
        {
            return Err(load_err("incompatible DSpine2 pack or readout"));
        }
        let params = Params::new(meta.rows)?;
        let loader = ParameterLoader::new(path.join("model.safetensors"), c).await?;
        let r = Reader {
            t: loader.tree(),
            c,
        };
        let tokens = r.t.read_buffer("tokens", &[meta.rows], DataType::U32).await?;
        let ids = c.copyout::<u32>(&tokens).await.map_err(load_err)?;
        if embedding.readout_physical_tokens().and_then(|t| t.get(..meta.rows as usize)) != Some(ids.as_ref()) {
            return Err(load_err("DSpine2 readout vocabulary does not match the target"));
        }
        let w = r.load(tokens, meta.rows).await?;
        loader.assert_all_tensors_read()?;
        let portfolio = params.learn && params.k == 64 && crate::speculators::dspine2::c31_enabled("spine");
        let ops = Ops::new(c, portfolio)?;
        Ok(Self {
            ops,
            w,
            params,
        })
    }
}
