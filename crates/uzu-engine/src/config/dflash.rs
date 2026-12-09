use uzu_engine_macros::uzu_config;

use crate::config::{
    linear::LinearConfig, normalization::NormalizationConfig, rope::AnyRoPEConfig,
    transformer_layer::TransformerLayerConfig,
};

/// How a hyper-connected target's parallel residual streams reduce to the row a draft reads at each target layer id.
#[uzu_config]
#[serde(rename_all = "snake_case")]
pub enum TargetHiddenReduction {
    /// The mean of the streams the layer writes.
    StreamMean,
    /// The mix of those streams that the next layer's mixer reads, as SGLang's DFlash capture of Qwen4 records it.
    NextLayerMix,
}

#[uzu_config]
pub struct DFlashDraftConfig {
    pub model_dim: u32,
    pub hidden_dim: u32,
    pub block_size: u32,
    pub mask_token_id: u64,
    pub target_layer_ids: Box<[u32]>,
    pub num_target_layers: u32,
    pub vocab_size: u32,
    pub context_projection_config: LinearConfig,
    pub context_norm_config: NormalizationConfig,
    pub rope_config: AnyRoPEConfig,
    pub layer_configs: Box<[TransformerLayerConfig]>,
    pub output_norm_config: NormalizationConfig,
    #[serde(default)]
    pub target_hidden_reduction: Option<TargetHiddenReduction>,
}
