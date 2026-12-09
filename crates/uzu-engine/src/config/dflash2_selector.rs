use uzu_engine_macros::uzu_config;

use crate::config::linear::LinearConfig;

/// DFlash2's candidate selector: a low-rank transition from a proposal's predecessor token to its candidates,
/// which scores each candidate as its unary draft logit plus
/// `sum_r predecessor_codebook[predecessor, r] * hidden_projection(hidden)[r] * successor_codebook[candidate, r]`.
#[uzu_config(super::DraftAdapterConfig)]
pub struct DFlash2SelectorConfig {
    pub model_dim: u32,
    pub vocab_size: u32,
    pub rank: u32,
    pub top_k: u32,
    pub projection_config: LinearConfig,
}
