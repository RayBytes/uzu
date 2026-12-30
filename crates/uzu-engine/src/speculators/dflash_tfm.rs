use std::{
    collections::HashMap,
    io,
    mem::size_of,
    path::{Path, PathBuf},
    sync::Arc,
};

use derive_more::Debug;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::encodable_block::dflash::DFlashState;
use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, Context, Kernels,
        gpu_types::trie::TrieNode as GpuTrieNode,
        kernel::{LinearizeChainKernel, LinearizeTreeKernel},
    },
    config::{
        AnyDraftAdapterConfig,
        dflash::TargetHiddenReduction,
        speculator::{AnySpeculatorConfig, dflash::DFlashSpeculatorConfig},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        confidence_head::{ConfidenceHead, ConfidenceHeadError},
        dflash::{DFlash, DFlashEncodeError, DFlashNewError, DFlashOutput},
        dflash2_selector::{
            DFlash2Selector, DFlash2SelectorEncodeError, DFlash2SelectorNewError, DFlash2SelectorTreeShape,
            SelectorSampling, SelectorTreeOutputs,
        },
        embedding::Embedding,
        sampling::{PRng, Sampling, SamplingMethod},
        transformer::HiddenFeatureCapture,
        weaver::{EncodedWeaverTree, Weaver, WeaverCandidates, WeaverEncodeError, WeaverNewError, WeaverTreeShape},
    },
    safetensors::{ParameterLoader, ParameterLoaderError},
    speculators::selector_calibration::{SelectorCalibration, tree_labels},
    utils::file,
};

#[derive(Debug, Error)]
pub enum DFlashTreeError<B: Backend> {
    #[error("DSpine2 error: {0}")]
    DSpine2(String),
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("DFlash draft error: {0}")]
    DFlash(#[from] DFlashEncodeError<B>),
    #[error("Weaver error: {0}")]
    Weaver(#[from] WeaverEncodeError<B>),
    #[error("DFlash2 selector error: {0}")]
    Selector(#[from] DFlash2SelectorEncodeError<B>),
    #[error("invalid tree shape: {0}")]
    InvalidTreeShape(String),
}

#[derive(Debug, Error)]
pub enum DFlashSpeculatorLoadError<B: Backend> {
    #[error("DSpine2 error: {0}")]
    DSpine2(String),
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("I/O error: {0}")]
    IO(#[from] io::Error),
    #[error("Serde error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("Invalide shape override: {0}")]
    InvalidShapeOverride(#[source] serde_json::Error),
    #[error("ParameterLoader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("DFlash error: {0}")]
    DFlash(#[from] DFlashNewError<B>),
    #[error("Weaver error: {0}")]
    Weaver(#[from] WeaverNewError<B>),
    #[error("DFlash2 selector error: {0}")]
    Selector(#[from] DFlash2SelectorNewError<B>),
    #[error("confidence head error: {0}")]
    ConfidenceHead(#[from] ConfidenceHeadError<B>),
}

#[derive(Serialize, Deserialize, PartialEq, Debug, Clone)]
#[serde(tag = "type")]
pub enum DFlashTfmTreeConstructionMethod {
    Argmax,
    Weaver {
        rounds: u32,
        expand_per_round: u32,
        expand_width: u32,
        #[serde(default = "default_prune_sigma")]
        prune_sigma: Option<f32>,
        #[serde(default)]
        prompt_lookup: bool,
    },
    /// A best-first tree over the DFlash2 selector's lattice of each lookahead row's top `candidates` tokens, at
    /// most `max_children` children a node.
    Selector {
        candidates: u32,
        max_children: u32,
        /// Scale the shared Gumbel perturbation by gain / (1 + depth * decay) in proposals only.
        #[serde(default = "unit_gain")]
        noise_gain: f32,
        #[serde(default)]
        noise_decay: f32,
        /// Cap unusually high Gumbel draws before applying temperature. Proposal only.
        #[serde(default)]
        noise_cap: Option<f32>,
        /// Weight of the selector's predecessor correction for a stochastic target.
        #[serde(default = "unit_gain")]
        sampled_transition_gain: f32,
        /// Stop adding branches whose calibrated path probability falls below this floor.
        #[serde(default)]
        sampled_min_path: f32,
        /// Relative stopping floor for an already proposed token, which tends to reuse experts.
        #[serde(default = "unit_gain")]
        sampled_repeat_cost: f32,
        /// Use the full unpruned proposal on predictable spans above this many tokens per pass.
        #[serde(default)]
        sampled_yield_guard: Option<f32>,
        #[serde(default)]
        prompt_lookup: bool,
    },
}

fn unit_gain() -> f32 {
    1.0
}

fn default_prune_sigma() -> Option<f32> {
    Some(1.5)
}

#[derive(Serialize, Deserialize, PartialEq, Debug, Clone)]
pub struct DFlashTfmTreeShape {
    pub tree_budget: u32,
    pub max_tree_depth: u32,
    pub dflash_depth_override: Option<u32>,
    pub construction_method: DFlashTfmTreeConstructionMethod,
    /// Selector and Weaver drafts can propose from the target readout's first `draft_rows` stored rows, reading only
    /// those; a readout that stores its common tokens first (row positions) keeps them there. All rows by default.
    #[serde(default)]
    pub draft_rows: Option<u32>,
}

pub struct TreeProposal<B: Backend> {
    pub topology: BatchTopology<B>,
    pub token_ids: B::GlobalGpuBuffer,
    /// Present iff sampling is stochastic.
    pub seeds: Option<B::GlobalGpuBuffer>,
    /// Present for a selector tree, whose calibration learns from the target's walk of it.
    pub feedback: Option<SelectorFeedback<B>>,
}

/// A selector tree's draft probabilities, which label its calibration once the target has walked the tree.
pub struct SelectorFeedback<B: Backend> {
    draft_probs: B::GlobalGpuBuffer,
    stochastic: bool,
    calibration: Arc<SelectorCalibration>,
}

impl<B: Backend> SelectorFeedback<B> {
    /// Labels the calibration with the tree's `nodes` (as the trie copied out) and the flat indices of the path
    /// the target accepted, from the root.
    pub async fn observe(
        &self,
        context: &B::Context,
        nodes: &[GpuTrieNode],
        accepted: &[u32],
    ) -> Result<(), B::Error> {
        let draft_probs = context.copyout::<f32>(&self.draft_probs).await?;
        self.calibration.observe(self.stochastic, &tree_labels(nodes, &draft_probs, accepted));
        Ok(())
    }
}

/// A draft whose tree is still to be proposed.
pub struct TreeDraft<B: Backend> {
    dflash_output: DFlashOutput<B>,
    dflash_depth: u32,
    root_position: u32,
    candidates: Option<WeaverCandidates<B>>,
    source: Option<ProposalSource<B>>,
}

impl<B: Backend> TreeDraft<B> {
    #[cfg(all(test, backend = "metal"))]
    pub(crate) fn test_hidden(&self) -> &B::ScratchBuffer {
        &self.dflash_output.draft_hidden
    }

    pub async fn guess(
        &self,
        context: &B::Context,
        root: u32,
        budget: usize,
    ) -> Result<Option<(Vec<u32>, Vec<i32>)>, B::Error> {
        let Some(candidates) = &self.candidates else {
            return Ok(None);
        };
        candidates.guess(context, root, budget).await.map(Some)
    }
}

enum ProposalSource<B: Backend> {
    Argmax {
        sampled: B::GlobalGpuBuffer,
        chain_length: u32,
    },
    Weaver {
        tree: EncodedWeaverTree<B>,
        tree_slot_count: u32,
        frontier_capacity: u32,
    },
    Selector,
}

pub struct DFlashTfmSpeculator<B: Backend> {
    context: Arc<B::Context>,
    dflash: DFlash<B>,
    weaver: Option<Weaver<B>>,
    selector: Option<DFlash2Selector<B>>,
    calibration: Arc<SelectorCalibration>,
    confidence_head: Option<ConfidenceHead<B>>,
    sampling: Sampling<B>,
    linearize_chain: [<B::Kernels as Kernels>::LinearizeChainKernel; 2],
    linearize_tree: [<B::Kernels as Kernels>::LinearizeTreeKernel; 2],
    shape: DFlashTfmTreeShape,
}

pub struct ResolvedDFlashTfmSpeculator {
    model_path: PathBuf,
    config: DFlashSpeculatorConfig,
    shape: DFlashTfmTreeShape,
}

pub(crate) const ROUTE_WINDOW: usize = 4096;

pub(crate) fn guarded_context(tokens: usize) -> bool {
    static GUARD: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("UZU_DRAFT_GUARD").as_deref() == Ok("1"));
    tokens >= ROUTE_WINDOW && *GUARD
}

impl ResolvedDFlashTfmSpeculator {
    pub(crate) fn enable_terminal(
        &mut self,
        vocab: u32,
    ) -> bool {
        if self.config.draft_config.vocab_size != vocab
            || !matches!(self.config.adapter_config, Some(AnyDraftAdapterConfig::WeaverConfig(_)))
        {
            return false;
        }
        if let DFlashTfmTreeConstructionMethod::Weaver {
            prompt_lookup,
            ..
        } = &mut self.shape.construction_method
        {
            *prompt_lookup = true;
            if let Ok(rows) = std::env::var("UZU_TERMINAL_ROWS")
                && let Ok(rows) = rows.parse::<u32>()
                && (12416..=vocab).contains(&rows)
                && rows.is_multiple_of(128)
            {
                self.shape.draft_rows = Some(rows);
            }
            return true;
        }
        false
    }

    pub fn hidden_feature_capture(&self) -> HiddenFeatureCapture<'_> {
        let draft_config = &self.config.draft_config;
        HiddenFeatureCapture {
            layer_indices: &draft_config.target_layer_ids,
            reduction: draft_config.target_hidden_reduction.clone().unwrap_or(TargetHiddenReduction::StreamMean),
        }
    }

    pub fn tree_budget(&self) -> u32 {
        self.shape.tree_budget.max(self.shape.lookup_budget())
    }

    pub(crate) fn max_budget<B: Backend>(&self) -> u32 {
        self.tree_budget().max(self.shape.lookup_capacity::<B>())
    }
}

impl DFlashTfmTreeShape {
    /// Adjust only this pass's copy. Long answers can alternate between prose and code.
    pub fn adapt_to_yield(
        &mut self,
        recent: f32,
    ) {
        if let DFlashTfmTreeConstructionMethod::Selector {
            sampled_yield_guard: Some(threshold),
            noise_cap,
            sampled_transition_gain,
            sampled_min_path,
            ..
        } = &mut self.construction_method
            && recent >= *threshold
        {
            *noise_cap = None;
            *sampled_transition_gain = 1.0;
            *sampled_min_path = 0.0;
        }
    }

    pub(crate) fn lookup_capacity<B: Backend>(&self) -> u32 {
        if self.lookup_budget() == 0 {
            0
        } else {
            crate::backends::common::kernel::delta_net_tree_verify::tree_capacity::<B>()
        }
    }

    pub fn lookup_budget(&self) -> u32 {
        match self.construction_method {
            DFlashTfmTreeConstructionMethod::Weaver {
                prompt_lookup: true,
                ..
            }
            | DFlashTfmTreeConstructionMethod::Selector {
                prompt_lookup: true,
                ..
            } => 16,
            _ => 0,
        }
    }
}

impl<B: Backend> DFlashTfmSpeculator<B> {
    pub(crate) fn supports_long_weaver(&self) -> bool {
        self.dflash.block_size() >= 16
            && self.shape.tree_budget == 8
            && self.shape.lookup_budget() >= 16
            && self.weaver.as_ref().is_some_and(|w| w.max_depth() >= 15)
            && self.confidence_head.is_some()
    }

    /// Resolves the speculator before loading its weights. `UZU_TFM_SHAPE` can supply the shape as JSON
    /// or disable speculation with `null`. When unset, the device entry in `shapes.json` takes priority over `default`.
    pub async fn resolve(
        model_path: &Path,
        context: &B::Context,
    ) -> Result<Option<ResolvedDFlashTfmSpeculator>, DFlashSpeculatorLoadError<B>> {
        let shape = if let Some(value) = std::env::var_os("UZU_TFM_SHAPE") {
            serde_json::from_slice(value.as_encoded_bytes()).map_err(DFlashSpeculatorLoadError::InvalidShapeOverride)?
        } else {
            let mut shapes: HashMap<String, DFlashTfmTreeShape> =
                serde_json::from_slice(&file::read(model_path.join("shapes.json")).await?)?;
            context.device_name().and_then(|device| shapes.remove(device)).or_else(|| shapes.remove("default"))
        };
        let Some(shape) = shape else {
            return Ok(None);
        };

        let config = match serde_json::from_slice(&file::read(model_path.join("config.json")).await?)? {
            AnySpeculatorConfig::DFlashSpeculatorConfig(config) => config,
            AnySpeculatorConfig::DFlareSpeculatorConfig(_) => todo!("DFlare speculator"),
        };

        Ok(Some(ResolvedDFlashTfmSpeculator {
            model_path: model_path.to_path_buf(),
            config,
            shape,
        }))
    }

    pub async fn load(
        resolved: ResolvedDFlashTfmSpeculator,
        target_embedding: &Embedding<B>,
        context: Arc<B::Context>,
    ) -> Result<Self, DFlashSpeculatorLoadError<B>> {
        let ResolvedDFlashTfmSpeculator {
            model_path,
            config,
            shape,
        } = resolved;

        let data_type = DataType::BF16;

        let draft_vocab_size = config.draft_config.vocab_size;

        let weight_loader = ParameterLoader::new(model_path.join("model.safetensors"), &*context).await?;
        let speculator_tree = weight_loader.tree();

        let dflash = DFlash::new(
            data_type,
            &config.draft_config,
            target_embedding.readout_input_hadamard_factors(),
            &speculator_tree.subtree("draft_model"),
            &*context,
        )
        .await?;
        let weaver = match &config.adapter_config {
            Some(AnyDraftAdapterConfig::WeaverConfig(weaver_config)) => Some(
                Weaver::new(
                    draft_vocab_size,
                    weaver_config,
                    shape.draft_rows,
                    target_embedding.readout_physical_tokens(),
                    target_embedding.readout_input_hadamard_factors(),
                    &speculator_tree.subtree("adapter"),
                    &*context,
                )
                .await?,
            ),
            Some(AnyDraftAdapterConfig::DSparkConfig(_)) => todo!("DSpark adapter"),
            Some(AnyDraftAdapterConfig::DFlash2SelectorConfig(_)) | None => None,
        };
        let selector = match &config.adapter_config {
            Some(AnyDraftAdapterConfig::DFlash2SelectorConfig(selector_config)) => {
                if target_embedding.readout_input_hadamard_factors().is_some() {
                    todo!("DFlash2 selector over a draft whose output rows are Hadamard-rotated");
                }
                Some(
                    DFlash2Selector::new(
                        selector_config,
                        config.draft_config.model_dim,
                        draft_vocab_size,
                        shape.draft_rows,
                        target_embedding.readout_physical_tokens(),
                        &speculator_tree.subtree("adapter"),
                        &*context,
                    )
                    .await?,
                )
            },
            _ => None,
        };
        let confidence_head = match &config.confidence_head_config {
            Some(head_config) => Some(
                ConfidenceHead::new(
                    head_config,
                    &speculator_tree.subtree("confidence_head"),
                    target_embedding,
                    weaver.as_ref().map_or(0, Weaver::max_depth),
                    &*context,
                )
                .await?,
            ),
            None => None,
        };

        weight_loader.assert_all_tensors_read()?;

        let sampling = Sampling::new(draft_vocab_size, data_type);

        let linearize_chain = [
            <B::Kernels as Kernels>::LinearizeChainKernel::new(&*context, false)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
            <B::Kernels as Kernels>::LinearizeChainKernel::new(&*context, true)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
        ];
        let tree_and_frontier_slots = match &shape.construction_method {
            DFlashTfmTreeConstructionMethod::Weaver {
                rounds,
                expand_per_round,
                expand_width,
                ..
            } => {
                // The guarded 7x4 and elastic 15x3 routes can grow the configured tree.
                let nodes = rounds.saturating_sub(1).saturating_mul(*expand_per_round).max(14 * 3);
                nodes.saturating_add(1).saturating_mul(expand_width.saturating_add(1))
            },
            DFlashTfmTreeConstructionMethod::Argmax | DFlashTfmTreeConstructionMethod::Selector { .. } => 0,
        };
        let slots_per_thread = tree_and_frontier_slots.div_ceil(256).clamp(1, 16);
        let linearize_tree = [
            <B::Kernels as Kernels>::LinearizeTreeKernel::new(&*context, false, slots_per_thread)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
            <B::Kernels as Kernels>::LinearizeTreeKernel::new(&*context, true, slots_per_thread)
                .map_err(DFlashSpeculatorLoadError::Backend)?,
        ];

        Ok(Self {
            context,
            dflash,
            weaver,
            selector,
            calibration: Arc::default(),
            confidence_head,
            sampling,
            linearize_chain,
            linearize_tree,
            shape,
        })
    }

    pub fn max_context_length(&self) -> u32 {
        self.dflash.max_context_length()
    }

    pub fn empty_state(
        &self,
        context_capacity: u32,
    ) -> Result<DFlashState<B>, B::Error> {
        self.dflash.empty_state(context_capacity, &self.context)
    }

    pub fn encode_accept(
        &self,
        state: &mut DFlashState<B>,
        target_features: &[B::ScratchBuffer],
        accepted_indices: &[u32],
        prefill_end: Option<u32>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashTreeError<B>> {
        self.dflash
            .encode_accept(target_features, accepted_indices, prefill_end, state, command_buffer)
            .map_err(DFlashTreeError::DFlash)
    }

    pub fn make_shape(
        &self,
        remaining_context: Option<u32>,
    ) -> Option<DFlashTfmTreeShape> {
        let draft_depth = self.shape.dflash_depth_override.unwrap_or(self.dflash.block_size());
        if remaining_context.is_some_and(|remaining| remaining < draft_depth.max(2)) {
            return None;
        }

        let mut shape = self.shape.clone();
        if let Some(remaining) = remaining_context {
            shape.max_tree_depth = shape.max_tree_depth.min(remaining);
            if let DFlashTfmTreeConstructionMethod::Weaver {
                rounds,
                ..
            } = &mut shape.construction_method
            {
                *rounds = (*rounds).min(remaining);
            }
        }
        Some(shape)
    }

    /// The number of draft rows a tree of `shape` is built from, or why it can't be built.
    fn dflash_depth(
        &self,
        shape: &DFlashTfmTreeShape,
    ) -> Result<u32, DFlashTreeError<B>> {
        assert!(shape.tree_budget >= 2, "tree budget needs at least a root and one draft token");

        let block_size = self.dflash.block_size();
        let dflash_depth = shape.dflash_depth_override.unwrap_or(block_size);
        if !(2..=block_size).contains(&dflash_depth) {
            return Err(DFlashTreeError::InvalidTreeShape(format!(
                "dflash depth {dflash_depth} is outside 2..={block_size}"
            )));
        }

        match &shape.construction_method {
            DFlashTfmTreeConstructionMethod::Argmax => {
                if shape.tree_budget > dflash_depth {
                    return Err(DFlashTreeError::InvalidTreeShape(format!(
                        "argmax chain of {} nodes needs {} draft rows, dflash depth is {}",
                        shape.tree_budget,
                        shape.tree_budget - 1,
                        dflash_depth
                    )));
                }
            },
            DFlashTfmTreeConstructionMethod::Weaver {
                ..
            } => {
                let weaver =
                    self.weaver.as_ref().expect("weaver tree construction requires a speculator with weaver weights");
                // `max_depth` counts the root; the weaver's `max_depth` counts edges.
                if shape.max_tree_depth < 2 || shape.max_tree_depth > weaver.max_depth() + 1 {
                    return Err(DFlashTreeError::InvalidTreeShape(format!(
                        "tree max_depth {} is outside 2..={}",
                        shape.max_tree_depth,
                        weaver.max_depth() + 1
                    )));
                }
                if shape.max_tree_depth > dflash_depth {
                    return Err(DFlashTreeError::InvalidTreeShape(format!(
                        "tree of max_depth {} needs {} draft rows, dflash depth is {}",
                        shape.max_tree_depth,
                        shape.max_tree_depth - 1,
                        dflash_depth
                    )));
                }
            },
            DFlashTfmTreeConstructionMethod::Selector {
                candidates,
                sampled_yield_guard,
                ..
            } => {
                if sampled_yield_guard.is_some_and(|g| !(1.0..=shape.tree_budget as f32).contains(&g)) {
                    return Err(DFlashTreeError::InvalidTreeShape(
                        "sampled_yield_guard must lie within the tree budget".into(),
                    ));
                }
                if shape.draft_rows.unwrap_or(self.dflash.vocab_size()) < *candidates {
                    return Err(DFlashTreeError::InvalidTreeShape(
                        "fewer readout rows than selector candidates".into(),
                    ));
                }
                if shape.draft_rows.is_some_and(|rows| rows > self.dflash.vocab_size()) {
                    return Err(DFlashTreeError::InvalidTreeShape(format!(
                        "draft rows {:?} are outside 1..={}",
                        shape.draft_rows,
                        self.dflash.vocab_size()
                    )));
                }
                assert!(
                    self.selector.is_some(),
                    "selector tree construction requires a speculator with selector weights"
                );
                DFlash2Selector::<B>::validate_shape(&Self::selector_shape(shape, dflash_depth), block_size - 1)
                    .map_err(DFlashTreeError::InvalidTreeShape)?;
            },
        }

        Ok(dflash_depth)
    }

    fn selector_shape(
        shape: &DFlashTfmTreeShape,
        dflash_depth: u32,
    ) -> DFlash2SelectorTreeShape {
        let DFlashTfmTreeConstructionMethod::Selector {
            candidates,
            max_children,
            noise_gain,
            noise_decay,
            noise_cap,
            sampled_transition_gain,
            sampled_min_path,
            sampled_repeat_cost,
            ..
        } = shape.construction_method
        else {
            unreachable!("only selector shapes have a selector tree shape");
        };
        DFlash2SelectorTreeShape {
            rows: dflash_depth - 1,
            budget: shape.tree_budget,
            max_depth: shape.max_tree_depth,
            candidates,
            max_children,
            noise_gain,
            noise_decay,
            noise_cap,
            sampled_transition_gain,
            sampled_min_path,
            sampled_repeat_cost,
        }
    }

    /// Encodes the draft that [`Self::propose_tree`] builds a tree of `shape` from.
    pub fn encode_draft(
        &self,
        state: &mut DFlashState<B>,
        target_output_token: impl BufferRef<Backend = B>,
        target_embedding: &Embedding<B>,
        shape: &DFlashTfmTreeShape,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<TreeDraft<B>, DFlashTreeError<B>> {
        let dflash_depth = self.dflash_depth(shape)?;
        let root_position = state.context_length();
        // Weaver normally reads token order. With a prefix, remap only its top-k IDs instead.
        let readout_rows = match shape.construction_method {
            DFlashTfmTreeConstructionMethod::Selector {
                ..
            } => Some(shape.draft_rows.unwrap_or(self.dflash.vocab_size())),
            DFlashTfmTreeConstructionMethod::Weaver {
                ..
            } => shape.draft_rows,
            _ if shape.draft_rows.is_some() => {
                return Err(DFlashTreeError::InvalidTreeShape("draft rows need a selector or Weaver tree".to_string()));
            },
            _ => None,
        };
        let dflash_output = self.dflash.encode_draft(
            target_embedding,
            target_output_token,
            dflash_depth,
            readout_rows,
            state,
            command_buffer,
        )?;
        let candidates = self
            .weaver
            .as_ref()
            .filter(|_| matches!(shape.construction_method, DFlashTfmTreeConstructionMethod::Weaver { .. }))
            .map(|weaver| weaver.encode_candidates(&dflash_output.logits, dflash_depth - 1, command_buffer))
            .transpose()?;

        Ok(TreeDraft {
            dflash_output,
            dflash_depth,
            root_position,
            candidates,
            source: None,
        })
    }

    fn encode_proposal(
        &self,
        draft: &TreeDraft<B>,
        target_output_norm: impl BufferRef<Backend = B>,
        target_output_token: impl BufferRef<Backend = B, Buffer = B::GlobalGpuBuffer>,
        target_embedding: &Embedding<B>,
        shape: &DFlashTfmTreeShape,
        sampling_method: &SamplingMethod,
        prng: &PRng,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<ProposalSource<B>, DFlashTreeError<B>> {
        let TreeDraft {
            dflash_output,
            dflash_depth,
            root_position,
            candidates,
            ..
        } = draft;

        let source = match &shape.construction_method {
            DFlashTfmTreeConstructionMethod::Argmax => {
                let chain_length = shape.tree_budget - 1;
                let batch_topology = BatchTopology::flat(chain_length);
                let sampled = self
                    .sampling
                    .encode(
                        &dflash_output.logits,
                        None::<&B::ConstantBuffer>,
                        None::<&B::ConstantBuffer>,
                        None::<&B::GlobalGpuBuffer>,
                        None::<&B::ConstantBuffer>,
                        &batch_topology,
                        (0..chain_length).into(),
                        &SamplingMethod::Greedy,
                        command_buffer,
                    )
                    .map_err(DFlashTreeError::Backend)?;
                ProposalSource::Argmax {
                    sampled,
                    chain_length,
                }
            },
            DFlashTfmTreeConstructionMethod::Weaver {
                rounds,
                expand_per_round,
                expand_width,
                prune_sigma,
                ..
            } => {
                let weaver =
                    self.weaver.as_ref().expect("weaver tree construction requires a speculator with weaver weights");
                let depth_seeds = (0..weaver.max_depth())
                    .map(|depth| prng.derive(*root_position as u64 + depth as u64))
                    .collect::<Box<[u64]>>();
                let (head, prune_sigma) = match sampling_method {
                    SamplingMethod::Greedy => (None, None),
                    SamplingMethod::Stochastic {
                        ..
                    } => match &self.confidence_head {
                        Some(head) => (Some(head), None),
                        None => (None, *prune_sigma),
                    },
                };
                // The target samples argmax(l / T + G) = argmax(l + T G): the tree sees the noise scaled by T.
                let noise_scale = match sampling_method {
                    SamplingMethod::Stochastic {
                        temperature: Some(temperature),
                        ..
                    } => *temperature,
                    _ => 1.0,
                };
                let weaver_shape = WeaverTreeShape {
                    tree_budget: shape.tree_budget,
                    max_depth: shape.max_tree_depth,
                    dflash_depth: *dflash_depth,
                    rounds: *rounds,
                    expand_per_round: *expand_per_round,
                    expand_width: *expand_width,
                    noise_scale,
                    prune_noise_scale: prune_sigma.map(|sigma| noise_scale / sigma),
                    candidate_scoring: !guarded_context(*root_position as usize)
                        && matches!(
                            sampling_method,
                            SamplingMethod::Stochastic {
                                top_k: Some(20),
                                top_p: Some(0.95),
                                ..
                            }
                        ),
                };
                let tree_slot_count = weaver_shape.slot_count();
                let frontier_capacity = tree_slot_count * weaver_shape.expand_width;
                let tree = weaver.encode_tree(
                    target_output_norm,
                    &dflash_output.draft_hidden,
                    target_embedding,
                    candidates.as_ref().expect("weaver drafts are ranked"),
                    &depth_seeds,
                    target_output_token,
                    weaver_shape,
                    head,
                    command_buffer,
                )?;
                ProposalSource::Weaver {
                    tree,
                    tree_slot_count,
                    frontier_capacity,
                }
            },
            DFlashTfmTreeConstructionMethod::Selector {
                ..
            } => ProposalSource::Selector,
        };

        Ok(source)
    }

    /// Encodes the tree of `shape` over `draft`, which [`Self::encode_draft`] encoded for the same shape.
    pub fn propose_tree(
        &self,
        draft: &mut TreeDraft<B>,
        target_output_norm: impl BufferRef<Backend = B>,
        target_output_token: impl BufferRef<Backend = B, Buffer = B::GlobalGpuBuffer>,
        target_embedding: &Embedding<B>,
        shape: DFlashTfmTreeShape,
        sampling_method: &SamplingMethod,
        prng: &PRng,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<TreeProposal<B>, DFlashTreeError<B>> {
        let source = self.encode_proposal(
            draft,
            target_output_norm,
            target_output_token,
            target_embedding,
            &shape,
            sampling_method,
            prng,
            command_buffer,
        )?;
        let root_position = draft.root_position;

        let budget = shape.tree_budget;
        let context = &*self.context;
        let word_bytes = size_of::<u32>();
        let mut nodes =
            context.create_buffer_gpu(budget as usize * size_of::<GpuTrieNode>()).map_err(DFlashTreeError::Backend)?;
        let mut token_ids =
            context.create_buffer_gpu(budget as usize * word_bytes).map_err(DFlashTreeError::Backend)?;
        let with_seeds = matches!(sampling_method, SamplingMethod::Stochastic { .. });
        let mut seeds = if with_seeds {
            Some(context.create_buffer_gpu(budget as usize * size_of::<u64>()).map_err(DFlashTreeError::Backend)?)
        } else {
            None
        };

        let prng_seed = prng.seed();
        let mut feedback = None;
        match &source {
            ProposalSource::Argmax {
                sampled,
                chain_length,
            } => {
                self.linearize_chain[usize::from(with_seeds)].encode(
                    sampled,
                    target_output_token,
                    &mut nodes,
                    &mut token_ids,
                    seeds.as_mut(),
                    *chain_length,
                    budget,
                    prng_seed,
                    root_position,
                    command_buffer,
                );
            },
            ProposalSource::Weaver {
                tree,
                tree_slot_count,
                frontier_capacity,
            } => {
                // The linearize kernel's scratch: one selection-state word per
                // weaver slot, then the DFS emission stack.
                let total_slots = (*tree_slot_count + *frontier_capacity) as usize;
                let mut stack = command_buffer
                    .allocate_scratch((total_slots + 3 * (shape.max_tree_depth as usize + 2)) * word_bytes)
                    .map_err(DFlashTreeError::Backend)?;
                // The confidence head predicts conditional edge probabilities. Stop
                // paying for entire subtrees once their best path is too unlikely.
                fn path_floor(name: &str) -> f32 {
                    std::env::var(name)
                        .ok()
                        .and_then(|s| s.parse::<f32>().ok())
                        .filter(|p| (0.0..=1.0).contains(p))
                        .unwrap_or(0.0)
                        .ln()
                }
                static FLOOR: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| path_floor("UZU_WEAVER_FLOOR"));
                static FLOOR8: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| path_floor("UZU_WEAVER_FLOOR8"));
                let floor = if with_seeds && self.confidence_head.is_some() {
                    match budget {
                        8 => *FLOOR8,
                        16 => *FLOOR,
                        _ => f32::NEG_INFINITY,
                    }
                } else {
                    f32::NEG_INFINITY
                };
                self.linearize_tree[usize::from(with_seeds)].encode(
                    tree.packed_tree(),
                    tree.frontier(),
                    &mut nodes,
                    &mut token_ids,
                    seeds.as_mut(),
                    &mut stack,
                    *tree_slot_count,
                    *frontier_capacity,
                    floor,
                    budget,
                    prng_seed,
                    root_position,
                    command_buffer,
                );
            },
            ProposalSource::Selector => {
                let selector = self
                    .selector
                    .as_ref()
                    .expect("selector tree construction requires a speculator with selector weights");
                let sampling = match sampling_method {
                    SamplingMethod::Greedy => SelectorSampling::Greedy,
                    SamplingMethod::Stochastic {
                        temperature,
                        ..
                    } => SelectorSampling::Stochastic {
                        noise_scale: temperature.unwrap_or(1.0),
                    },
                };
                let mut draft_probs =
                    context.create_buffer_gpu(budget as usize * size_of::<f32>()).map_err(DFlashTreeError::Backend)?;
                selector.encode_tree(
                    &draft.dflash_output.draft_hidden,
                    &draft.dflash_output.logits,
                    draft.dflash_output.logit_columns,
                    target_output_token,
                    &Self::selector_shape(&shape, draft.dflash_depth),
                    &sampling,
                    &self.calibration.acceptance(with_seeds),
                    prng_seed,
                    root_position,
                    SelectorTreeOutputs {
                        nodes: &mut nodes,
                        token_ids: &mut token_ids,
                        seeds: seeds.as_mut(),
                        draft_probs: &mut draft_probs,
                    },
                    command_buffer,
                )?;
                feedback = Some(SelectorFeedback {
                    draft_probs,
                    stochastic: with_seeds,
                    calibration: self.calibration.clone(),
                });
            },
        }

        let is_flat = matches!(source, ProposalSource::Argmax { .. });
        draft.source = Some(source);

        Ok(TreeProposal {
            topology: BatchTopology::trie(nodes, budget, is_flat),
            token_ids,
            seeds,
            feedback,
        })
    }
}

#[cfg(test)]
#[path = "../../unit/speculators/dflash_tfm_test.rs"]
mod tests;
