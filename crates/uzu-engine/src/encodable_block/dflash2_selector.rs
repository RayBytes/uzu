use std::range::Range;

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, Kernels,
        kernel::{DFlash2SelectorTreeKernel, radix_top_k_small::RadixTopKSmall},
    },
    config::dflash2_selector::DFlash2SelectorConfig,
    data_type::DataType,
    encodable_block::linear::{Linear, LinearBlockError, LinearEncodeError},
    safetensors::{ParameterLoaderError, ParameterTree},
    speculators::selector_calibration::Acceptance,
    utils::size_for_shape::size_for_shape,
};

const DATA_TYPE: DataType = DataType::BF16;

/// Limits of the tree kernel's threadgroup storage (`dflash2_selector/selector_tree.metal`).
pub const SELECTOR_MAX_NODES: u32 = 64;
pub const SELECTOR_MAX_CANDIDATES: u32 = 32;
pub const SELECTOR_MAX_RANK: u32 = 512;

#[derive(Debug, Error)]
pub enum DFlash2SelectorNewError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("the selector does not fit its draft: {0}")]
    Mismatch(String),
}

#[derive(Debug, Error)]
pub enum DFlash2SelectorEncodeError<B: Backend> {
    #[error("backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("invalid selector tree shape: {0}")]
    InvalidShape(String),
}

/// How a selector tree grows over a draft of `rows` lookahead rows.
pub struct DFlash2SelectorTreeShape {
    pub rows: u32,
    pub budget: u32,
    /// Counts the root.
    pub max_depth: u32,
    pub candidates: u32,
    pub max_children: u32,
}

/// The target's sampling as the tree must anticipate it: the stochastic target draws with Gumbel noise of the
/// tree's seeds, which the tree adds to its scores at this scale (the temperature).
pub enum SelectorSampling {
    Greedy,
    Stochastic {
        noise_scale: f32,
    },
}

/// The trie a selector tree writes: `budget` nodes in preorder, their tokens and, for a stochastic target, seeds.
pub struct SelectorTreeOutputs<'a, B: Backend> {
    pub nodes: &'a mut B::GlobalGpuBuffer,
    pub token_ids: &'a mut B::GlobalGpuBuffer,
    pub seeds: Option<&'a mut B::GlobalGpuBuffer>,
    /// Each node's draft probability among its parent's candidates (f32), -1 for the root and padding.
    pub draft_probs: &'a mut B::GlobalGpuBuffer,
}

/// DFlash2's candidate selector, which proposes a tree over the draft's top candidates per lookahead row, scoring
/// each candidate after its predecessor with a low-rank transition.
pub struct DFlash2Selector<B: Backend> {
    hidden_projection: Box<dyn Linear<B>>,
    predecessor_codebook: B::GlobalGpuBuffer,
    successor_codebook: B::GlobalGpuBuffer,
    top_k: <B::Kernels as Kernels>::RadixTopKSmall,
    tree: [<B::Kernels as Kernels>::DFlash2SelectorTreeKernel; 2],
    /// The token of each readout row as stored (u32), which the draft's logit columns follow.
    column_tokens: B::GlobalGpuBuffer,
    model_dim: u32,
    vocab_size: u32,
    rank: u32,
}

impl<B: Backend> DFlash2Selector<B> {
    pub async fn new(
        config: &DFlash2SelectorConfig,
        draft_model_dim: u32,
        draft_vocab_size: u32,
        readout_physical_tokens: Option<&[u32]>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DFlash2SelectorNewError<B>> {
        if (config.model_dim, config.vocab_size) != (draft_model_dim, draft_vocab_size) {
            return Err(DFlash2SelectorNewError::Mismatch(format!(
                "selector model_dim {} and vocab_size {}, draft {} and {}",
                config.model_dim, config.vocab_size, draft_model_dim, draft_vocab_size
            )));
        }
        if config.rank == 0 || config.rank > SELECTOR_MAX_RANK {
            return Err(DFlash2SelectorNewError::Mismatch(format!(
                "rank {} is outside 1..={SELECTOR_MAX_RANK}",
                config.rank
            )));
        }
        let hidden_projection = <dyn Linear<B>>::new(
            config.model_dim,
            config.rank,
            DATA_TYPE,
            false,
            &parameter_tree.subtree("hidden_projection"),
            context,
        )
        .await?;
        let codebook_shape = [config.vocab_size, config.rank];
        let predecessor_codebook =
            parameter_tree.read_buffer("predecessor_codebook", &codebook_shape, DATA_TYPE).await?;
        let successor_codebook = parameter_tree.read_buffer("successor_codebook", &codebook_shape, DATA_TYPE).await?;
        let top_k = <B::Kernels as Kernels>::RadixTopKSmall::new(context).map_err(DFlash2SelectorNewError::Backend)?;
        let tree = [
            <B::Kernels as Kernels>::DFlash2SelectorTreeKernel::new(context, false)
                .map_err(DFlash2SelectorNewError::Backend)?,
            <B::Kernels as Kernels>::DFlash2SelectorTreeKernel::new(context, true)
                .map_err(DFlash2SelectorNewError::Backend)?,
        ];
        let column_tokens = match readout_physical_tokens {
            Some(tokens) => tokens.into(),
            None => (0..config.vocab_size).collect::<Box<[u32]>>(),
        };
        let mut column_tokens_buffer =
            context.create_buffer_cpu_gpu(size_of_val(&*column_tokens)).map_err(DFlash2SelectorNewError::Backend)?;
        column_tokens_buffer.copyin(&column_tokens);
        Ok(Self {
            column_tokens: column_tokens_buffer.handoff().map_err(DFlash2SelectorNewError::Backend)?,
            hidden_projection,
            predecessor_codebook,
            successor_codebook,
            top_k,
            tree,
            model_dim: config.model_dim,
            vocab_size: config.vocab_size,
            rank: config.rank,
        })
    }

    pub fn validate_shape(
        shape: &DFlash2SelectorTreeShape,
        block_rows: u32,
    ) -> Result<(), String> {
        let DFlash2SelectorTreeShape {
            rows,
            budget,
            max_depth,
            candidates,
            max_children,
        } = *shape;
        if !(2..=SELECTOR_MAX_NODES).contains(&budget) {
            return Err(format!("tree budget {budget} is outside 2..={SELECTOR_MAX_NODES}"));
        }
        if !(1..=SELECTOR_MAX_CANDIDATES).contains(&candidates) {
            return Err(format!("candidate count {candidates} is outside 1..={SELECTOR_MAX_CANDIDATES}"));
        }
        if !(1..=candidates).contains(&max_children) {
            return Err(format!("children per node {max_children} is outside 1..={candidates}"));
        }
        if rows == 0 || rows > block_rows {
            return Err(format!("{rows} draft rows, the block has {block_rows}"));
        }
        if !(2..=rows + 1).contains(&max_depth) {
            return Err(format!("tree max_depth {max_depth} is outside 2..={}", rows + 1));
        }
        Ok(())
    }

    /// Encodes the tree over a draft's normalized output rows `draft_hidden` (the anchor's, then the `shape.rows`
    /// lookahead rows) and its lookahead logits `logits`, rooted at `root_token`.
    pub fn encode_tree(
        &self,
        draft_hidden: impl BufferRef<Backend = B>,
        logits: impl BufferRef<Backend = B>,
        logit_columns: u32,
        root_token: impl BufferRef<Backend = B>,
        shape: &DFlash2SelectorTreeShape,
        sampling: &SelectorSampling,
        acceptance: &Acceptance,
        prng_seed: u64,
        root_position: u32,
        outputs: SelectorTreeOutputs<'_, B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlash2SelectorEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("dflash2 selector tree");
        Self::validate_shape(shape, shape.rows).map_err(DFlash2SelectorEncodeError::InvalidShape)?;
        let rows = shape.rows;
        assert!(
            logit_columns <= self.vocab_size && logits.size() >= size_for_shape(&[rows, logit_columns], DATA_TYPE),
            "draft logits do not cover the lookahead rows"
        );
        let row_bytes = size_for_shape(&[self.model_dim], DATA_TYPE);
        assert!(draft_hidden.size() >= (rows as usize + 1) * row_bytes, "draft hidden rows do not cover the lookahead");

        let candidate_shape = [rows, shape.candidates];
        let mut candidate_ids = command_buffer
            .allocate_scratch_for_shape(&candidate_shape, DataType::U32)
            .map_err(DFlash2SelectorEncodeError::Backend)?;
        let mut candidate_logits = command_buffer
            .allocate_scratch_for_shape(&candidate_shape, DataType::F32)
            .map_err(DFlash2SelectorEncodeError::Backend)?;
        self.top_k
            .encode(
                logits,
                &mut candidate_ids,
                &mut candidate_logits,
                rows,
                logit_columns,
                shape.candidates,
                true,
                command_buffer,
            )
            .map_err(DFlash2SelectorEncodeError::Backend)?;

        // The selector reads each lookahead row's own output row, past the anchor's.
        let mut lookahead_hidden =
            command_buffer.allocate_scratch(rows as usize * row_bytes).map_err(DFlash2SelectorEncodeError::Backend)?;
        let lookahead_rows = Range::from(row_bytes..(rows as usize + 1) * row_bytes);
        command_buffer.encode_copy(draft_hidden.subrange(lookahead_rows), &mut lookahead_hidden);
        let selector_hidden = self.hidden_projection.encode(lookahead_hidden, rows, command_buffer)?;

        let (stochastic, noise_scale) = match sampling {
            SelectorSampling::Greedy => (false, 0.0),
            SelectorSampling::Stochastic {
                noise_scale,
            } => (true, *noise_scale),
        };
        let SelectorTreeOutputs {
            nodes,
            token_ids,
            seeds,
            draft_probs,
        } = outputs;
        let calibration = command_buffer
            .allocate_constant_from_slice(&acceptance.parameters())
            .map_err(DFlash2SelectorEncodeError::Backend)?;
        self.tree[usize::from(stochastic)].encode(
            &candidate_ids,
            &candidate_logits,
            &selector_hidden,
            &self.predecessor_codebook,
            &self.successor_codebook,
            &self.column_tokens,
            root_token,
            &calibration,
            nodes,
            token_ids,
            seeds,
            draft_probs,
            rows,
            shape.candidates,
            self.rank,
            self.vocab_size,
            shape.budget,
            shape.max_depth,
            shape.max_children,
            noise_scale,
            prng_seed,
            root_position,
            command_buffer,
        );
        Ok(())
    }
}
