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
    #[error("UZU_TRANSITION_WEIGHTS: {0}")]
    InvalidTransitionNet(#[source] std::io::Error),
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
    pub noise_gain: f32,
    pub noise_decay: f32,
    pub noise_cap: Option<f32>,
    pub sampled_transition_gain: f32,
    pub sampled_min_path: f32,
    pub sampled_repeat_cost: f32,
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

#[derive(Clone, Copy)]
enum DepthProfile {
    Off,
    Both,
    Unpruned,
}

impl DepthProfile {
    fn enabled(
        self,
        shape: &DFlash2SelectorTreeShape,
        stochastic: bool,
    ) -> bool {
        stochastic
            && shape.rows == 7
            && shape.budget == 8
            && match self {
                Self::Off => false,
                Self::Both => true,
                Self::Unpruned => shape.sampled_min_path == 0.0,
            }
    }
}

/// DFlash2's candidate selector, which proposes a tree over the draft's top candidates per lookahead row, scoring
/// each candidate after its predecessor with a low-rank transition.
pub struct DFlash2Selector<B: Backend> {
    depth_profile: DepthProfile,
    acceptance_blend: f32,
    transition_weights: [f32; 81],
    lattice_weights: Option<[f32; 289]>,
    branch_floor: f32,
    hidden_projection: Box<dyn Linear<B>>,
    predecessor_codebook: B::GlobalGpuBuffer,
    successor_codebook: B::GlobalGpuBuffer,
    physical_successor_rows: Option<u32>,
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
        draft_rows: Option<u32>,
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
        // Packed rows contain rank signed bytes followed by a BF16 scale. The
        // even rank keeps each scale and the next row two-byte aligned.
        let (predecessor_codebook, q8) =
            match parameter_tree.read_buffer("predecessor_codebook", &codebook_shape, DATA_TYPE).await {
                Ok(buffer) => (buffer, false),
                Err(ParameterLoaderError::KeyNotFound(_)) if config.rank % 2 == 0 => {
                    let shape = [config.vocab_size, config.rank + 2];
                    (parameter_tree.read_buffer("predecessor_q8", &shape, DataType::U8).await?, true)
                },
                Err(error) => return Err(error.into()),
            };
        // Only a proposed token can be a successor. The root can be *any* target
        // token, so the predecessor table always remains full and in token order.
        let (successor_codebook, physical_successor_rows) =
            match parameter_tree.read_buffer("successor_codebook", &codebook_shape, DATA_TYPE).await {
                Ok(_) if q8 => return Err(DFlash2SelectorNewError::Mismatch("mixed selector formats".into())),
                Ok(buffer) => (buffer, None),
                Err(ParameterLoaderError::KeyNotFound(_)) => {
                    let n = draft_rows.unwrap_or(draft_vocab_size);
                    if n == 0 || n > draft_vocab_size {
                        return Err(DFlash2SelectorNewError::Mismatch("invalid compact selector width".into()));
                    }
                    let tokens = parameter_tree.read_slice::<u32>("physical_successor_tokens", &[n]).await?;
                    let matches = match readout_physical_tokens {
                        Some(ids) => ids.get(..n as usize) == Some(tokens.as_ref()),
                        None => tokens.iter().copied().eq(0..n),
                    };
                    if !matches {
                        return Err(DFlash2SelectorNewError::Mismatch(
                            "compact selector and target vocabulary order differ".into(),
                        ));
                    }
                    let buffer = if q8 {
                        parameter_tree.read_buffer("physical_successor_q8", &[n, config.rank + 2], DataType::U8).await?
                    } else {
                        parameter_tree.read_buffer("physical_successor_codebook", &[n, config.rank], DATA_TYPE).await?
                    };
                    (buffer, Some(n))
                },
                Err(error) => return Err(error.into()),
            };
        let top_k = <B::Kernels as Kernels>::RadixTopKSmall::new(context).map_err(DFlash2SelectorNewError::Backend)?;
        let lattice_weights = super::candidate_weights::load("UZU_LATTICE_WEIGHTS")
            .map_err(DFlash2SelectorNewError::InvalidTransitionNet)?;
        let portfolio = draft_vocab_size == 248320
            && draft_rows == Some(97920)
            && lattice_weights.is_none()
            && crate::speculators::dspine2::c31_enabled("inco");
        let tree = [
            <B::Kernels as Kernels>::DFlash2SelectorTreeKernel::new(context, false, q8, false, false)
                .map_err(DFlash2SelectorNewError::Backend)?,
            <B::Kernels as Kernels>::DFlash2SelectorTreeKernel::new(
                context,
                true,
                q8,
                lattice_weights.is_some(),
                portfolio,
            )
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
            lattice_weights,
            branch_floor: std::env::var("UZU_BRANCH_FLOOR")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| (0.0..=1.0).contains(v))
                .unwrap_or(0.0),
            transition_weights: super::candidate_weights::load("UZU_TRANSITION_WEIGHTS")
                .map_err(DFlash2SelectorNewError::InvalidTransitionNet)?
                .unwrap_or(include!("accept_weights.rs")),
            acceptance_blend: std::env::var("UZU_ACCEPT_BLEND")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|b| (0.0..=1.0).contains(b))
                .unwrap_or(0.0),
            depth_profile: match std::env::var("UZU_DEPTH_PROFILE").as_deref() {
                Ok("1") => DepthProfile::Both,
                Ok("unpruned") => DepthProfile::Unpruned,
                _ => DepthProfile::Off,
            },
            column_tokens: column_tokens_buffer.handoff().map_err(DFlash2SelectorNewError::Backend)?,
            hidden_projection,
            predecessor_codebook,
            successor_codebook,
            physical_successor_rows,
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
            noise_gain,
            noise_decay,
            noise_cap,
            sampled_transition_gain,
            sampled_min_path,
            sampled_repeat_cost,
        } = *shape;
        if !(0.0..=1.0).contains(&sampled_repeat_cost) {
            return Err("sampled_repeat_cost must lie in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&sampled_min_path) {
            return Err("sampled_min_path must be a probability".into());
        }
        if noise_cap.is_some_and(|cap| !cap.is_finite() || cap < 0.0)
            || !sampled_transition_gain.is_finite()
            || sampled_transition_gain < 0.0
        {
            return Err("selector noise cap and sampled transition gain must be finite and nonnegative".into());
        }
        if !noise_gain.is_finite() || noise_gain < 0.0 || !noise_decay.is_finite() || noise_decay < 0.0 {
            return Err("selector noise gain and decay must be finite and nonnegative".to_string());
        }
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
        if self.physical_successor_rows.is_some_and(|n| logit_columns > n) {
            return Err(DFlash2SelectorEncodeError::InvalidShape("draft exceeds compact successor table".into()));
        }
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
        // Keep the target draw unchanged. Only the proposal's use of that draw varies by depth.
        let tuned = self.depth_profile.enabled(shape, stochastic);
        // Include the CPU backend's expansion of the final node as well.
        let mut params = [0.0; 28 + 289];
        static SMALL_SCORE: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("UZU_SMALL_SCORE").as_deref() == Ok("1"));
        let eligible = shape.budget == 8 || (shape.budget == 5 && *SMALL_SCORE);
        let blend = if stochastic && noise_scale == 1.0 && !tuned && rows == 7 && eligible && shape.candidates == 32 {
            self.acceptance_blend
        } else {
            0.0
        };
        // Learned weights always follow seven tuples, including for five-node verification.
        let mut len = if blend > 0.0 {
            28
        } else {
            4 * rows.min(shape.budget) as usize
        };
        for (d, row) in params[..len].chunks_exact_mut(4).enumerate() {
            let gain = shape.noise_gain / (1.0 + shape.noise_decay * d as f32);
            let mut values = [
                noise_scale * shape.noise_gain / (1.0 + shape.noise_decay * d as f32),
                shape.sampled_transition_gain,
                -f32::MAX,
                shape.noise_cap.unwrap_or(f32::MAX),
            ];
            if tuned {
                let [weight, transition, floor, cap] = match (shape.sampled_min_path > 0.0, d) {
                    (false, 0) => [0.65, 0.5, -99., 4.],
                    (false, 1) => [0.65, 1., -0.5, 6.],
                    (false, 2..=3) => [0.5, 0.85, 0., 99.],
                    (false, _) => [0.15, 1., -99., 2.],
                    (true, 0) => [gain, 0.7, -99., 4.],
                    (true, 1) => [gain, 0.75, -99., 4.],
                    (true, 2..=3) => [gain, 0.75, -0.5, 4.],
                    (true, _) => [1., 0.75, -99., 2.],
                };
                values = [noise_scale * weight, transition, floor, cap];
            }
            row.copy_from_slice(&values);
        }
        if blend > 0.0 {
            debug_assert_eq!(len, 28);
            let weights = self.lattice_weights.as_ref().map_or(self.transition_weights.as_slice(), |w| w.as_slice());
            params[len..len + weights.len()].copy_from_slice(weights);
            len += weights.len();
        }
        let depth_params =
            command_buffer.allocate_constant_from_slice(&params[..len]).map_err(DFlash2SelectorEncodeError::Backend)?;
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
            u32::from(self.physical_successor_rows.is_some()),
            shape.budget,
            shape.max_depth,
            shape.max_children,
            &depth_params,
            blend,
            if stochastic && shape.budget == 8 && rows == 7 {
                self.branch_floor
            } else {
                0.0
            },
            shape.sampled_min_path.ln(),
            (shape.sampled_min_path * shape.sampled_repeat_cost).ln(),
            prng_seed,
            root_position,
            command_buffer,
        );
        Ok(())
    }
}
