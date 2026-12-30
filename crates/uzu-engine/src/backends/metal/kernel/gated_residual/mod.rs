use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
            Context, CpuBuffer,
            gpu_types::gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
            kernel::gated_residual::{GatedResidualPendingWrite, GatedResidualReadKernel},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::{
                gated_residual::{GatedResidualBatchTier, GatedResidualReadScratch},
                matmul::MetalMatmul,
            },
            kernel::{
                GatedResidualPrepareWeightsMetalKernel, GatedResidualReadDownMetalKernel,
                GatedResidualReadMegaMetalKernel, GatedResidualReadNormMetalKernel, GatedResidualReadStreamMetalKernel,
                GatedResidualReadUpMetalKernel,
            },
        },
    },
    data_type::DataType,
};

const MEGA_MAX_BATCH: u32 = 32;
const GROUP_SIZE: u32 = 64;

enum DecodeKernel {
    Main(GatedResidualReadMegaMetalKernel),
    Stream(GatedResidualReadStreamMetalKernel),
}

struct MegaTierPipelines {
    le8: DecodeKernel,
    le16: DecodeKernel,
    le32: DecodeKernel,
}

struct MegaPipelines {
    read: MegaTierPipelines,
    write_read: MegaTierPipelines,
}

struct StagedPipelines {
    norm_read: GatedResidualReadNormMetalKernel,
    norm_write_read: GatedResidualReadNormMetalKernel,
    down_small: GatedResidualReadDownMetalKernel,
    down_large: GatedResidualReadDownMetalKernel,
    panels: Option<[GatedResidualReadDownMetalKernel; 2]>,
    up: GatedResidualReadUpMetalKernel,
}

pub struct MetalGatedResidualReadKernel {
    model_dim: u32,
    stream_count: u32,
    low_rank_dim: u32,
    has_write_gate: bool,
    weights_format: GatedResidualWeightsFormat,
    supports_mxu: bool,
    down_k_splits: u32,
    write_k_splits: u32,
    mega: Option<MegaPipelines>,
    staged: StagedPipelines,
    compact_norm: bool,
}

impl MetalGatedResidualReadKernel {
    #[cfg(test)]
    pub(crate) fn configure_test_prefill(
        &mut self,
        context: &MetalContext,
        compact: bool,
    ) -> Result<(), MetalError> {
        let matmul = MetalMatmul::best_for(context);
        self.compact_norm = compact;
        self.staged.norm_write_read = GatedResidualReadNormMetalKernel::new(
            context,
            matmul,
            self.weights_format,
            self.model_dim,
            self.stream_count,
            1e-6,
            1.0,
            true,
            true,
            self.compact_norm,
        )?;
        self.staged.up = GatedResidualReadUpMetalKernel::new(
            context,
            matmul,
            self.weights_format,
            self.model_dim,
            self.stream_count,
            self.low_rank_dim,
            true,
            self.compact_norm,
            1.0,
        )?;
        Ok(())
    }

    fn compute_mega_schedule(
        max_workers: u32,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        has_write_gate: bool,
    ) -> (u32, u32, u32) {
        let stream_dim = stream_count * model_dim;
        let total_k_groups = (stream_dim / GROUP_SIZE).max(1);
        let down_blocks = (low_rank_dim / 32).max(1);
        let up_blocks = (model_dim / 32).max(1);

        // Size the persistent grid up to 2 * gpu_core_count TGs x 8 SGs, never launching more TGs than
        // the kernel's natural phase parallelism (down_tasks + write_k_splits, up_blocks).
        let max_splits = (max_workers / down_blocks).clamp(1, total_k_groups);
        let down_k_splits = if max_splits >= 8 && total_k_groups.is_multiple_of(32) {
            8
        } else if max_splits >= 4 && total_k_groups.is_multiple_of(16) {
            4
        } else {
            max_splits
        };
        let down_tasks = down_blocks * down_k_splits;
        let write_k_splits = if has_write_gate {
            // 1 uint4 packet/thread across 256 threads/TG = 32 G64 groups per W_write TG.
            let natural_splits = total_k_groups.div_ceil(32).max(1);
            let free_workers = max_workers.saturating_sub(down_tasks);
            let cap = if free_workers >= 1 {
                free_workers
            } else {
                max_workers
            };
            natural_splits.min(cap).clamp(1, total_k_groups)
        } else {
            0
        };
        let workers = max_workers.min((down_tasks + write_k_splits).max(up_blocks)).max(1);
        (workers, down_k_splits, write_k_splits)
    }
}

impl GatedResidualReadKernel<Metal> for MetalGatedResidualReadKernel {
    fn new(
        context: &MetalContext,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        norm_epsilon: f32,
        norm_scale_offset: f32,
        has_write_gate: bool,
        has_output_rht: bool,
        weights_format: GatedResidualWeightsFormat,
    ) -> Result<Self, MetalError> {
        assert!(model_dim.is_multiple_of(GROUP_SIZE), "model_dim ({model_dim}) must be a multiple of {GROUP_SIZE}");
        assert!(
            low_rank_dim.is_multiple_of(GROUP_SIZE),
            "low_rank_dim ({low_rank_dim}) must be a multiple of {GROUP_SIZE}"
        );
        assert!(stream_count <= 8, "stream_count ({stream_count}) must be <= 8");

        let max_workers = 2 * context.gpu_core_count;
        let (workers, down_k_splits, write_k_splits) =
            Self::compute_mega_schedule(max_workers, model_dim, stream_count, low_rank_dim, has_write_gate);
        let matmul = MetalMatmul::best_for(context);

        let mega = if context.supports_dynamic_caching {
            let stream = crate::backends::metal::kernel::spine_verifier();
            let make_tiers = |has_pending_write| -> Result<MegaTierPipelines, MetalError> {
                let make_mega = |tier| {
                    if stream {
                        // On the 16-core M5 Pro, four K splits occupy all 32 workers:
                        // the last blocks wait for W_write. Leave a free stripe on
                        // narrow batches. Wider panels prefer four-way reduction.
                        let down_k_splits = if matches!(tier, GatedResidualBatchTier::Le8)
                            && context.supports_mxu
                            && workers == 32
                            && down_k_splits == 4
                            && model_dim == 2048
                            && stream_count == 4
                            && low_rank_dim == 256
                            && matches!(weights_format, GatedResidualWeightsFormat::Int8H32)
                        {
                            3
                        } else {
                            down_k_splits
                        };
                        return GatedResidualReadStreamMetalKernel::new(
                            context,
                            matmul,
                            weights_format,
                            tier,
                            down_k_splits,
                            write_k_splits,
                            model_dim,
                            stream_count,
                            low_rank_dim,
                            norm_epsilon,
                            norm_scale_offset,
                            has_pending_write,
                            has_write_gate,
                            has_output_rht,
                            workers,
                        )
                        .map(DecodeKernel::Stream);
                    }
                    GatedResidualReadMegaMetalKernel::new(
                        context,
                        matmul,
                        weights_format,
                        tier,
                        down_k_splits,
                        write_k_splits,
                        model_dim,
                        stream_count,
                        low_rank_dim,
                        norm_epsilon,
                        norm_scale_offset,
                        has_pending_write,
                        has_write_gate,
                        has_output_rht,
                        std::env::var("UZU_PAIR_COLUMNS").as_deref() == Ok("1"),
                        std::env::var("UZU_INLINE_WRITE").as_deref() == Ok("1"),
                        workers,
                    )
                    .map(DecodeKernel::Main)
                };
                Ok(MegaTierPipelines {
                    le8: make_mega(GatedResidualBatchTier::Le8)?,
                    le16: make_mega(GatedResidualBatchTier::Le16)?,
                    le32: make_mega(GatedResidualBatchTier::Le32)?,
                })
            };
            Some(MegaPipelines {
                read: make_tiers(false)?,
                write_read: make_tiers(true)?,
            })
        } else {
            None
        };

        let compact_norm = matches!(weights_format, GatedResidualWeightsFormat::Int8H32)
            && context.supports_mxu
            && context.gpu_core_count == 16
            && model_dim == 2048
            && stream_count == 4
            && low_rank_dim == 256
            && std::env::var("UZU_PREFILL_GATES").as_deref() == Ok("1");
        let make_norm = |has_pending_write| {
            GatedResidualReadNormMetalKernel::new(
                context,
                matmul,
                weights_format,
                model_dim,
                stream_count,
                norm_epsilon,
                norm_scale_offset,
                has_pending_write,
                has_write_gate,
                compact_norm,
            )
        };
        let staged = StagedPipelines {
            norm_read: make_norm(false)?,
            norm_write_read: make_norm(true)?,
            down_small: GatedResidualReadDownMetalKernel::new(
                context,
                matmul,
                weights_format,
                0,
                model_dim,
                stream_count,
                low_rank_dim,
                false,
            )?,
            down_large: GatedResidualReadDownMetalKernel::new(
                context,
                matmul,
                weights_format,
                0,
                model_dim,
                stream_count,
                low_rank_dim,
                true,
            )?,
            panels: if compact_norm
                && matmul == MetalMatmul::Mxu16x16x16
                && crate::backends::metal::kernel::spine_verifier()
            {
                let build = |p| {
                    GatedResidualReadDownMetalKernel::new(
                        context,
                        matmul,
                        weights_format,
                        p,
                        model_dim,
                        stream_count,
                        low_rank_dim,
                        true,
                    )
                };
                Some([build(1)?, build(2)?])
            } else {
                None
            },
            up: GatedResidualReadUpMetalKernel::new(
                context,
                matmul,
                weights_format,
                model_dim,
                stream_count,
                low_rank_dim,
                has_output_rht,
                compact_norm,
                norm_scale_offset,
            )?,
        };

        Ok(Self {
            model_dim,
            stream_count,
            low_rank_dim,
            has_write_gate,
            weights_format,
            supports_mxu: context.supports_mxu,
            down_k_splits,
            write_k_splits,
            mega,
            staged,
            compact_norm,
        })
    }

    async fn prepare_weights(
        &self,
        down_weights: &mut <Metal as Backend>::GlobalGpuBuffer,
        up_weights: &mut <Metal as Backend>::GlobalGpuBuffer,
        context: &MetalContext,
    ) -> Result<(), MetalError> {
        if !context.supports_mxu {
            return Ok(());
        }
        let stream_dim = self.stream_count * self.model_dim;
        let prepare = GatedResidualPrepareWeightsMetalKernel::new(context, self.weights_format)?;
        let mut packed_down = context.create_buffer_gpu(down_weights.size())?;
        let mut packed_up = context.create_buffer_gpu(up_weights.size())?;
        let mut cb = context.create_command_buffer(Some("prepare GatedResidual weights"), None)?;
        prepare.encode(&*down_weights, &mut packed_down, self.low_rank_dim, stream_dim, &mut cb);
        prepare.encode(&*up_weights, &mut packed_up, stream_dim, self.low_rank_dim, &mut cb);
        cb.end_encoding().submit().wait_until_completed().await?;
        *down_weights = packed_down;
        *up_weights = packed_up;
        Ok(())
    }

    fn encode(
        &self,
        mut stream: impl BufferMut<Backend = Metal>,
        pending_write: Option<
            GatedResidualPendingWrite<impl BufferRef<Backend = Metal>, impl BufferRef<Backend = Metal>>,
        >,
        batch_dim: u32,
        weights: GatedResidualReadWeights<'_, Metal>,
        output: &mut <Metal as Backend>::ScratchBuffer,
        write_gates: Option<&mut <Metal as Backend>::ScratchBuffer>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let is_int8 = self.weights_format == GatedResidualWeightsFormat::Int8H32;
        let use_w8a8 = is_int8 && self.supports_mxu;
        let stream_dim = self.stream_count * self.model_dim;
        let act_dtype = if use_w8a8 {
            DataType::I8
        } else {
            DataType::BF16
        };

        let down_blocks = self.low_rank_dim / 32;
        let mut xn = if self.compact_norm && (batch_dim > MEGA_MAX_BATCH || self.mega.is_none()) {
            command_buffer.allocate_scratch_for_shape(&[batch_dim, self.stream_count], DataType::F32)?
        } else {
            command_buffer
                .allocate_scratch_for_shape(&[batch_dim, self.stream_count, self.model_dim], DataType::BF16)?
        };
        let mut xn_rot = is_int8
            .then(|| {
                command_buffer.allocate_scratch_for_shape(&[batch_dim, self.stream_count, self.model_dim], act_dtype)
            })
            .transpose()?;
        let mut xn_rot_scales = use_w8a8
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, stream_dim / GROUP_SIZE], DataType::F32))
            .transpose()?;
        let mut hidden = command_buffer.allocate_scratch_for_shape(&[batch_dim, self.low_rank_dim], act_dtype)?;
        let mut hidden_scales = use_w8a8
            .then(|| command_buffer.allocate_scratch_for_shape(&[batch_dim, down_blocks], DataType::F32))
            .transpose()?;

        let (prev_write_gates, prev_update) = match pending_write {
            Some(GatedResidualPendingWrite {
                write_gates,
                update,
            }) => (Some(write_gates), Some(update)),
            None => (None, None),
        };
        let has_pending_write = prev_write_gates.is_some();

        if let Some(mega) = &self.mega
            && batch_dim <= MEGA_MAX_BATCH
        {
            let mut down_partials = (self.down_k_splits > 1)
                .then(|| {
                    command_buffer
                        .allocate_scratch_for_shape(&[down_blocks, batch_dim, self.down_k_splits, 32], DataType::F32)
                })
                .transpose()?;
            let mut write_partials = (self.has_write_gate && self.write_k_splits > 0)
                .then(|| {
                    command_buffer
                        .allocate_scratch_for_shape(&[self.write_k_splits, batch_dim, self.stream_count], DataType::F32)
                })
                .transpose()?;

            let counter_slots = (6 + down_blocks) as usize;
            let mut counters = command_buffer.allocate_constant(counter_slots * 16 * size_of::<u32>())?;
            counters.as_slice_mut::<u32>().fill(0);

            let scratch = GatedResidualReadScratch {
                xn: &mut xn,
                xn_rot: xn_rot.as_mut(),
                xn_rot_scales: xn_rot_scales.as_mut(),
                hidden: &mut hidden,
                hidden_scales: hidden_scales.as_mut(),
                down_partials: down_partials.as_mut(),
                write_partials: write_partials.as_mut(),
            };

            let tiers = if has_pending_write {
                &mega.write_read
            } else {
                &mega.read
            };
            let kernel = if batch_dim <= 8 {
                &tiers.le8
            } else if batch_dim <= 16 {
                &tiers.le16
            } else {
                &tiers.le32
            };
            match kernel {
                DecodeKernel::Main(k) => k.encode(
                    stream,
                    prev_write_gates,
                    prev_update,
                    output,
                    write_gates,
                    weights,
                    scratch,
                    &mut counters,
                    batch_dim,
                    command_buffer,
                ),
                DecodeKernel::Stream(k) => k.encode(
                    stream,
                    prev_write_gates,
                    prev_update,
                    output,
                    write_gates,
                    weights,
                    scratch,
                    &mut counters,
                    batch_dim,
                    command_buffer,
                ),
            };
            return Ok(());
        }

        // Non-persistent staged path (prefill batch_dim > 32 or pre-M3).
        let norm_kernel = if has_pending_write {
            &self.staged.norm_write_read
        } else {
            &self.staged.norm_read
        };
        norm_kernel.encode(
            stream.reborrow(),
            prev_write_gates,
            prev_update,
            weights,
            &mut xn,
            xn_rot.as_mut(),
            xn_rot_scales.as_mut(),
            write_gates,
            batch_dim,
            command_buffer,
        );
        let down_act = xn_rot.as_ref().unwrap_or(&xn);
        let down_kernel = if let Some([narrow, wide]) = &self.staged.panels {
            // Four column blocks for 16 cores; keep at least two tiles per core in flight.
            if batch_dim > 640 {
                wide
            } else if batch_dim > 256 {
                narrow
            } else {
                &self.staged.down_small
            }
        } else if batch_dim > 512 {
            &self.staged.down_large
        } else {
            &self.staged.down_small
        };
        down_kernel.encode(
            down_act,
            xn_rot_scales.as_ref(),
            weights,
            &mut hidden,
            hidden_scales.as_mut(),
            batch_dim,
            command_buffer,
        );
        if self.compact_norm {
            self.staged.up.encode(
                &hidden,
                hidden_scales.as_ref(),
                stream.as_ref(),
                Some(&xn),
                weights,
                output,
                batch_dim,
                command_buffer,
            );
        } else {
            self.staged.up.encode(
                &hidden,
                hidden_scales.as_ref(),
                &xn,
                None::<&<Metal as Backend>::ScratchBuffer>,
                weights,
                output,
                batch_dim,
                command_buffer,
            );
        }

        Ok(())
    }
}
