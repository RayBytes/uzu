mod read;

use std::sync::Arc;

use super::{ResidualEncodeError, ResidualNewError, ResidualStream, SublayerInput, capture_copy, encode_pre_norm};
use crate::{
    backends::common::{
        Backend, Buffer, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels,
        kernel::{
            GatedResidualExpandKernel, GatedResidualLowRankActivationKernel, GatedResidualMixKernel,
            GatedResidualUpdateKernel, GatedResidualWriteKernel, PoolingMeanKernel, matmul::MatmulA,
            gated_residual::{GatedResidualPendingWrite, GatedResidualReadKernel},
        },
    },
    config::residual::gated::GatedResidualConfig,
    data_type::DataType,
    encodable_block::{
        linear::{
            InputAccess, InputPreparationMode, InputRhtParameters, Linear, LinearBlockError, OutputBasis, OutputRows,
            OutputStack,
        },
        normalization::{Normalization, ShortcutMode},
    },
    safetensors::ParameterTree,
    utils::maybe_owned::MaybeOwned,
};

pub struct PendingGatedWrite<B: Backend> {
    gates: B::ScratchBuffer,
    update: B::ScratchBuffer,
    rows: u32,
    write: Arc<<B::Kernels as Kernels>::GatedResidualWriteKernel>,
}

impl<B: Backend> PendingGatedWrite<B> {
    pub(super) fn flush(self, stream: &mut B::ScratchBuffer, cb: &mut <B::CommandBuffer as CommandBuffer>::Encoding) {
        self.write.encode(stream, &self.gates, &self.update, self.rows, cb);
    }
}

pub struct FusedGatedConnection<B: Backend> {
    read: read::GatedResidualRead<B>,
    write: Arc<<B::Kernels as Kernels>::GatedResidualWriteKernel>,
    defer: bool,
}

impl<B: Backend> FusedGatedConnection<B> {
    pub(super) fn enabled(model_dim: u32, data_type: DataType, config: &GatedResidualConfig) -> bool {
        <B::Kernels as Kernels>::GatedResidualReadKernel::AVAILABLE
            && data_type == DataType::BF16
            && (model_dim, config.stream_count, config.low_rank_dim) == (2048, 4, 256)
            && matches!(std::env::var("UZU_FUSED_GATED").as_deref(), Ok("1" | "eager"))
    }

    pub(super) async fn new(
        model_dim: u32,
        config: &GatedResidualConfig,
        input_rht: Option<InputRhtParameters<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let read = read::GatedResidualRead::new(
            model_dim,
            config,
            input_rht,
            &parameter_tree.subtree("reader"),
            Some(&parameter_tree.subtree("injection")),
            context,
        ).await?;
        let write = <B::Kernels as Kernels>::GatedResidualWriteKernel::new(context, model_dim, config.stream_count)
            .map_err(ResidualNewError::Backend)?;
        Ok(Self {
            read,
            write: Arc::new(write),
            defer: std::env::var("UZU_FUSED_GATED").as_deref() != Ok("eager"),
        })
    }

    pub(super) fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: ResidualStream<B>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        input_capture: Option<&mut Option<B::ScratchBuffer>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        body: impl FnOnce(SublayerInput<B>, &mut <B::CommandBuffer as CommandBuffer>::Encoding) -> Result<B::ScratchBuffer, E>,
    ) -> Result<ResidualStream<B>, E> {
        let (mut stream, pending) = match stream {
            ResidualStream::Single(buf) => (buf, None),
            ResidualStream::Gated { stream, pending } => (stream, pending),
            _ => unreachable!("gated connection with a block attention stream"),
        };
        let previous = pending.as_ref().map(|p| GatedResidualPendingWrite {
            write_gates: &p.gates,
            update: &p.update,
        });
        let (mixed, logits) = self.read.encode(&mut stream, previous, row_count, command_buffer)?;
        drop(pending);
        // Inco captures pre-norm mixer inputs; Weaver consumes post-update means.
        if let Some(slot) = input_capture {
            if self.read.rotates_output() {
                return Err(ResidualEncodeError::UnsupportedInputCapture("A gated residual with a rotated mix").into());
            }
            *slot = Some(capture_copy(&mixed, command_buffer)?);
        }
        let input = encode_pre_norm(pre_norm, MaybeOwned::Owned(mixed), row_count, command_buffer)?;
        let update = body(SublayerInput::Single(input), command_buffer)?;
        let write = PendingGatedWrite {
            gates: logits.expect("connection includes injection weights"),
            update,
            rows: row_count,
            write: self.write.clone(),
        };
        if !self.defer {
            write.flush(&mut stream, command_buffer);
            return Ok(ResidualStream::Single(stream));
        }
        Ok(ResidualStream::Gated { stream, pending: Some(write) })
    }
}

struct GatedStreamReader<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    low_rank_dim: u32,
    norm: Normalization<B>,
    down_projection: OutputStack<B>,
    up_projection: Box<dyn Linear<B>>,
    low_rank_activation: <B::Kernels as Kernels>::GatedResidualLowRankActivationKernel,
    mix: <B::Kernels as Kernels>::GatedResidualMixKernel,
    rht_signs: Option<Arc<B::GlobalGpuBuffer>>,
}

impl<B: Backend> GatedStreamReader<B> {
    async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedResidualConfig,
        input_rht: Option<InputRhtParameters<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        if data_type != DataType::BF16 {
            return Err(ResidualNewError::UnsupportedDataType {
                residual: "Gated residual",
                data_type,
            });
        }
        let stream_dim = config.stream_count * model_dim;
        let norm = Normalization::new_mixture(
            Some(config.stream_count),
            model_dim,
            data_type,
            data_type,
            None,
            ShortcutMode::None,
            &config.norm_config,
            &parameter_tree.subtree("norm"),
            context,
        )
        .await?;
        let down_tree = parameter_tree.subtree("down_projection").subtree("weights");
        let (down_projection, _) = OutputStack::load(
            stream_dim,
            config.low_rank_dim,
            data_type,
            data_type,
            data_type,
            down_tree.metadata("spec").map_err(LinearBlockError::from)?,
            &down_tree,
            None,
            InputPreparationMode::InLinear,
            InputAccess::Preserve,
            OutputBasis::Original,
            context,
        )
        .await?;
        let up_projection = <dyn Linear<B>>::new(
            config.low_rank_dim,
            stream_dim,
            data_type,
            false,
            &parameter_tree.subtree("up_projection"),
            context,
        )
        .await?;

        let (hadamard_size, rht_signs) = input_rht.map(|rht| (rht.hadamard_size, rht.signs)).unzip();
        Ok(Self {
            model_dim,
            stream_count: config.stream_count,
            low_rank_dim: config.low_rank_dim,
            norm,
            down_projection,
            up_projection,
            low_rank_activation: <B::Kernels as Kernels>::GatedResidualLowRankActivationKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
            mix: <B::Kernels as Kernels>::GatedResidualMixKernel::new(context, data_type, hadamard_size.unwrap_or(0))
                .map_err(ResidualNewError::Backend)?,
            rht_signs,
        })
    }

    /// Returns the normalized streams (`[row_count, stream_count, model_dim]`) and their mix (`[row_count, model_dim]`).
    fn encode(
        &self,
        stream: impl BufferRef<Backend = B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer), ResidualEncodeError<B>> {
        let normalized = self
            .norm
            .encode(
                stream,
                row_offset * self.stream_count,
                row_count * self.stream_count,
                None::<&mut B::ScratchBuffer>,
                command_buffer,
            )
            .map_err(ResidualEncodeError::Backend)?;

        let mut low_rank = self.down_projection.encode_input(
            MatmulA::full_precision(&normalized),
            row_count,
            OutputRows::<&B::ScratchBuffer>::Prefix(self.low_rank_dim),
            command_buffer,
        )?;

        self.low_rank_activation.encode(
            &mut low_rank,
            self.stream_count,
            row_count * self.low_rank_dim,
            command_buffer,
        );
        let mix_logits = self.up_projection.encode(low_rank, row_count, command_buffer)?;

        let mut mixed = command_buffer
            .allocate_scratch(normalized.size() / self.stream_count as usize)
            .map_err(ResidualEncodeError::Backend)?;
        self.mix.encode(
            &normalized,
            &mix_logits,
            self.rht_signs.as_deref(),
            &mut mixed,
            self.model_dim,
            self.stream_count,
            row_count * self.model_dim,
            command_buffer,
        );

        Ok((normalized, mixed))
    }
}

pub struct GatedResidualConnection<B: Backend> {
    reader: GatedStreamReader<B>,
    injection: Box<dyn Linear<B>>,
    update: <B::Kernels as Kernels>::GatedResidualUpdateKernel,
}

impl<B: Backend> GatedResidualConnection<B> {
    pub(super) async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedResidualConfig,
        input_rht: Option<InputRhtParameters<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let reader =
            GatedStreamReader::new(model_dim, data_type, config, input_rht, &parameter_tree.subtree("reader"), context)
                .await?;
        let injection = <dyn Linear<B>>::new(
            config.stream_count * model_dim,
            config.stream_count,
            data_type,
            false,
            &parameter_tree.subtree("injection"),
            context,
        )
        .await?;
        let update = <B::Kernels as Kernels>::GatedResidualUpdateKernel::new(context, data_type)
            .map_err(ResidualNewError::Backend)?;

        Ok(Self {
            reader,
            injection,
            update,
        })
    }

    pub(super) fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: B::ScratchBuffer,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        input_capture: Option<&mut Option<B::ScratchBuffer>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        sublayer_body: impl FnOnce(
            SublayerInput<B>,
            &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        ) -> Result<B::ScratchBuffer, E>,
    ) -> Result<B::ScratchBuffer, E> {
        let (normalized, mixed) = self.reader.encode(&stream, 0, row_count, command_buffer)?;
        if let Some(slot) = input_capture {
            // A mix that the reader rotates for its sublayer's quantized input is not in the stream's basis.
            if self.reader.rht_signs.is_some() {
                return Err(ResidualEncodeError::UnsupportedInputCapture("A gated residual with a rotated mix").into());
            }
            *slot = Some(capture_copy(&mixed, command_buffer)?);
        }
        let injection_logits =
            self.injection.encode(normalized, row_count, command_buffer).map_err(ResidualEncodeError::LinearEncode)?;

        let input = encode_pre_norm(pre_norm, MaybeOwned::Owned(mixed), row_count, command_buffer)?;
        let update = sublayer_body(SublayerInput::Single(input), command_buffer)?;

        let mut output = command_buffer.allocate_scratch(stream.size()).map_err(ResidualEncodeError::Backend)?;
        let model_dim = self.reader.model_dim;
        let stream_count = self.reader.stream_count;
        self.update.encode(
            &stream,
            &injection_logits,
            &update,
            &mut output,
            model_dim,
            stream_count,
            row_count * stream_count * model_dim,
            command_buffer,
        );
        Ok(output)
    }
}

pub struct GatedResidualHead<B: Backend> {
    reader: GatedStreamReader<B>,
    expand: <B::Kernels as Kernels>::GatedResidualExpandKernel,
    mean_pool: <B::Kernels as Kernels>::PoolingMeanKernel,
}

impl<B: Backend> GatedResidualHead<B> {
    pub(super) async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedResidualConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        Ok(Self {
            reader: GatedStreamReader::new(
                model_dim,
                data_type,
                config,
                None,
                &parameter_tree.subtree("reader"),
                context,
            )
            .await?,
            expand: <B::Kernels as Kernels>::GatedResidualExpandKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
            mean_pool: <B::Kernels as Kernels>::PoolingMeanKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
        })
    }

    pub(super) fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<ResidualStream<B>, B::Error> {
        let model_dim = self.reader.model_dim;
        let stream_count = self.reader.stream_count;
        let mut stream = command_buffer.allocate_scratch(embeddings.size() * stream_count as usize)?;
        self.expand.encode(
            &embeddings,
            &mut stream,
            model_dim,
            stream_count,
            row_count * stream_count * model_dim,
            command_buffer,
        );
        Ok(ResidualStream::Single(stream))
    }

    /// Averages the parallel residual paths for each token.
    pub(super) fn average_residuals(
        &self,
        residuals: &B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let stream_count = self.reader.stream_count;
        let mut features = command_buffer.allocate_scratch(residuals.size() / stream_count as usize)?;
        self.mean_pool.encode(residuals, &mut features, stream_count, self.reader.model_dim, row_count, command_buffer);
        Ok(features)
    }

    pub(super) fn readout(
        &self,
        stream: &ResidualStream<B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
        let stream = stream.as_single().unwrap();
        let (_, mixed) = self.reader.encode(stream, row_offset, row_count, command_buffer)?;
        Ok(mixed)
    }
}
