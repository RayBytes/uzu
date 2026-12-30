use std::{io, path::Path, sync::Arc};

use derive_more::Debug;
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::{
    backends::common::{Backend, Context, DeviceCapabilities, Kernels, kernel::ContextRingUpdateKernel},
    config::{model::language_model::LanguageModelConfig, rope::AnyRoPEConfig, vision::VisionConfig},
    data_type::DataType,
    encodable_block::{
        decoder::{Decoder, DecoderError},
        sampling::{Sampling, SamplingMethod},
        vision::model::{VisionLoadError, VisionModel},
    },
    engine::Engine,
    safetensors::{ParameterLoader, ParameterLoaderError},
    speculators::{
        dflash_tfm::{DFlashSpeculatorLoadError, DFlashTfmSpeculator},
        dspine2::{self, DSpine2},
    },
    utils::file,
};
pub use crate::{config::model::generation::GenerationConfig, utils::strict_serde::Unsupported};

pub mod grammar;
pub mod state;
pub mod stream;

pub struct LanguageModel<B: Backend> {
    engine: Arc<Engine<B>>,
    decoder: Decoder<B>,
    speculator: Option<DFlashTfmSpeculator<B>>,
    spine: Option<Box<<B::Kernels as Kernels>::DSpine2>>,
    terminal: Option<DFlashTfmSpeculator<B>>,
    sampling: Sampling<B>,
    context_ring_update: <B::Kernels as Kernels>::ContextRingUpdateKernel,
    generation_config: GenerationConfig,
    tokenizer: Arc<Tokenizer>,
    vision_model: Option<VisionModel<B>>,
    vocab_size: usize,
}

#[derive(Debug, Error)]
pub enum EngineLoadLanguageModelError<B: Backend> {
    #[error("UZU_TERMINAL_MODEL requires two local drafts sharing one target file, native shapes and secondary Weaver")]
    InvalidTerminalModel,
    #[error("I/O error: {0}")]
    IO(#[from] io::Error),
    #[error("Serde error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("ParameterLoader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Decoder error: {0}")]
    Decoder(#[from] DecoderError<B>),
    #[error("Speculator error: {0}")]
    Speculator(#[from] DFlashSpeculatorLoadError<B>),
    #[error("Tokenizer error: {0}")]
    Tokenizer(#[from] tokenizers::Error),
    #[error("Image prefill does not support decoders with per-layer embeddings")]
    UnsupportedVisionPerLayerEmbedding,
    #[error("Image prefill needs multimodal RoPE in every decoder layer with RoPE")]
    UnsupportedVisionRoPE,
    #[error("Vision error: {0}")]
    Vision(#[from] VisionLoadError<B>),
}

impl<B: Backend> Engine<B> {
    pub async fn load_language_model(
        self: &Arc<Self>,
        model_path: &Path,
    ) -> Result<LanguageModel<B>, EngineLoadLanguageModelError<B>> {
        let config: LanguageModelConfig = serde_json::from_slice(&file::read(model_path.join("config.json")).await?)?;
        if config.vision_config.is_some() && config.decoder_config.ple_model_config.is_some() {
            return Err(EngineLoadLanguageModelError::UnsupportedVisionPerLayerEmbedding);
        }

        let has_plain_rope = config.decoder_config.transformer_config.layer_configs.iter().any(|layer| {
            layer.rope_config.as_ref().is_some_and(|rope| !matches!(rope, AnyRoPEConfig::MultimodalRoPEConfig(_)))
        });
        if config.vision_config.is_some() && has_plain_rope {
            return Err(EngineLoadLanguageModelError::UnsupportedVisionRoPE);
        }

        let weight_loader = ParameterLoader::new(model_path.join("model.safetensors"), &*self.context).await?;

        let spine_dir = std::env::var_os("UZU_DSPINE2");
        if spine_dir.is_some() {
            use crate::config::token_mixer::AnyTokenMixerConfig as Mixer;
            let t = &config.decoder_config.transformer_config;
            if B::NAME != "metal"
                || config.decoder_config.vocab_size != 248320
                || t.model_dim != 2048
                || t.layer_order.is_some()
                || t.layer_configs.len() != 40
                || !t.layer_configs.iter().enumerate().all(|(i, layer)| {
                    layer.kv_source_layer_index.is_none()
                        && match &layer.mixer.body_config {
                            Mixer::SparseAttentionConfig(q) if i % 4 == 3 => {
                                let a = &q.attention_config;
                                (a.num_groups, a.head_dim, a.num_heads) == (2, 256, 16)
                                    && a.sliding_window_size.is_none()
                                    && (q.indexer_config.num_heads, q.indexer_config.head_dim) == (4, 128)
                                    && q.indexer_config.compression_ratio == 4
                                    && q.indexer_config.token_budget == 2048
                            },
                            Mixer::DeltaNetConfig(g) if i % 4 != 3 => {
                                (g.num_heads, g.num_groups, g.head_dim, g.value_head_dim) == (32, 16, 128, 128)
                            },
                            _ => false,
                        }
                })
            {
                return Err(DFlashSpeculatorLoadError::DSpine2("requires Qwen4-35B-A3B on Metal".into()).into());
            }
        }
        let speculator_path = model_path.join("speculator");
        let alongside_spine = std::env::var("UZU_SPINE_INCO").as_deref() == Ok("1");
        let speculator_path = ((spine_dir.is_none() || alongside_spine) && file::exists(&speculator_path).await)
            .then_some(speculator_path);
        let resolved_speculator = match speculator_path.as_deref() {
            Some(speculator_path) => DFlashTfmSpeculator::<B>::resolve(speculator_path, &*self.context).await?,
            None => None,
        };

        if spine_dir.is_some() && alongside_spine {
            let main = resolved_speculator.as_ref().ok_or(EngineLoadLanguageModelError::InvalidTerminalModel)?;
            let capture = main.hidden_feature_capture();
            if capture.layer_indices != [19, 23, 27, 31, 35]
                || !matches!(capture.reduction, crate::config::dflash::TargetHiddenReduction::NextLayerMix)
            {
                return Err(EngineLoadLanguageModelError::InvalidTerminalModel);
            }
        }
        let tokenizer = Arc::new(Tokenizer::from_bytes(file::read(model_path.join("tokenizer.json")).await?)?);

        let data_type = DataType::BF16;

        let terminal = if let Some(path) = std::env::var_os("UZU_TERMINAL_MODEL") {
            let path = Path::new(&path);
            if resolved_speculator.is_none()
                || spine_dir.is_some()
                || std::env::var_os("UZU_TFM_SHAPE").is_some()
                || path.join("model.safetensors").canonicalize()?
                    != model_path.join("model.safetensors").canonicalize()?
            {
                return Err(EngineLoadLanguageModelError::InvalidTerminalModel);
            }
            let mut alt = DFlashTfmSpeculator::<B>::resolve(&path.join("speculator"), &*self.context)
                .await?
                .ok_or(EngineLoadLanguageModelError::InvalidTerminalModel)?;
            if !alt.enable_terminal(config.decoder_config.vocab_size) {
                return Err(EngineLoadLanguageModelError::InvalidTerminalModel);
            }
            if let Some(main) = &resolved_speculator
                && main.hidden_feature_capture().layer_indices.len() != alt.hidden_feature_capture().layer_indices.len()
            {
                return Err(EngineLoadLanguageModelError::InvalidTerminalModel);
            }
            Some(alt)
        } else {
            None
        };
        let mut decoder = Decoder::new(
            data_type,
            &config.decoder_config,
            resolved_speculator
                .iter()
                .chain(terminal.iter())
                .map(|spec| spec.max_budget::<B>())
                .chain(
                    spine_dir
                        .as_ref()
                        .map(|_| crate::backends::common::kernel::delta_net_tree_verify::tree_capacity::<B>()),
                )
                .max(),
            spine_dir
                .as_ref()
                .map(|_| dspine2::capture())
                .or_else(|| resolved_speculator.as_ref().map(|spec| spec.hidden_feature_capture())),
            &weight_loader.tree().subtree("decoder"),
            self.context.as_ref(),
        )
        .await?;

        assert!(
            (resolved_speculator.is_none() && spine_dir.is_none()) || decoder.speculation_supported(),
            "attempted to load speculator for a model that doesn't support one"
        );

        let terminal = if let Some(alt) = terminal {
            decoder
                .transformer_mut()
                .add_terminal_schedule(&config.decoder_config.transformer_config, alt.hidden_feature_capture())
                .map_err(DecoderError::from)?;
            Some(DFlashTfmSpeculator::load(alt, decoder.embedding(), self.context.clone()).await?)
        } else {
            None
        };
        let speculator = match resolved_speculator {
            Some(resolved) => {
                Some(DFlashTfmSpeculator::load(resolved, decoder.embedding(), self.context.clone()).await?)
            },
            None => None,
        };

        let spine = match spine_dir {
            Some(dir) => Some(Box::new(
                <B::Kernels as Kernels>::DSpine2::load(Path::new(&dir), decoder.embedding(), &self.context).await?,
            )),
            None => None,
        };
        let sampling = Sampling::new(config.decoder_config.vocab_size, data_type);

        let context_ring_update = <B::Kernels as Kernels>::ContextRingUpdateKernel::new(&self.context)
            .map_err(EngineLoadLanguageModelError::Backend)?;

        let vision_model = if let Some(vision_config) = config.vision_config {
            Some(
                VisionModel::new(
                    data_type,
                    vision_config,
                    &weight_loader.tree().subtree("vision_encoder"),
                    decoder.embedding().model_dim(),
                    self.context.as_ref(),
                )
                .await?,
            )
        } else {
            None
        };

        weight_loader.assert_all_tensors_read()?;

        let generation_config = config.generation_config;
        let vocab_size = config.decoder_config.vocab_size as usize;

        Ok(LanguageModel {
            engine: self.clone(),
            decoder,
            speculator,
            spine,
            terminal,
            sampling,
            context_ring_update,
            generation_config,
            tokenizer,
            vision_model,
            vocab_size,
        })
    }
}

impl<B: Backend> LanguageModel<B> {
    fn drafting(&self) -> bool {
        self.spine.is_some() || self.speculator.is_some()
    }

    fn draft(
        &self,
        terminal: bool,
    ) -> Option<&DFlashTfmSpeculator<B>> {
        if terminal {
            self.terminal.as_ref()
        } else {
            self.speculator.as_ref()
        }
    }

    pub fn max_context_length(&self) -> Option<u32> {
        let decoder_limit = self.decoder.max_context_length();
        let speculator_limit =
            self.speculator.iter().chain(self.terminal.iter()).map(DFlashTfmSpeculator::max_context_length).min();
        match (decoder_limit, speculator_limit) {
            (Some(decoder_limit), Some(speculator_limit)) => Some(decoder_limit.min(speculator_limit)),
            (limit, None) | (None, limit) => limit,
        }
    }

    pub fn recommended_context_length(&self) -> Option<u32> {
        let max_context_length = self.max_context_length();

        // TODO: This is not the correct way to do it, there should be a real memory model
        if self.engine.context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS) {
            // We just assume that all mixers use sparse if it's available to make max context free until it's actually used
            // Currenlty true for all mixers in uzu:
            // - full attention uses sparse if it's available to make max context free until it's actually used
            // - sliding window attention is bound, usually well below the recommended max context size on non-sparse (but can be made to use sparse if we care about it enough)
            // - short conv/delta net are constant state size
            max_context_length
        } else if let Some(max_context_length) = max_context_length {
            // If sparse buffers aren't supported and model has finite maximum context length we assume that kv cache is expensive enough that we should probably clamp it to
            // something reasonable-ish for the platform. This is very primitive but works I guess...
            let platform_recommended_context_length = if cfg!(target_os = "ios") {
                8192
            } else {
                16384
            };

            Some(u32::min(max_context_length, platform_recommended_context_length))
        } else {
            // We just assume that unlimited context means constant state size on all mixers and is thus free
            None
        }
    }

    pub fn speculation_supported(&self) -> bool {
        self.decoder.speculation_supported()
    }

    pub fn default_sampling_method(&self) -> SamplingMethod {
        self.generation_config.default_sampling_method()
    }

    pub fn generation_config(&self) -> &GenerationConfig {
        &self.generation_config
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision_model.as_ref().map(|vision_model| &vision_model.config)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../../unit/engine/language_model/logits_test.rs"]
mod tests;

#[cfg(all(test, backend = "metal"))]
#[path = "../../../unit/engine/language_model/verify_windows.rs"]
mod verify_windows;
