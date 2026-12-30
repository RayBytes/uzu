//! Opt-in, fixed-token GPU comparison. No sampling or drafter in the timing loop.
//! The same accepted history and sibling rows are replayed in every build.
use std::{fs, io::Write, path::PathBuf, time::Instant};

use futures::executor::block_on;
use half::bf16;
use tokenizers::Tokenizer;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            BufferRef, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
            Context, gpu_types::trie::TrieNode,
        },
        metal::Metal,
    },
    encodable_block::batch_topology::BatchTopology,
    engine::Engine,
    tests::helpers::create_buffer_with_data,
};

/// `TEST_MODEL` must be a local checkpoint. If set, `TEST_VERIFY_LOGITS` must name
/// a new file. Each record contains u32 width, output rows, vocab, token ids,
/// then BF16 logits in physical batch order. Compare files with the same input.
#[uzu_test]
#[ignore]
fn replay_verify_windows() {
    let dir = PathBuf::from(std::env::var_os("TEST_MODEL").expect("set TEST_MODEL to a local directory"));
    assert!(dir.is_dir());
    let mut capture = std::env::var_os("TEST_VERIFY_LOGITS").map(|p| fs::File::create_new(p).unwrap());
    let repeats: usize = std::env::var("TEST_VERIFY_REPEATS").ok().map_or(6, |s| s.parse().unwrap());
    assert!((1..=100).contains(&repeats));
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let source = include_str!("logits_test.rs");
    let encoded = tokenizer.encode(source, true).unwrap();
    let tokens = encoded.get_ids();
    assert!(tokens.len() >= 1024);
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let context = &engine.context;
    let rt = tokio::runtime::Runtime::new().unwrap();
    let model = rt.block_on(engine.load_language_model(&dir)).unwrap();
    let mut state = model.decoder.create_empty_state(model.recommended_context_length(), context).unwrap();
    let pool = context.create_allocation_pool();
    let vocab = model.vocab_size as usize;
    let mut cursor = 0usize;
    // Short and long prefill, then the actual 5/8/16/32-row verification paths.
    let capacity = crate::backends::common::kernel::delta_net_tree_verify::tree_capacity::<Metal>();
    let requested: Option<u32> = std::env::var("TEST_VERIFY_WIDTH").ok().map(|v| v.parse().unwrap());
    assert!(requested.is_none_or(|w| [5, 8, 16, 32].contains(&w) && w <= capacity));
    let probe = std::env::var("TEST_VERIFY_COST").as_deref() == Ok("1");
    let blocks = std::env::var("TEST_VERIFY_PREFIX_BLOCKS").ok().map_or(1usize, |s| s.parse().unwrap());
    assert!((1..=16).contains(&blocks));
    let mut steps = vec![(72, 72, false)];
    steps.extend(std::iter::repeat_n((512, 512, false), blocks));
    let prefill_steps = steps.len();
    for r in 0..repeats {
        if probe {
            // Measure a larger dispatch separately from the cost of its additional active experts.
            let table = [
                (5, 3),
                (5, 5),
                (8, 3),
                (8, 5),
                (8, 6),
                (8, 7),
                (8, 8),
                (10, 8),
                (10, 10),
                (12, 8),
                (12, 12),
                (16, 8),
                (16, 12),
                (16, 16),
            ];
            for j in 0..table.len() {
                let index = (r / 2
                    + if r % 2 == 0 {
                        j
                    } else {
                        table.len() - j - 1
                    })
                    % table.len();
                let (width, live) = table[index];
                assert!(width <= capacity);
                steps.push((width, live, true));
            }
        } else {
            for width in [5, 8, 16, 32] {
                if width <= capacity && requested.is_none_or(|w| width == w) {
                    steps.push((width, width, true));
                }
            }
        }
    }
    for (step, (width, live, verify)) in steps.into_iter().enumerate() {
        let branch = verify && width != 32;
        let rows = if verify {
            width
        } else {
            8u32
        };
        let chunk: Vec<u32> = (0..width as usize)
            .map(|i| {
                if i < live as usize {
                    tokens[(cursor + i) % tokens.len()]
                } else {
                    0
                }
            })
            .collect();
        // A single odd-numbered sibling branching from each even spine node.
        let nodes: Vec<_> = (0..width)
            .map(|i| {
                if i >= live {
                    TrieNode {
                        trie_start: u32::MAX,
                        trie_end: 0,
                        parent: -1,
                        height: 0,
                    }
                } else {
                    TrieNode {
                        trie_start: i,
                        trie_end: if branch && i % 2 == 1 {
                            i
                        } else {
                            live - 1
                        },
                        parent: if branch && i > 0 {
                            ((i - 1) & !1) as i32
                        } else {
                            i as i32 - 1
                        },
                        height: if branch {
                            i.div_ceil(2)
                        } else {
                            i
                        },
                    }
                }
            })
            .collect();
        let topology = if verify {
            let gpu = create_buffer_with_data::<Metal, u32>(context, bytemuck::cast_slice(&nodes));
            BatchTopology::trie(gpu, width, false)
        } else {
            BatchTopology::flat(width)
        };
        let accepted: Vec<u32> = (0..live)
            .step_by(if branch {
                2
            } else {
                1
            })
            .take(if probe && verify {
                2
            } else {
                usize::MAX
            })
            .collect();
        let parents: Vec<_> = nodes.iter().map(|node| node.parent).collect();
        state.prepare(state.context_length(), width).unwrap();
        if model.decoder.has_ngram_embeddings() {
            model.decoder.prepare_ngram_rows(&mut state, &chunk, verify.then_some(&parents[..])).unwrap();
        }
        let mut cb = context.create_command_buffer(None, Some(pool.clone())).unwrap();
        let token_ids = cb.allocate_constant_from_slice(&chunk).unwrap();
        let now = Instant::now();
        let pass = model.decoder.begin(&token_ids, &topology, Some((width - rows..width).into()), &mut cb).unwrap();
        let out = model.decoder.finish(pass, &topology, &mut state, &mut cb).unwrap();
        state.encode_accept(&topology, &accepted, &mut cb).unwrap();
        let logits = out.logits.unwrap();
        let readback = capture.as_ref().map(|_| {
            let bytes = rows as usize * vocab * size_of::<bf16>();
            let mut readback = context.create_buffer_gpu(bytes).unwrap();
            cb.encode_copy((&logits).subrange(..bytes), &mut readback);
            readback
        });
        drop(token_ids);
        let done = block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        let wall = now.elapsed().as_secs_f64() * 1000.0;
        let gpu = done.gpu_execution_time().unwrap().as_secs_f64() * 1000.0;
        println!("window step={step} width={width} gpu_ms={gpu:.4} wall_ms={wall:.4} live={live}");
        if let (Some(f), Some(buffer)) = (&mut capture, readback) {
            let data = block_on(context.copyout::<bf16>(&buffer)).unwrap();
            assert!(data.iter().all(|x| x.is_finite()), "non-finite logits at step {step}");
            f.write_all(bytemuck::cast_slice(&[width, rows, vocab as u32])).unwrap();
            f.write_all(bytemuck::cast_slice(&chunk)).unwrap();
            f.write_all(bytemuck::cast_slice(&data)).unwrap();
        }
        if !probe || !verify || (step - prefill_steps) % 14 == 13 {
            cursor += if probe && verify {
                16
            } else {
                width as usize
            };
        }
    }
}

/// Exercise DSpine on a real target, on both sides of the sparse attention
/// threshold. Snapshot only committed rows, not the disposable suffix.
#[uzu_test]
#[ignore]
fn dspine2_preserves_committed_target() {
    use crate::{
        encodable_block::{
            mixer::attention::AttentionState, prefix::PrefixCopy, sampling::SamplingMethod,
            transformer::TransformerState,
        },
        speculators::dspine2::{DSpine2, History},
    };

    fn snapshot(
        c: &mut PrefixCopy<'_, Metal>,
        state: &mut TransformerState<Metal>,
        history: &mut History<Metal>,
    ) {
        assert!(c.visit(state, None, None));
        c.buffer(&mut history.rows);
        for i in [23, 27, 31, 35, 39] {
            let layer = state.spine_mixer::<AttentionState<Metal>>(i);
            let n = c.len();
            assert_eq!(layer.cache().prefix_len(), n);
            let kv = &mut layer.kv;
            assert!(n.is_multiple_of(kv.layout.key_alignment));
            let codes = kv.layout.code_bytes(n);
            let scales = kv.layout.scale_bytes(n);
            c.rows(kv.k_codes.as_mut(), codes);
            c.rows(kv.v_codes.as_mut(), codes);
            c.rows(kv.k_scales.as_mut(), scales);
            c.rows(kv.v_scales.as_mut(), scales);
            let indexer = layer.indexer.as_mut().unwrap();
            c.rows(&mut indexer.block_codes, n as usize / 4 * 128);
            c.rows(&mut indexer.block_scales, n as usize / 4 * size_of::<bf16>());
            if n > 2048 {
                assert!(indexer.draft_blocks.is_some());
            }
        }
    }

    let dir = PathBuf::from(std::env::var_os("TEST_MODEL").expect("set TEST_MODEL"));
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let source = tokenizer.encode(include_str!("logits_test.rs"), true).unwrap();
    let mut seq = source.get_ids().iter().copied().cycle();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let ctx = &engine.context;
    let rt = tokio::runtime::Runtime::new().unwrap();
    let model = rt.block_on(engine.load_language_model(&dir)).unwrap();
    let spine = model.spine.as_ref().expect("set UZU_DSPINE2");
    let mut request = model.create_empty_state(Some(8192), 7357).unwrap();
    let pool = ctx.create_allocation_pool();
    let commands = || ctx.create_command_buffer(None, Some(pool.clone())).unwrap();
    let state = &mut request.transformer_state;
    let history = request.spine.as_mut().unwrap();
    let sampling = SamplingMethod::Stochastic {
        temperature: Some(1.),
        top_k: Some(20),
        top_p: Some(0.95),
        min_p: None,
        repetition_penalty: None,
        suffix_repetition_length: None,
    };
    let mut prefix = Vec::new();
    for block in 1..=6 {
        let tokens = seq.by_ref().take(512).collect::<Vec<_>>();
        prefix.extend(tokens.iter().copied().map(u64::from));
        let batch = BatchTopology::flat(512);
        state.prepare(state.context_length(), 512).unwrap();
        model.decoder.prepare_ngram_rows(state, &tokens, None).unwrap();
        let mut cb = commands();
        let ids = cb.allocate_constant_from_slice(&tokens).unwrap();
        let pass = model.decoder.begin(&ids, &batch, Some((511..512).into()), &mut cb).unwrap();
        let out = model.decoder.finish(pass, &batch, state, &mut cb).unwrap();
        let rows = (0..512).collect::<Vec<_>>();
        state.encode_accept(&batch, &rows, &mut cb).unwrap();
        history.accept(&out.hidden_features[..7], &rows, &mut cb).unwrap();
        drop(ids);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        if !matches!(block, 1 | 5 | 6) {
            continue;
        }
        let pos = state.context_length();
        let hidden = out.final_hidden.as_ref().unwrap();
        let next = seq.clone().next().unwrap();
        let root = create_buffer_with_data::<Metal, _>(ctx, &[next]);
        let mut size = PrefixCopy::measure(&prefix);
        snapshot(&mut size, state, history);
        let mut buf = ctx.create_buffer_gpu(size.bytes()).unwrap();
        let mut cb = commands();
        cb.encode_fill(&mut buf, 0);
        snapshot(&mut PrefixCopy::save(&prefix, &mut buf, &mut cb), state, history);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        let before = block_on(ctx.copyout::<u8>(&buf)).unwrap();
        for method in [&sampling, &SamplingMethod::Greedy] {
            let mut cb = commands();
            let proposal = spine
                .propose(state, history, hidden, &root, model.decoder.embedding(), method, &request.prng, &mut cb)
                .unwrap();
            snapshot(&mut PrefixCopy::save(&prefix, &mut buf, &mut cb), state, history);
            block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
            let after = block_on(ctx.copyout::<u8>(&buf)).unwrap();
            assert_eq!(state.context_length(), pos);
            assert_eq!(before.len(), after.len());
            assert_eq!(before.iter().zip(&after).position(|(a, b)| a != b), None, "prefix {pos}");
            let ids = block_on(ctx.copyout::<u32>(&proposal.token_ids)).unwrap();
            let nodes = block_on(ctx.copyout::<TrieNode>(proposal.topology.nodes().unwrap())).unwrap();
            assert_eq!(ids[0], next);
            assert_eq!(ids.len(), nodes.len());
            let seeds = proposal.seeds.as_ref().map(|s| block_on(ctx.copyout::<u64>(s)).unwrap());
            assert_eq!(seeds.is_some(), matches!(method, SamplingMethod::Stochastic { .. }));
            for (i, node) in nodes.iter().enumerate().take_while(|(_, n)| n.trie_start != u32::MAX) {
                assert!((ids[i] as usize) < model.vocab_size);
                if let Some(seeds) = &seeds {
                    assert_eq!(seeds[i], request.prng.derive(u64::from(pos + node.height)));
                }
            }
        }
        println!("DSpine2 preserved {} committed bytes at {pos}", before.len());
    }
}

/// Compare the next actual draft, not just a cache position counter. The
/// control appends every feature via ordinary (non-prefill) acceptance.
#[uzu_test]
#[ignore]
fn replay_draft_window() {
    use crate::backends::common::Buffer;
    assert_eq!(std::env::var("UZU_DRAFT_TAIL").as_deref(), Ok("1"));
    let dir = PathBuf::from(std::env::var_os("TEST_MODEL").expect("set TEST_MODEL to a local Qwen4 checkpoint"));
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let context = &engine.context;
    let rt = tokio::runtime::Runtime::new().unwrap();
    let model = rt.block_on(engine.load_language_model(&dir)).unwrap();
    let pool = context.create_allocation_pool();
    const DIM: usize = 2048;
    const BYTES: usize = DIM * size_of::<bf16>();
    // Adjacent layers and tokens read different pseudo-random feature rows.
    let mut seed = 187u32;
    let data: Vec<_> = (0..(8192 + 5) * DIM)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            bf16::from_f32((seed as i32 as f32) * (1.0 / 2147483648.0))
        })
        .collect();
    let source = create_buffer_with_data::<Metal, bf16>(context, &data);
    let root = create_buffer_with_data::<Metal, u32>(context, &[232u32]);
    let primary = model.speculator.as_ref().expect("a draft model is required");
    for (i, spec) in std::iter::once(primary).chain(model.terminal.iter()).enumerate() {
        for chunks in [&[3049u32][..], &[65, 2107, 1232], &[2111, 4096], &[1024, 2048], &[3072, 2047]] {
            let end: u32 = chunks.iter().sum();
            let run = |prefill| {
                let mut state = spec.empty_state(8192).unwrap();
                let mut start = 0;
                for &count in chunks {
                    let mut cb = context.create_command_buffer(None, Some(pool.clone())).unwrap();
                    let len = count as usize * BYTES;
                    let features = (0..5)
                        .map(|layer| {
                            let from = (start + layer) * BYTES;
                            let mut buf = cb.allocate_scratch(len).unwrap();
                            cb.encode_copy((&source).subrange(from..from + len), &mut buf);
                            buf
                        })
                        .collect::<Vec<_>>();
                    let rows: Vec<_> = (0..count).collect();
                    spec.encode_accept(&mut state, &features, &rows, prefill, &mut cb).unwrap();
                    block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
                    start += count as usize;
                    assert_eq!(state.context_length(), start as u32);
                }
                let mut cb = context.create_command_buffer(None, Some(pool.clone())).unwrap();
                let draft = spec
                    .encode_draft(
                        &mut state,
                        &root,
                        model.decoder.embedding(),
                        &spec.make_shape(None).unwrap(),
                        &mut cb,
                    )
                    .unwrap();
                let hidden = draft.test_hidden();
                let mut out = context.create_buffer_gpu(hidden.size()).unwrap();
                cb.encode_copy(hidden, &mut out);
                block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
                block_on(context.copyout::<bf16>(&out)).unwrap()
            };
            let reference = run(None);
            let trimmed = run(Some(end));
            assert_eq!(reference.len(), trimmed.len());
            assert!(!reference.is_empty());
            let mut worst = 0.0f64;
            for (a, b) in reference.chunks_exact(DIM).zip(trimmed.chunks_exact(DIM)) {
                let mut diff = 0.0f64;
                let mut norm = 0.0f64;
                for (x, y) in a.iter().zip(b) {
                    diff += (x.to_f64() - y.to_f64()).powi(2);
                    norm += x.to_f64().powi(2);
                }
                assert!(norm > 0.0 && norm.is_finite() && diff.is_finite());
                worst = worst.max((diff / norm).sqrt());
            }
            println!("DRAFT_WINDOW draft={i} chunks={chunks:?} worst_relative_l2={worst:.6}");
            assert!(worst < 0.02);
        }
    }
}
