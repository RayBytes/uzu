//! Run with the dual-draft checkpoint, on Metal. Includes a real speculative
//! suffix and enough context to wrap the draft rings and exercise sparse QSA.
use std::path::PathBuf;

use futures::executor::block_on;
use tokenizers::Tokenizer;
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context},
        metal::Metal,
    },
    engine::{Engine, language_model::stream::LanguageModelInput},
};

#[uzu_test]
#[ignore]
fn replay_prompt_rollback() {
    assert_eq!(std::env::var("UZU_PREFIX_CHECKPOINT").as_deref(), Ok("1"));
    let dir = PathBuf::from(std::env::var_os("TEST_MODEL").expect("set TEST_MODEL to a local dual-draft model"));
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let encoded = tokenizer.encode(include_str!("logits_test.rs"), true).unwrap();
    let mut ids: Vec<u64> = encoded.get_ids().iter().copied().map(u64::from).cycle().take(9471).collect();
    let engine = block_on(Engine::<Metal>::new()).unwrap();
    let context = &engine.context;
    let rt = tokio::runtime::Runtime::new().unwrap();
    let model = rt.block_on(engine.load_language_model(&dir)).unwrap();
    let mut state = model.create_empty_state(Some(12288), 97).unwrap();
    assert_eq!(state.rewind_prefix(&ids), None);
    let pool = context.create_allocation_pool();

    let mut start = 0;
    for steps in [13, 2, 9] {
        let input = [LanguageModelInput::Tokens(&ids[start..])];
        let mut stream = model.stream(&input, &mut state, model.default_stream_options()).unwrap();
        for _ in 0..steps {
            assert!(rt.block_on(stream.generate()).unwrap().is_some());
        }
        rt.block_on(stream.close()).unwrap();
        drop(stream);
        assert!(state.tokens().starts_with(&ids));
        assert_eq!(state.tokens().len(), ids.len() + steps);

        let saved = state.prefix.as_ref().unwrap();
        let n = saved.position;
        let before = block_on(context.copyout::<u8>(&saved.data)).unwrap();
        println!("CHECKPOINT position={n} bytes={} generated={steps}", before.len());
        assert_eq!(n, 9344);
        assert_eq!(state.rewind_prefix(&ids[..n]), None);
        ids[n - 1] ^= 1;
        assert_eq!(state.rewind_prefix(&ids), None);
        ids[n - 1] ^= 1;
        assert_eq!(state.tokens().len(), ids.len() + steps);
        ids[n] ^= 1;
        assert_eq!(state.rewind_prefix(&ids), Some(n));
        assert_eq!(state.tokens(), &ids[..n]);

        // Read back all mutable state, not just the reported cached length.
        // A successful save also checks every layer's CPU position.
        let mut cb = context.create_command_buffer(None, Some(pool.clone())).unwrap();
        state.restore_prefix(&mut cb);
        state.prefix.as_mut().unwrap().position = 0;
        state.save_prefix(&mut cb);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        let saved = state.prefix.as_ref().unwrap();
        assert_eq!(saved.position, n);
        let after = block_on(context.copyout::<u8>(&saved.data)).unwrap();
        assert_eq!(before.len(), after.len());
        assert_eq!(before.iter().zip(&after).position(|(x, y)| x != y), None);
        start = n;
    }
}
