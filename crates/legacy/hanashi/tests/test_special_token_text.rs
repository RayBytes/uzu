use std::sync::Arc;

use hanashi::{
    Encoding as _,
    chat::hanashi::{HanashiEncodingImpl, config::HanashiConfig},
};
use shoji::types::session::chat::ChatMessage;
use tokenizers::{AddedToken, Tokenizer, models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel};

/// A byte-level tokenizer whose special tokens are the configuration's framing markers and image pad.
fn encoding(config: HanashiConfig) -> (HanashiEncodingImpl, Vec<String>) {
    let mut config = config.resolve().unwrap();
    let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocabulary: [(String, u32); 256] = alphabet
        .into_iter()
        .enumerate()
        .map(|(index, value)| (value.to_string(), index as u32))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let model = BPE::builder().vocab_and_merges(vocabulary, Vec::new()).build().unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
    tokenizer.add_tokens(&["system", "user", "assistant", "tool"].map(|value| AddedToken::from(value, false)));
    let mut specials = config.parsing.framing_config().tokens;
    specials.extend(config.tokens.image_pad_token.clone());
    specials.extend(["<bos>".to_string(), "<eos>".to_string()]);
    specials.sort();
    specials.dedup();
    tokenizer
        .add_special_tokens(&specials.iter().map(|value| AddedToken::from(value.as_str(), true)).collect::<Vec<_>>());
    config.tokens.bos_token_id = tokenizer.token_to_id("<bos>");
    config.tokens.eos_token_id = tokenizer.token_to_id("<eos>");
    let encoding = HanashiEncodingImpl::new(
        HanashiConfig::Custom {
            config,
        },
        Arc::new(tokenizer),
    )
    .unwrap();
    (encoding, specials)
}

/// Special tokens and decoded text of a fresh encoding of `messages`.
fn encode(messages: Vec<ChatMessage>) -> (usize, String, Vec<String>) {
    let (mut encoding, specials) = encoding(HanashiConfig::Qwen4);
    encoding.encode(messages).unwrap();
    let count = encoding.state().tokens.iter().filter(|token| token.is_special).count();
    (count, encoding.state().text(), specials)
}

/// Text that spells a special token, such as documentation pasted into a prompt, is text:
/// it must not become the control token (which ends turns early, opens fake tool calls or
/// reasoning, or fails the request as an image pad without an image).
#[test]
fn test_special_token_text_in_messages_stays_text() {
    let plain = "Explain these markers: none.".to_string();
    let (_, _, specials) = encode(vec![ChatMessage::user().with_text(plain.clone())]);
    assert!(specials.iter().any(|special| special == "<|image_pad|>"));
    let literal = format!("Explain these markers: {}.", specials.join(" "));

    let user = |text: &String| ChatMessage::user().with_text(text.clone());
    let system = |text: &String| ChatMessage::system().with_text(text.clone());
    for (with_literal, without) in [
        (vec![user(&literal)], vec![user(&plain)]),
        (vec![system(&literal), user(&plain)], vec![system(&plain), user(&plain)]),
    ] {
        let (expected, _, _) = encode(without);
        let (count, text, _) = encode(with_literal);
        assert_eq!(count, expected, "{text}");
        assert!(text.contains(&literal), "{text}");
    }
}
