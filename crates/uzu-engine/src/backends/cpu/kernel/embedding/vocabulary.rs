use half::bf16;
use uzu_engine_macros::kernel;

use crate::data_type::DataTypeRepr;

#[kernel(GatherDraftFeatures)]
pub fn gather_draft_features(
    a: *const u32,
    b: *const u32,
    c: *const u32,
    d: *const u32,
    e: *const u32,
    rows: *const u32,
    output: *mut u32,
    blocks: u32,
    packed_rows: u32,
) {
    let words = blocks as usize * 4;
    let layers = [a, b, c, d, e];
    for dst in 0..packed_rows as usize {
        unsafe {
            let src = *rows.add(dst / 5) as usize;
            std::ptr::copy_nonoverlapping(layers[dst % 5].add(src * words), output.add(dst * words), words);
        }
    }
}

#[kernel(MapTokenIds)]
pub fn map_token_ids(
    ids: *const u32,
    mapping: *const u32,
    output: *mut u32,
    count: u32,
    vocab_size: u32,
) {
    for i in 0..count as usize {
        unsafe {
            let id = *ids.add(i);
            *output.add(i) = if id < vocab_size {
                *mapping.add(id as usize)
            } else {
                id
            };
        }
    }
}

#[kernel(GatherVocabularyLogits)]
#[variants(T, f32, bf16)]
pub fn gather_vocabulary_logits<T: DataTypeRepr>(
    packed: *const T,
    row_positions: *const u32,
    output: *mut T,
    vocab_size: u32,
    columns: u32,
    batch_size: u32,
) {
    for batch in 0..batch_size as usize {
        for token in 0..columns as usize {
            unsafe {
                let row = *row_positions.add(token) as usize;
                *output.add(batch * columns as usize + token) = *packed.add(batch * vocab_size as usize + row);
            }
        }
    }
}
