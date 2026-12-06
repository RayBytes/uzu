use uzu_engine_macros::uzu_test;

use super::ban_tokens;

#[uzu_test]
fn ban_tokens_clears_each_row() {
    // Two rows of a 40-token vocabulary, two u32 words a row; 99 is past the vocabulary.
    let mut bitmasks = vec![u32::MAX; 4];
    ban_tokens(&mut bitmasks, &[3, 33, 99], 40);
    for row in bitmasks.chunks_exact(2) {
        assert_eq!(row[0], !(1 << 3));
        assert_eq!(row[1], !(1 << 1));
    }
}
