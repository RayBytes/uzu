#include "../common/dsl.h"

// A Qwen4 draft projects five layer captures concatenated in token order.
// Copy whole vectors. No intermediate stack or conversion of the BF16 bits.
PUBLIC KERNEL(GatherDraftFeatures)(
    const device uint* a,
    const device uint* b,
    const device uint* c,
    const device uint* d,
    const device uint* e,
    const device uint* rows,
    device uint* output,
    constant uint& blocks,
    constant uint& packed_rows,
    uint col AXIS(blocks, 128),
    uint dst AXIS(packed_rows, 1)
) {
  const uint layer = dst % 5;
  const device uint* src = layer == 0 ? a : layer == 1 ? b : layer == 2 ? c : layer == 3 ? d : e;
  reinterpret_cast<device uint4*>(output)[dst * blocks + col] =
      reinterpret_cast<const device uint4*>(src)[rows[dst / 5] * blocks + col];
}

PUBLIC KERNEL(MapTokenIds)(
    const device uint* ids,
    const device uint* mapping,
    device uint* output,
    constant uint& count,
    constant uint& vocab_size,
    uint i AXIS(count, 256)
) {
  const uint id = ids[i];
  output[i] = id < vocab_size ? mapping[id] : id;
}

template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(GatherVocabularyLogits)(
    const device T* packed,
    const device uint* row_positions,
    device T* output,
    constant uint& vocab_size,
    constant uint& columns,
    constant uint& batch_size,
    uint token AXIS(columns, 256),
    uint batch AXIS(batch_size, 1)
) {
  output[batch * columns + token] = packed[batch * vocab_size + row_positions[token]];
}
