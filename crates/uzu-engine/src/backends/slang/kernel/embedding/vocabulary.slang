import definitions;

[[Public]] [[Kernel]] func GatherDraftFeatures(
  StructuredBuffer<uint> a,
  StructuredBuffer<uint> b,
  StructuredBuffer<uint> c,
  StructuredBuffer<uint> d,
  StructuredBuffer<uint> e,
  StructuredBuffer<uint> rows,
  RWStructuredBuffer<uint> output,
  uint blocks,
  uint packed_rows,
  [[Axis("blocks * 4", "128")]] uint col,
  [[Axis("packed_rows", "1")]] uint dst,
) {
  let layer = dst % 5;
  let src = rows[dst / 5] * blocks * 4 + col;
  output[dst * blocks * 4 + col] = layer == 0 ? a[src] : layer == 1 ? b[src] :
    layer == 2 ? c[src] : layer == 3 ? d[src] : e[src];
}

[[Public]] [[Kernel]] func MapTokenIds(
  StructuredBuffer<uint> ids,
  StructuredBuffer<uint> mapping,
  RWStructuredBuffer<uint> output,
  uint count,
  uint vocab_size,
  [[Axis("count", "256")]] uint i,
) {
  let id = ids[i];
  output[i] = id < vocab_size ? mapping[id] : id;
}

uint packedRow(StructuredBuffer<uint> positions, uint index, uint columns, uint vocab_size) {
  return (index / columns) * vocab_size + positions[index % columns];
}

[[Variants("T", "float, BFloat16")]]
[[Public]] [[Kernel]] func GatherVocabularyLogits<T>(
  StructuredBuffer<uint> packed,
  StructuredBuffer<uint> row_positions,
  RWStructuredBuffer<uint> output,
  uint vocab_size,
  uint columns,
  uint batch_size,
  [[Axis("columns * batch_size", "256")]] uint i,
) {
  if (sizeof(T) == 4) {
    output[i] = packed[packedRow(row_positions, i, columns, vocab_size)];
  } else {
    // WGSL storage uses 32-bit words. One invocation owns both BF16 halves.
    let count = columns * batch_size;
    if (i >= (count + 1) / 2) return;
    let a = packedRow(row_positions, 2 * i, columns, vocab_size);
    uint bits = (packed[a / 2] >> ((a % 2) * 16)) & 0xffff;
    if (2 * i + 1 < count) {
      let b = packedRow(row_positions, 2 * i + 1, columns, vocab_size);
      bits |= (packed[b / 2] >> ((b % 2) * 16)) << 16;
    }
    output[i] = bits;
  }
}
