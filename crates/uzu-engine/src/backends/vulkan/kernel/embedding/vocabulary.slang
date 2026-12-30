import definitions;

[[Public]] [[Kernel]] func GatherDraftFeatures(
  Ptr<uint, Access.Read> a,
  Ptr<uint, Access.Read> b,
  Ptr<uint, Access.Read> c,
  Ptr<uint, Access.Read> d,
  Ptr<uint, Access.Read> e,
  Ptr<uint, Access.Read> rows,
  Ptr<uint, Access.ReadWrite> output,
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
  Ptr<uint, Access.Read> ids,
  Ptr<uint, Access.Read> mapping,
  Ptr<uint, Access.ReadWrite> output,
  uint count,
  uint vocab_size,
  [[Axis("count", "256")]] uint i,
) {
  let id = ids[i];
  output[i] = id < vocab_size ? mapping[id] : id;
}

[[Variants("T", "float, bf16")]]
[[Public]] [[Kernel]] func GatherVocabularyLogits<T: IStorageFloat>(
  Ptr<T, Access.Read> packed,
  Ptr<uint, Access.Read> row_positions,
  Ptr<T, Access.ReadWrite> output,
  uint vocab_size,
  uint columns,
  uint batch_size,
  [[Axis("columns", "256")]] uint token,
  [[Axis("batch_size", "1")]] uint batch,
) {
  output[batch * columns + token] = packed[batch * vocab_size + row_positions[token]];
}
