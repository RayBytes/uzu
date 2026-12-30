#include "../common/dsl.h"

KERNEL(MoePrepareRouter)(
    const device uint4* source,
    device uint4* packed,
    const constant uint& model_dim,
    const constant uint& experts,
    uint packet AXIS(experts*(model_dim / 8), 256)
) {
  uint row_packets = model_dim / 8;
  uint row = packet / row_packets, column = packet % row_packets;
  uint stripe_start = column / 32 * 32;
  uint stripe_width = min(32u, row_packets - stripe_start);
  packed[size_t(stripe_start) * experts + row * stripe_width + column - stripe_start] = source[packet];
}

KERNEL(MoePrepareExperts)(
    const device uint* source,
    device uint* packed,
    const bool pack_int8 SPECIALIZE,
    const constant uint& input_dim,
    const constant uint& output_dim,
    const constant uint& experts,
    uint lane THREADS(32),
    uint group GROUPS(input_dim.div_ceil(64)),
    uint tile GROUPS(output_dim / 16),
    uint expert GROUPS(experts)
) {
  uint stride = input_dim / 8;
  uint k = group * 8;
  uint slices = min(2u, (stride - k) / 4);
  uint row = (lane & 16) / 4 + (lane / 2) % 4;
  uint column = (lane & 8) / 4 + lane % 2;
  size_t expert_base = size_t(expert) * output_dim * stride;
  size_t source_tile = expert_base + size_t(tile) * 16 * stride;
  size_t packed_tile = expert_base + size_t(k) * output_dim + tile * 16 * (slices * 4);
  // FP16 path (Nvfp4): put even and odd nibbles in separate halfwords so one mask extracts an FP16 pair.
  // INT8 path (MiraiM): pack (w0,w4), (w1,w5), (w2,w6), (w3,w7) per byte so & 0x0F0F0F0F yields (w0..w3) and
  // (>> 4) & 0x0F0F0F0F yields (w4..w7) in natural contiguous activation order for igemm.
  auto pack_nibbles = [&](uint word) {
    uint out = 0;
    if (pack_int8) {
      UZU_UNROLL(full)
      for (uint i = 0; i < 4; ++i) {
        uint lo = (word >> (4 * i)) & 15u;
        uint hi = (word >> (16 + 4 * i)) & 15u;
        out |= (lo | (hi << 4)) << (8 * i);
      }
    } else {
      UZU_UNROLL(full)
      for (uint i = 0; i < 4; ++i) {
        out |= ((word >> (8 * i)) & 15u) << (4 * i);
        out |= ((word >> (8 * i + 4)) & 15u) << (16 + 4 * i);
      }
    }
    return out;
  };
  for (uint slice = 0; slice < slices; ++slice) {
    uint index = (row * stride) + k + slice * 4 + column;
    size_t dst = packed_tile + (lane * slices + slice) * 2;
    packed[dst] = pack_nibbles(source[source_tile + index]);
    packed[dst + 1] = pack_nibbles(source[source_tile + index + 8 * stride]);
  }
}

// Same bytes as GGML, but one 16-row x 256-K tile per SIMD group. Map four
// packets to one uint4 of low nibbles and a uint (Q5) or uint2 (Q6) of highs.
// No requantization and no per-expert copies during inference.
KERNEL(MoePrepareGguf)(
    const device uchar* src,
    device uint* dst,
    const bool six SPECIALIZE,
    const constant uint& cols,
    const constant uint& rows,
    const constant uint& experts,
    uint lane THREADS(32),
    uint group GROUPS(cols / 256),
    uint tile GROUPS(rows / 16),
    uint expert GROUPS(experts)
) {
  uint row = (lane & 16) / 4 + (lane / 2) % 4;
  uint col = ((lane & 8) / 4 + lane % 2) * 8;
  uint stride = six ? 210u : 176u;
  uint groups = cols / 256;
  uint row0 = expert * rows + tile * 16;
  auto source = src + (row0 * groups + group) * stride;
  auto packed = dst + (row0 / 16 * groups + group) * (4 * stride);
  if (lane < 16) {
    auto header = source + lane * groups * stride;
    for (uint i = 0; i < 4; ++i)
      packed[lane * 4 + i] = as_type<uint>(*reinterpret_cast<const device packed_uchar4*>(header + (six ? 192u : 0u) + i * 4));
    if (six)
      reinterpret_cast<device ushort*>(packed + 64)[lane] = *reinterpret_cast<const device ushort*>(header + 208);
  }
  auto low = reinterpret_cast<device uint4*>(packed + (six ? 72u : 64u));
  auto high = packed + (six ? 72u : 64u) + 512;
  auto word = [](const device uchar* p) { return as_type<uint>(*reinterpret_cast<const device packed_uchar4*>(p)); };
  auto pair = [&](const device uchar* p, uint bit) {
    return ((word(p) >> bit) & 0x0f0f0f0fu) | (((word(p + 4) >> bit) & 0x0f0f0f0fu) << 4);
  };
  UZU_UNROLL(full)
  for (uint j = 0; j < 4; ++j) {
    uint4 l;
    uint2 h;
    UZU_UNROLL(full)
    for (uint r = 0; r < 2; ++r) {
      auto p = source + (row + r * 8) * groups * stride + col;
      if (six) {
        auto q = p + (j / 2) * 64;
        l[r * 2] = pair(q, j % 2 * 4);
        l[r * 2 + 1] = pair(q + 32, j % 2 * 4);
        h[r] = pair(p + 128 + j / 2 * 32, j % 2 * 4);
      } else {
        auto q = p + 48 + j * 32;
        l[r * 2] = pair(q, 0);
        l[r * 2 + 1] = pair(q, 4);
        h[r] = pair(p + 16, j * 2) & 0x33333333u;
      }
    }
    low[j * 32 + lane] = l;
    if (six)
      reinterpret_cast<device uint2*>(high)[j * 32 + lane] = h;
    else
      high[j * 32 + lane] = h.x | (h.y << 2);
  }
}
