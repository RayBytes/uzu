#pragma once

// The shared expert remains in Q8_0. The routed experts are rearranged into
// K-major packets once by MoePrepareGguf, retaining all original codes/FP16s.
namespace ggml_moe {
METAL_FUNC bool enabled(MoeExpertFormat format) {
  return format == MoeExpertFormat::GgufQ5K || format == MoeExpertFormat::GgufQ6K ||
         format == MoeExpertFormat::GgufQ8;
}

METAL_FUNC uint stride(MoeExpertFormat format, uint width) {
  return format == MoeExpertFormat::GgufQ8 ? width / 32 * 34
                                          : width / 256 * (format == MoeExpertFormat::GgufQ5K ? 176 : 210);
}

METAL_FUNC F16x8 q8(const device uchar* row, uint k) {
  const device uchar* block = row + k / 32 * 34;
  float scale = float(*reinterpret_cast<const device half*>(block));
  auto q = reinterpret_cast<const device packed_char4*>(block + 2 + (k & 31));
  return F16x8(half4(float4(char4(q[0])) * scale), half4(float4(char4(q[1])) * scale));
}

// A SIMD group decodes 16 rows x 256 values. Each lane owns 8 columns
// in each of two rows. Factor arithmetic is FP32 until the NAX operand.
template <bool SIX>
struct Tile {
  const device uint* packed;
  uint4 header[2];
  float d[2];

  METAL_FUNC void load(const device uchar* first, uint group, ushort2 cell) {
    packed = reinterpret_cast<const device uint*>(first) + group * (SIX ? 840u : 704u);
    UZU_UNROLL(full)
    for (uint r = 0; r < 2; ++r) {
      uint row = cell.x + r * 8;
      header[r] = reinterpret_cast<const device uint4*>(packed)[row];
      if constexpr (SIX)
        d[r] = float(reinterpret_cast<const device half*>(packed + 64)[row]);
    }
  }

  METAL_FUNC void unpack(uint pair, uint lane, ushort2 cell, thread F16x8 (&out)[2][2]) const {
    auto codes = packed + (SIX ? 72u : 64u);
    uint i = pair * 32 + lane;
    uint4 low = load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint4*>(codes) + i);
    uint2 high;
    if constexpr (SIX) {
      high = reinterpret_cast<const device uint2*>(codes + 512)[i];
    } else {
      uint h = codes[512 + i];
      high = uint2(h, h >> 2);
    }
    UZU_UNROLL(full)
    for (uint r = 0; r < 2; ++r) {
      uint4 h = header[r];
      UZU_UNROLL(full)
      for (uint j = 0; j < 2; ++j) {
        uint group = pair * 2 + j;
        uint lo = low[r * 2 + j];
        uint hi = high[r] >> (SIX ? 2 * j : j);
        uint mask = SIX ? 0x30303030u : 0x10101010u;
        uint a = (lo & 0x0f0f0f0fu) | ((hi << 4) & mask);
        uint b = ((lo >> 4) & 0x0f0f0f0fu) | (hi & mask);
        float scale, bias;
        if constexpr (SIX) {
          uint shift = (j * 2 + cell.y / 2) * 8;
          scale = d[r] * float(as_type<char>(uchar(h[pair] >> shift)));
          bias = -32.0f * scale;
        } else {
          auto factors = float2(as_type<half2>(h.x));
          uint shift = (group & 3) * 8;
          uint s = h.y >> shift, m = h.z >> shift, both = h.w >> shift;
          uint sc = group < 4 ? s & 63u : (both & 15u) | ((s >> 2) & 48u);
          uint mn = group < 4 ? m & 63u : ((both >> 4) & 15u) | ((m >> 2) & 48u);
          scale = factors.x * float(sc);
          bias = -factors.y * float(mn);
        }
        auto decode = [&](uint q) { return half4(fma(float4(as_type<uchar4>(q)), float4(scale), float4(bias))); };
        out[j][r] = F16x8(decode(a), decode(b));
      }
    }
  }
};
} // namespace ggml_moe
