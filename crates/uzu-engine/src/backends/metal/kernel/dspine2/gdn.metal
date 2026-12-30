#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
using namespace metal;

// Three committed mixer inputs precede the seven speculative ones. The
// reader owns its projections; the target's convolution cache is not reused.
KERNEL(SpineGdnConv)(
    const device bfloat4* projected,
    const device bfloat4* weights,
    device float4* qkv,
    const constant uint& heads,
    uint r GROUPS(7),
    uint h GROUPS(heads),
    uint lane THREADS(32)
) {
  const uint col = h * 32 + lane;
  const uint idx = r * heads * 32 + col;
  float4 x = 0;
  for (uint d = 0; d < 4; ++d) {
    const float4 w = float4(weights[col * 4 + d]);
    float4 vals;
    for (uint t = 0; t < 4; ++t) vals[t] = float(projected[idx + t * heads * 32][d]);
    x[d] = dot(w, vals);
  }
  x *= 1.0f / (1.0f + exp(-x));
  if (h < 32) x *= rsqrt(simd_sum(dot(x, x)) + 1e-6f);
  qkv[idx] = x;
}

// A lane owns four consecutive key channels for a single value channel.
// A seven-row scan is algebraically the triangular WY solve, without an
// intermediate inverse or a speculative write to the recurrent state.
KERNEL(SpineGdnScan)(
    const device float4* state,
    const device float4* qkv,
    const device bfloat* zab,
    const device float* decay,
    device float* output,
    const bool update SPECIALIZE,
    uint group GROUPS(512),
    uint lane THREADS(32),
    uint sg THREADS(8)
) {
  const uint channel = group * 8 + sg;
  const uint head = channel / 128;
  const uint col = head / 2 * 32 + lane;
  float4 s = state[32 * channel + lane];
  for (uint r = 0; r < 7; ++r) {
    const uint offset = r * (update ? 2048 : 512);
    const float4 q = qkv[offset + col];
    if (update) {
      const float4 k = qkv[offset + 512 + col];
      const float v = qkv[offset + 1024 + channel / 4][channel & 3];
      const uint idx = r * 4160 + 4096 + head;
      const float a = float(zab[idx]) + decay[head + 32];
      const float g = exp(decay[head] * (max(a, 0.f) + log(1.f + exp(-abs(a)))));
      const float beta = 1.0f / (1.0f + exp(-float(zab[idx + 32])));
      s *= g;
      const float delta = (v - simd_sum(dot(s, k))) * beta;
      s += k * delta;
    }
    const float value = simd_sum(dot(s, q)) * 0.08838834764831845f;
    if (lane == 0) output[r * 4096 + channel] = value;
  }
}

KERNEL(SpineGdnGate)(
    const device float4* x,
    const device bfloat4* z,
    const device bfloat4* norm,
    device bfloat4* out,
    const constant uint& stride,
    uint r GROUPS(7),
    uint head GROUPS(32),
    uint lane THREADS(32)
) {
  const uint d = head * 32 + lane;
  const uint i = r * 1024 + d;
  float4 y = x[i];
  const float inv = rsqrt(simd_sum(dot(y, y)) / 128.f + 1e-6f);
  const float4 gate = 1.f / (1.f + exp(-float4(z[r * stride + d])));
  out[i] = bfloat4(y * inv * float4(norm[lane]) * gate);
}
