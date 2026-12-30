#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../common/threadgroup_reduce.h"
using namespace metal;

// Retain only distant blocks from the last committed target query.
// Append a fresh local window and the causal part of each draft row.
KERNEL(SpineBlocks)(
    const device uint* selected,
    device uint* blocks,
    const constant uint& pos,
    const constant uint& far_count,
    const constant uint& total,
    const constant uint& local_window,
    uint row GROUPS(7),
    uint lane THREADS(128)
) {
  const uint end = pos + row + 1;
  const uint start = (pos - local_window) / 4;
  for (uint j = lane; j < total; j += 128) {
    const uint local_id = start + j - far_count;
    blocks[row * total + j] = j < far_count ? (selected[j] < start ? selected[j] : 0xffffffffu)
                                           : (local_id < end / 4 ? local_id : 0xffffffffu);
  }
  if (lane < 4) blocks[7 * total + row * 4 + lane] = end - 4 + lane;
}

// Qwen4 DSpine2-b8 v2. A row has 2048 channels.
// Keep all reductions in fp32; the interfaces to Uzu's native GEMMs are bf16.

METAL_FUNC float spine_rms_sq(const device bfloat4* x, uint lane) {
  float4 acc = 0;
  for (uint j = lane; j < 512; j += 32) {
    float4 v = float4(x[j]);
    acc += v * v;
  }
  return simd_sum(dot(acc, float4(1.f))) * (1.f / 2048.f);
}

KERNEL(SpineRms)(
    const device bfloat4* x,
    const device bfloat4* weight,
    device bfloat4* y,
    const constant uint& rows,
    const constant uint& stride,
    threadgroup float shared[METAL_SIMD_SIZE],
    const ThreadContext tc,
    uint row GROUPS(rows),
    uint lane THREADS(256)
) {
  const uint base = row * 512;
  const float4 lo = float4(x[base + lane]);
  const float4 hi = float4(x[base + lane + 256]);
  float ss = threadgroup_cooperative_reduce<SimdReduceSum<float>, 256>(
      dot(lo, lo) + dot(hi, hi), shared, tc);
  const float inv = rsqrt(ss * (1.f / 2048.f) + 1e-6f);
  const uint col = row * stride + lane;
  y[base + lane] = bfloat4(lo * inv * float4(weight[col]));
  y[base + lane + 256] = bfloat4(hi * inv * float4(weight[col + 256]));
}

// mode 0: SiLU, 1: SwiGLU, 2: add, 3: add broadcast row, 4: RMS-scaled bridge update.
KERNEL(SpinePoint)(
    const device bfloat4* a,
    const device bfloat4* b,
    device bfloat4* y,
    const constant uint& mode,
    const constant uint& width,
    const constant uint& rows,
    uint row GROUPS(rows),
    uint tile GROUPS(if mode == 4 { 1 } else { width / 32 }),
    uint lane THREADS(32)
) {
  const uint base = row * width;
  float scale = mode == 4 ? sqrt(max(spine_rms_sq(a + base, lane), 1e-30f)) : 1.0f;
  for (uint j = tile * 32 + lane; j < width; j += mode == 4 ? 32 : width) {
    const uint i = base + j;
    float4 z;
    if (mode <= 1) {
      const uint off = (mode + 1) * base + j;
      const float4 g = float4(a[off]);
      z = g * (1.0f / (1.0f + exp(-g)));
      if (mode) z *= float4(a[off + width]);
    } else {
      z = float4(a[i]) + scale * float4(b[mode == 3 ? j : i]);
    }
    y[i] = bfloat4(z);
  }
}

KERNEL(SpineContext)(
    const device bfloat4* features,
    const device bfloat4* base,
    const device bfloat* weights,
    device bfloat4* output,
    uint row GROUPS(5),
    uint j THREADS(512)
) {
  float4 sum = 0;
  for (uint i = 0; i < 6; ++i) sum += float4(features[512 * i + j]) * float(weights[6 * row + i]);
  output[512 * row + j] = bfloat4(base[j] + bfloat4(sum));
}

KERNEL(SpineEntry)(
    const device bfloat4* embedding,
    const device bfloat4* mtp,
    const device bfloat4* slots,
    const device bfloat4* slot_embed,
    device bfloat4* state,
    uint row GROUPS(7),
    uint lane THREADS(32)
) {
  const float scale = sqrt(max(spine_rms_sq(embedding, lane), 1e-6f));
  for (uint j = lane; j < 512; j += 32) {
    if (row == 0) {
      state[j] = embedding[j] + mtp[j];
    } else {
      const uint i = (row - 1) * 512 + j;
      state[row * 512 + j] = bfloat4(scale * (float4(slots[i]) + float4(slot_embed[i])));
    }
  }
}

KERNEL(SpineConv)(
    const device bfloat4* x,
    const device bfloat* coeff,
    const device bfloat4* base,
    const device bfloat4* res,
    device bfloat4* out,
    const constant uint& post,
    uint r GROUPS(7),
    uint col THREADS(512)
) {
  const uint i = r * 512 + col;
  const uint k = post * 1024 + col;
  const uint a = r * 512 + post * 256 + col / 4;
  float4 acc = (float4(base[k]) + float(coeff[a])) * float4(x[i]);
  if (r) acc += (float4(base[k + 512]) + float(coeff[a + 128])) * float4(x[i - 512]);
  out[i] = post ? res[i] + bfloat4(acc) : bfloat4(acc);
}

// Q/K norm, 64-wide split-half rotary and per-head query scale. K and
// Q enter the same cache packing kernel as the target, without a second RoPE.
KERNEL(SpineRotate)(
    device bfloat* qkvg,
    const device float* norm,
    const device bfloat* scale,
    const constant uint& pos,
    uint r GROUPS(7),
    uint head GROUPS(18),
    uint lane THREADS(32)
) {
  auto* x = qkvg + 9216 * r + 256 * head;
  auto* sc = norm + (head >= 16 ? 256 : 0);
  float a[8];
  float sum = 0;
  for (uint j = 0; j < 8; ++j) {
    a[j] = float(x[32 * j + lane]);
    sum += a[j] * a[j];
  }
  const float inv = rsqrt(simd_sum(sum) / 256 + 1e-6f);
  for (uint j = 0; j < 8; ++j) a[j] = float(bfloat(a[j] * inv * sc[32 * j + lane]));
  const float theta = float(pos + r) * pow(1e7f, -float(lane) / 32.f);
  const float c = cos(theta), s = sin(theta);
  const float x0 = a[0];
  a[0] = float(bfloat(c * x0 - s * a[1]));
  a[1] = float(bfloat(c * a[1] + s * x0));
  for (uint j = 0; j < 8; ++j) {
    const uint d = 32 * j + lane;
    x[d] = bfloat(a[j] * (head < 16 ? float(scale[head * 256 + d]) : 1.f));
  }
}

// The bridge uses a learned temperature on just the top 16 of 8192 words.
KERNEL(SpineExpect)(
    const device uint* ids,
    const device float* scores,
    const device bfloat4* emb_core,
    const device bfloat4* root,
    const device float* beta,
    device bfloat4* out,
    const constant uint& hop,
    uint row GROUPS(7),
    uint col THREADS(512)
) {
  if (row == 0) {
    out[col] = root[col];
    return;
  }
  const uint start = 16 * (row - 1);
  float4 sum = 0;
  float den = 0;
  for (uint i = 0; i < 16; ++i) {
    const float p = exp((scores[start + i] - scores[start]) * beta[hop]);
    sum += p * float4(emb_core[512 * ids[start + i] + col]);
    den += p;
  }
  out[512 * row + col] = bfloat4(sum / den);
}

KERNEL(SpineTokenAttention)(
    const device bfloat2* query,
    const device bfloat2* kv,
    device bfloat2* out,
    uint row GROUPS(7),
    uint head GROUPS(8),
    uint lane THREADS(32)
) {
  const uint col = head * 32 + lane;
  const uint i = row * 256 + col;
  const float2 q = float2(query[i]);
  const float slope = -0.25f * exp2(float(head) / 7.f);
  float logits[7];
  float maximum = -INFINITY;
  for (uint j = 0; j <= row; ++j) {
    float score = simd_sum(dot(q, float2(kv[j * 512 + col]))) * 0.125f + slope * float(row - j);
    maximum = max(maximum, score);
    logits[j] = score;
  }
  float2 v = 0;
  float z = 0;
  for (uint j = 0; j <= row; ++j) {
    float p = exp(logits[j] - maximum);
    v += p * float2(kv[j * 512 + col + 256]);
    z += p;
  }
  out[i] = bfloat2(v / z);
}
