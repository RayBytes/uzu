#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../generated/trie.h"
#include "../rng.h"
using namespace metal;
using namespace uzu::trie;
#include "calibration.h"
#include "../common/c31.h"

// A nonfinite draft score must never become a SIMD winner index. Inspect
// the exponent directly so this also holds with Metal fast-math enabled.
METAL_FUNC float spine_logit(float x) {
  return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u ? -1e4f : clamp(x, -1e4f, 1e4f);
}

// Width zero packs [3,3,3,2,2,2] predecessor candidates plus the root
// into a single 16-row MXU tile. Allocate the extra slots nearest the root.
METAL_FUNC uint spine_base(uint row, uint width) {
  return 1 + (width ? row * width : min(row, 3u) + 2 * row);
}
METAL_FUNC uint spine_row(uint slot, uint width) {
  if (slot == 0) return 0;
  if (width) return 1 + (slot - 1) / width;
  return slot <= 9 ? 1 + (slot - 1) / 3 : 4 + (slot - 10) / 2;
}

// Tail corrector: rather than seven serial MLPs, evaluate several plausible
// parents at each depth together. The root always gets its true predecessor.
KERNEL(SpineParents)(
    const device uint* ids,
    const device float* logits,
    const device uint* tokens,
    const device uint* anchor,
    const device uint64_t* seeds,
    device uint* parents,
    const constant uint& width,
    const constant uint& k,
    const constant float& noise,
    uint row GROUPS(6),
    uint lane THREADS(32)
) {
  if (!row && !lane) parents[0] = anchor[0];
  const uint i = row * k + lane;
  const uint tok = tokens[ids[i]];
  const float g = noise > 0.f ? target_gumbel_noise(seeds[row], tok, 248320) : 0;
  float score = spine_logit(logits[i] + noise * min(g, 5.f));
  const uint start = spine_base(row, width);
  for (uint j = start; j < spine_base(row + 1, width); ++j) {
    const float m = simd_max(score);
    const uint winner = simd_min(score == m ? lane : 32u);
    if (lane == winner) {
      parents[j] = tok;
      score = -INFINITY;
    }
  }
}

KERNEL(SpineTailInput)(
    const device bfloat4* hidden,
    const device bfloat4* emb,
    const device bfloat4* weights,
    device bfloat4* x,
    const constant uint& width,
    const constant uint& rows,
    uint i GROUPS(rows),
    uint which GROUPS(2),
    uint lane THREADS(32)
) {
  const uint r = spine_row(i, width);
  auto* src = which ? emb + 512 * i : hidden + 512 * r;
  float4 sq = 0;
  for (uint j = lane; j < 512; j += 32) {
    const float4 a = float4(src[j]);
    sq += a * a;
  }
  const float inv = rsqrt(simd_sum(dot(sq, float4(1.f))) / 2048.f + 1e-6f);
  for (uint j = lane; j < 512; j += 32) {
    x[i * 1024 + which * 512 + j] = bfloat4((float4(src[j]) * inv) * float4(weights[which * 512 + j]));
  }
}

KERNEL(SpineRescore)(
    const device uint* ids,
    const device bfloat4* head,
    const device bfloat4* hidden,
    const device bfloat4* delta,
    device float* scores,
    const constant uint& width,
    const constant uint& k,
    const constant uint& rows,
    uint i GROUPS(rows),
    uint tile GROUPS(k / 4),
    uint lane THREADS(32),
    uint sg THREADS(4)
) {
  const uint r = spine_row(i, width);
  const uint c = tile * 4 + sg;
  const uint col = ids[r * k + c];
  float4 acc = 0;
  for (uint j = lane; j < 512; j += 32) {
    const float4 h = float4(hidden[r * 512 + j] + delta[i * 512 + j]);
    acc += h * float4(head[col * 512 + j]);
  }
  const float sum = simd_sum(dot(acc, float4(1.f)));
  if (lane == 0) scores[i * k + c] = sum;
}

// Rank each conditional and the fallback marginal independently. A shared
// target draw couples proposals at the same depth without sampling the target
// here; only the regular target sampler can produce a committed token.
KERNEL(SpineChoices)(
    const device uint* ids,
    const device float* logits,
    const device float* scores,
    const device uint* tokens,
    const device uint64_t* seeds,
    device uint2* choices,
    const constant uint& width,
    const constant uint& k,
    const constant uint& rows,
    const constant float& noise,
    const constant float& decay,
    const constant float& cap,
    const constant float& inv_temp,
    const constant float& blend,
    uint i GROUPS(rows + 7),
    uint lane THREADS(32)
) {
  const bool marginal = i >= rows;
  const uint r = marginal ? i - rows : spine_row(i, width);
  const float gain = noise / (1.f + decay * r);
  float z[16];
  float mx = -INFINITY;
  for (uint j = 0; j < k / 32; ++j) {
    const uint c = 32 * j + lane;
    const uint idx = r * k + c;
    const uint tok = tokens[ids[idx]];
    const float raw = marginal ? logits[idx] : mix(logits[idx], scores[i * k + c], blend);
    const float g = gain > 0.f ? target_gumbel_noise(seeds[r], tok, 248320) : 0;
    const float score = spine_logit((raw + gain * min(cap, g)) * inv_temp);
    z[j] = score;
    mx = max(mx, score);
  }
  mx = simd_max(mx);
  float den = 0;
  for (uint j = 0; j < k / 32; ++j) den += exp(z[j] - mx);
  const float lse = mx + log(simd_sum(den));
  for (uint c = 0; c < 4; ++c) {
    uint id = lane;
    float best = z[0];
    for (uint j = 1; j < k / 32; ++j) {
      if (z[j] > best) {
        best = z[j];
        id = 32 * j + lane;
      }
    }
    const float m = simd_max(best);
    const uint winner = simd_min(best == m ? id : 0xffffffffu);
    if (lane == (winner % 32)) {
      choices[i * 4 + c] = uint2(tokens[ids[r * k + winner]], as_type<uint>(m - lse));
      z[winner / 32] = -INFINITY;
    }
  }
}

// Model the probability that a path survives target verification, rather
// than treating marginal DSpine logits as conditional sampling probabilities.
// Four proposals share a SIMD group. Each has eight lanes, two neurons/lane.
KERNEL(SpineConfidence)(
    const device uint* ids,
    const device float* logits,
    const device float* scores,
    const device uint* tokens,
    const device uint64_t* seeds,
    device uint2* choices,
    const constant uint& width,
    const constant uint& rows,
    const constant float& noise,
    const constant float& decay,
    const constant float& cap,
    const constant float& blend,
    uint i GROUPS(rows + 7),
    uint lane THREADS(32)
) {
  const bool marginal = i >= rows;
  const uint r = marginal ? i - rows : spine_row(i, width);
  const float gain = noise / (1.f + decay * r);
  float3 values[2];
  float gumbel[2];
  for (uint j = 0; j < 2; ++j) {
    const uint c = 32 * j + lane;
    const uint idx = r * 64 + c;
    const uint tok = tokens[ids[idx]];
    const float x = spine_logit(logits[idx]);
    const float z = marginal ? x : spine_logit(scores[i * 64 + c]);
    const float g = gain > 0.f ? target_gumbel_noise(seeds[r], tok, 248320) : 0;
    gumbel[j] = spine_logit(min(cap, g));
    values[j] = float3(mix(x, z, blend) + gain * gumbel[j], z, x);
  }
  const float3 mx = simd_max(max(values[0], values[1]));
  const float3 ln = log(simd_sum(exp(values[0] - mx) + exp(values[1] - mx)));
  const uint rank = lane % 4;
  float2 race(values[0].x, values[1].x);
  uint candidate = 0;
  float runner_up = 0, fifth = 0;
  for (uint j = 0; j < 5; ++j) {
    const float m = simd_max(max(race.x, race.y));
    const uint c = simd_min(race.x == m ? lane : (race.y == m ? lane + 32 : 64u));
    if (j == 1) runner_up = m;
    if (j == 4) fifth = m;
    if (j == rank) candidate = c;
    if (lane == c % 32) race[c / 32] = -INFINITY;
  }
  const uint owner = candidate % 32;
  const float4 lo = simd_shuffle(float4(values[0], gumbel[0]), owner);
  const float4 hi = simd_shuffle(float4(values[1], gumbel[1]), owner);
  const float4 v = candidate < 32 ? lo : hi;
  const float4 f0(max(v.xyz - mx, -16.f) * .25f, v.w * .5f);
  const float4 f1(ln, min(mx.x - runner_up, 12.f) * .25f);
  const float4 f2(float(r) / 6.f, float(marginal), float(r == 0), min(mx.x - fifth, 12.f) * .25f);
  float estimate = 0;
  for (uint h = lane / 4; h < 16; h += 8) {
    const float arg = dot(f0, spine_w0[h]) + dot(f1, spine_w1[h]) + dot(f2, spine_w2[h]) + spine_io[h].x;
    estimate += spine_io[h].y * arg / (1.f + exp(-arg));
  }
  for (uint step = 4; step <= 16; step *= 2) estimate += simd_shuffle_xor(estimate, step);
  estimate = lane < 4 ? estimate + spine_intercept : -INFINITY;
  // Fifth class is "none of the above", with reference logit zero.
  const float maximum = max(0.f, simd_max(estimate));
  const float den = maximum + log(exp(-maximum) + simd_sum(exp(estimate - maximum)));
  for (uint c = 0; c < 4; ++c) {
    const float m = simd_max(estimate);
    const uint winner = simd_min(estimate == m ? lane : 32u);
    if (lane == winner) {
      choices[i * 4 + c] = uint2(tokens[ids[r * 64 + candidate]], as_type<uint>(m - den));
      estimate = -INFINITY;
    }
  }
}

KERNEL(SpineTree)(
    const device uint* parents,
    const device uint2* choices,
    const device uint64_t* depths,
    device TrieNode* nodes,
    device uint* tokens,
    device uint64_t* seeds OPTIONAL(stochastic),
    const constant uint& width,
    const constant uint& rows,
    const constant uint& budget,
    const constant float& min_logp,
    const constant float& cost,
    const bool stochastic SPECIALIZE,
    const bool portfolio SPECIALIZE,
    uint tid THREADS(1),
    uint g GROUPS(1)
) {
  uint token[16], par[16], depth[16], cursor[16], source[16];
  float logp[16];
  token[0] = parents[0];
  depth[0] = 0;
  par[0] = 0;
  source[0] = 0;
  logp[0] = 0;
  cursor[0] = 0;
  uint n = 1;
  for (; n < budget; ++n) {
    float best = -INFINITY;
    uint parent = 16;
    for (uint i = 0; i < n; ++i) {
      if (depth[i] >= 7 || cursor[i] >= 4) continue;
      const float s = logp[i] + as_type<float>(choices[4 * source[i] + cursor[i]].y) - cost;
      if (s > best) {
        best = s;
        parent = i;
      }
    }
    if (parent == 16 || (n > 1 && best < min_logp)) break;
    const uint tok = choices[4 * source[parent] + cursor[parent]++].x;
    token[n] = tok;
    logp[n] = best;
    par[n] = parent;
    cursor[n] = 0;
    const uint d = depth[parent] + 1;
    depth[n] = d;
    source[n] = rows + d;
    if (d < 7) {
      for (uint idx = spine_base(d - 1, width); idx < spine_base(d, width); ++idx) {
        if (parents[idx] == tok) source[n] = idx;
      }
    }
  }

  if (portfolio && stochastic && budget == 8 && width == 0 && cost == 0.f) {
    c31::Row tree[8];
    for (uint i = 0; i < n; ++i) tree[i] = {token[i], par[i], depth[i], exp(logp[i]), 0.f};
    n = c31::replan(tree, n, true, [&](uint p, uint j) -> c31::Row {
      const uint slot = cursor[p] + j;
      if (slot >= 4 || depth[p] >= 7) return {};
      const uint2 edge = choices[4 * source[p] + slot];
      return {edge.x, p, depth[p] + 1, exp(logp[p] + as_type<float>(edge.y)), 0.f};
    });
    for (uint i = 0; i < n; ++i) {
      token[i] = tree[i].token;
      par[i] = tree[i].parent;
      depth[i] = tree[i].depth;
    }
  }

  // GPU trie nodes are preorder intervals, not a best-first list.
  uint size[16], flat[16];
  for (uint i = 0; i < n; ++i) size[i] = 1;
  for (uint i = n - 1; i > 0; --i) size[par[i]] += size[i];
  flat[0] = 0;
  cursor[0] = 1;
  for (uint i = 0; i < n; ++i) {
    if (i > 0) {
      flat[i] = cursor[par[i]];
      cursor[par[i]] += size[i];
      cursor[i] = flat[i] + 1;
    }
    const uint index = flat[i];
    nodes[index] = TrieNode{index, index + size[i] - 1, depth[i], i ? int(flat[par[i]]) : -1};
    tokens[index] = token[i];
    if (stochastic) seeds[index] = depths[depth[i]];
  }
  for (uint i = n; i < budget; ++i) {
    nodes[i] = TrieNode{0xffffffffu, 0, 0, -1};
    tokens[i] = 0;
    if (stochastic) seeds[i] = 0;
  }
}
