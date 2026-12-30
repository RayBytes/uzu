#pragma once

// C31 edits a best-first tree *before* preorder emission. Both selectors
// expose their already scored frontier; no new forward pass or GPU readback.
namespace c31 {
#include "c31_weights.h"

struct Row {
  uint token, parent, depth;
  float mass;        // probability of the entire path, not just this edge
  float draft_logp;  // unmodified Inco feedback; unused by DSpine
};

// The anonymous structural classes predict marginal distinct (layer, expert)
// pairs. A repeated token at the same depth can reuse more than a sibling.
METAL_FUNC float marginal_ms(Row edge, const thread Row* tree, uint mask, Row first, bool paired) {
  bool repeat = false, peer = false, sibling = false, shared = false;
  const uint count = popcount(mask) + uint(paired);
  while (mask || paired) {
    const Row r = mask ? tree[ctz(mask)] : first;
    if (mask) mask &= mask - 1;
    else paired = false;
    const bool same = r.token == edge.token;
    const bool level = r.depth == edge.depth;
    if (same && level && r.parent == edge.parent) return INFINITY;
    repeat |= same;
    peer |= level;
    sibling |= level && r.parent == edge.parent;
    shared |= level && same;
  }
  const uint kind = shared ? 4 : repeat ? 3 : sibling ? 2 : peer ? 1 : 0;
  return MS[count - 1][kind];
}

// A core is a mask over best-first ranks. Protect every internal node, the
// root's first proposal, and complete chains (eligible for prompt extension).
// Refill one or two leaf slots, or buy one extra leaf in a padded tree.
// Never shrink the original tree. The unedited proposal wins ties.
template <typename Frontier>
METAL_FUNC uint replan(thread Row* tree, uint n, bool five_row_tier, Frontier frontier) {
  if (n < 2 || n > 8 || (n == 8 && tree[7].depth == 7)) return n;
  const uint live = (1u << n) - 1;
  uint required = 3;
  float yield = 1.f;
  for (uint i = 1; i < n; ++i) {
    if (as_type<uint>(tree[i].mass) > as_type<uint>(1.f)) return n;
    required |= 1u << tree[i].parent;
    yield += tree[i].mass;
  }
  const float time = 17.2f + 0.775f * n;
  const float rate = yield / time;
  float best = rate * 1.001f;
  const bool can_grow = n < 8 && !(five_row_tier && n == 5);
  // Each frontier is sorted. Reject parents once rather than scanning the
  // same low-probability children for all four cores in this single lane.
  float threshold = 1.f;
  if (can_grow) {
    float cheapest = MS[n - 1][0];
    for (uint k = 1; k < 5; ++k) cheapest = min(cheapest, MS[n - 1][k]);
    threshold = max(0.05f, rate * cheapest);
  }
  for (uint i = 2; i < n; ++i)
    if (!(required & (1u << i))) threshold = min(threshold, 0.8f * tree[i].mass);
  uint open = 0;
  for (uint p = 0; p < min(n, 7u); ++p)
    if (frontier(p, 0).mass >= threshold) open |= 1u << p;
  if (!open) return n;

  uint keep = live, added = 0;
  Row leaves[2] = {};
  for (uint variant = 0; variant <= 4; ++variant) {
    const bool grow = variant == 0;
    if (grow && !can_grow) continue;
    const uint core = grow ? live : CORES[variant - 1] >> (8 - n);
    if ((core & required) != required) continue;
    uint dropped = live ^ core;
    const uint slots = grow ? 1 : popcount(dropped);
    if (!slots || slots > 2) continue;
    float tokens = yield, ms = time;
    Row picks[2] = {};
    uint filled = 0;
    for (; filled < slots; ++filled) {
      float minimum = 0.05f;
      if (!grow) {
        const Row old = tree[ctz(dropped)];
        minimum = 0.8f * old.mass;
        tokens -= old.mass;
        ms -= marginal_ms(old, tree, live ^ dropped, picks[0], false);
        dropped &= dropped - 1;
      }
      float winner = -1.f, price = 0.f;
      // The eighth row is never expanded in the Inco kernel. The frontier
      // contains only unused children of parents that survive the edit.
      for (uint parents = core & open; parents; parents &= parents - 1) {
        const uint p = ctz(parents);
        for (uint j = 0; j < 4; ++j) {
          const Row edge = frontier(p, j);
          if (as_type<uint>(edge.mass) > as_type<uint>(1.f) || edge.mass < minimum || edge.mass <= 0.f) break;
          const float extra = marginal_ms(edge, tree, core, picks[0], filled != 0);
          const float value = edge.mass - rate * extra;
          if (value > winner) {
            winner = value;
            price = extra;
            picks[filled] = edge;
          }
        }
      }
      if (picks[filled].mass <= 0.f) break;
      tokens += picks[filled].mass;
      ms += price;
    }
    if (filled == slots && tokens >= 0.99f * yield && tokens > best * ms) {
      best = tokens / ms;
      keep = core;
      added = slots;
      leaves[0] = picks[0];
      leaves[1] = picks[1];
    }
  }
  if (!added) return n;
  uint out = 0;
  for (uint i = 0; i < n; ++i)
    if (keep & (1u << i)) tree[out++] = tree[i];
  for (uint i = 0; i < added; ++i) tree[out++] = leaves[i];
  // Parents still name old ranks. The prefix popcount maps them into the
  // compacted order even when the removed leaves were not consecutive.
  for (uint i = 1; i < out; ++i) tree[i].parent = popcount(keep & ((1u << tree[i].parent) - 1));
  return out;
}
} // namespace c31
