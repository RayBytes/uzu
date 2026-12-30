#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../generated/trie.h"
#include "../rng.h"

using namespace metal;
using namespace uzu::trie;
#include "../common/c31.h"

#define SELECTOR_THREADS 256
#define SELECTOR_SIMDGROUPS (SELECTOR_THREADS / METAL_SIMD_SIZE)
#define SELECTOR_MAX_NODES 64
#define SELECTOR_MAX_CANDIDATES 32
#define SELECTOR_MAX_RANK 512
// Proposal positions with their own calibration intercept (speculators/selector_calibration.rs POSITIONS).
#define SELECTOR_CALIBRATED_POSITIONS 15
#define SELECTOR_NO_NODE 0xffffffffu

METAL_FUNC uint64_t selector_prng_derive(uint64_t seed, uint64_t index) {
  uint64_t hash = seed + index;
  hash ^= hash >> 33;
  hash *= 0xff51afd7ed558ccdUL;
  hash ^= hash >> 33;
  hash *= 0xc4ceb9fe1a85ec53UL;
  hash ^= hash >> 33;
  return hash;
}

// Grows a DFlash2 draft's proposal tree from its candidate lattice and writes it as a preorder trie.
//
// Row `d` of the candidates holds the draft's `top_k` best logit columns for depth `d + 1`, best first, whose tokens
// `column_tokens` names (the draft may read only the readout's first stored rows). A node at depth `d`
// scores those candidates with the selector, `logit + sum_r predecessor[node token, r] * hidden[d, r] *
// successor[candidate, r]`, plus, for a stochastic target, the Gumbel noise its sampler adds at that node (scaled by
// the temperature times a proposal gain, optionally attenuated with depth). The tree then takes, best
// first, the frontier child whose path has the highest summed log-probability, normalized over each node's
// candidates, until it holds `budget` nodes. Children of a node keep their selection order in the trie.
//
// A child's draft probability q among its parent's candidates is calibrated to the chance that the target accepts
// it where it accepted the parent, `logit(p) = calibration[0] * logit(q) + calibration[1 + position]` at its proposal
// position (its parent's depth), and paths grow best first by their summed log-chances: the expected number of
// tokens the target accepts. `draft_probs` receives each node's q by preorder index, -1 for the root and padding,
// which label the calibration's next fit.
PUBLIC KERNEL(DFlash2SelectorTree)(
    const device uint* candidate_ids,
    const device float* candidate_logits,
    const device bfloat* selector_hidden,
    const device bfloat* predecessor_codebook,
    const device bfloat* successor_codebook,
    const device uint* column_tokens,
    const device uint* root_token,
    const device float* calibration,
    device TrieNode* nodes,
    device uint* token_ids,
    device uint64_t* seeds OPTIONAL(stochastic),
    device float* draft_probs,
    constant const uint& rows,
    constant const uint& top_k,
    constant const uint& rank,
    constant const uint& vocab_size,
    constant const uint& physical_successors,
    constant const uint& budget,
    constant const uint& max_depth,
    constant const uint& max_children,
    const device float* depth_params,
    constant const float& blend,
    constant const float& branch_floor,
    constant const float& min_log_path,
    constant const float& repeat_log_path,
    constant const uint64_t& prng_seed,
    constant const uint& root_position,
    const bool stochastic SPECIALIZE,
    const bool q8 SPECIALIZE,
    const bool rich SPECIALIZE,
    const bool portfolio SPECIALIZE,
    threadgroup uint node_tokens[SELECTOR_MAX_NODES],
    threadgroup uint node_parents[SELECTOR_MAX_NODES],
    threadgroup uint node_depths[SELECTOR_MAX_NODES],
    threadgroup float node_logprobs[SELECTOR_MAX_NODES],
    threadgroup uint node_next_child[SELECTOR_MAX_NODES],
    threadgroup uint node_child_count[SELECTOR_MAX_NODES],
    threadgroup uint child_tokens[SELECTOR_MAX_NODES * SELECTOR_MAX_CANDIDATES],
    threadgroup float child_logprobs[SELECTOR_MAX_NODES * SELECTOR_MAX_CANDIDATES],
    threadgroup float child_draft_logprobs[SELECTOR_MAX_NODES * SELECTOR_MAX_CANDIDATES],
    threadgroup float node_draft_logprobs[SELECTOR_MAX_NODES],
    threadgroup float context[SELECTOR_MAX_RANK],
    threadgroup float scores[SELECTOR_MAX_CANDIDATES],
    threadgroup float clean[SELECTOR_MAX_CANDIDATES],
    threadgroup float draws[SELECTOR_MAX_CANDIDATES],
    threadgroup uint& node_count,
    const uint tid THREADS(SELECTOR_THREADS)
) {
  const uint lane = tid % METAL_SIMD_SIZE;
  const uint simdgroup = tid / METAL_SIMD_SIZE;
  const uint children_cap = min(max_children, top_k);
  // log p of a draft log-probability at a proposal position, by the calibration.
  auto calibrated = [&](float draft_logprob, uint position) -> float {
    const float q = clamp(exp(draft_logprob), 1.0e-6f, 1.0f - 1.0e-6f);
    const float z = calibration[0] * log(q / (1.0f - q)) +
                    calibration[1 + min(position, uint(SELECTOR_CALIBRATED_POSITIONS - 1))];
    // log(sigmoid(z)), stably.
    return z > 0.0f ? -log(1.0f + exp(-z)) : z - log(1.0f + exp(z));
  };

  auto expand = [&](uint node) {
    const uint depth = node_depths[node];
    // Uniform across the threadgroup: every thread reads the same node fields after a barrier.
    if (depth + 1 >= max_depth || depth >= rows || children_cap == 0) {
      if (tid == 0) {
        node_child_count[node] = 0;
        node_next_child[node] = 0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      return;
    }
    const uint token = node_tokens[node];
    // Q8 rows have rank signed bytes followed by one BF16 scale. Keep the
    // scale outside the inner dot product, and never expand the full tables.
    const uint stride = q8 ? rank / 2 + 1 : rank;
    const device bfloat* predecessor = predecessor_codebook + uint64_t(token) * stride;
    const device bfloat* hidden = selector_hidden + depth * rank;
    for (uint r = tid; r < rank; r += SELECTOR_THREADS) {
      const float p = q8 ? float(reinterpret_cast<const device char*>(predecessor)[r]) * float(predecessor[rank / 2])
                         : float(predecessor[r]);
      context[r] = p * float(hidden[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t seed = selector_prng_derive(prng_seed, uint64_t(root_position) + depth);
    for (uint k = simdgroup; k < top_k; k += SELECTOR_SIMDGROUPS) {
      const uint column = candidate_ids[depth * top_k + k];
      const uint candidate = column_tokens[column];
      const uint key = physical_successors ? column : candidate;
      const device bfloat* successor = successor_codebook + uint64_t(key) * stride;
      float partial = 0.0f;
      for (uint r = lane; r < rank; r += METAL_SIMD_SIZE) {
        const float s = q8 ? float(reinterpret_cast<const device char*>(successor)[r]) : float(successor[r]);
        partial += context[r] * s;
      }
      const float transition = simd_sum(partial) * (q8 ? float(successor[rank / 2]) : 1.0f);
      if (lane == 0) {
        const device float* p = depth_params + 4 * depth;
        float score = candidate_logits[depth * top_k + k] + (stochastic ? p[1] : 1.0f) * transition;
        if (stochastic) {
          const float raw = target_gumbel_noise(seed, candidate, vocab_size);
          if (blend > 0.0f) {
            clean[k] = candidate_logits[depth * top_k + k] + transition;
            draws[k] = raw;
          }
          const float draw = clamp(raw, p[2], p[3]);
          score += p[0] * draw;
        }
        scores[k] = score;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The whole lattice row fits in one SIMD group. Break ties by the original candidate order.
    if (simdgroup == 0) {
      float score = lane < top_k ? scores[lane] : -INFINITY;
      const float maximum = simd_max(score);
      const float log_total = maximum + log(simd_sum(exp(score - maximum)));
      const float draft_logprob = score - log_total;
      if (blend > 0.0f) {
        // One lane per candidate. The fixed zero logit represents a miss outside the shortlist.
        const device float* w = depth_params + 28;
        const float u = candidate_logits[depth * top_k + lane];
        const float c = clean[lane];
        const float n = c + 0.8f * draws[lane] / (1.0f + 0.2f * depth);
        const float cm = simd_max(c);
        const float nm = simd_max(n);
        float x[16] = {(u - candidate_logits[depth * top_k]) * 0.25f,
                            (c - u) * 0.5f, draws[lane] * 0.5f,
                            (c - cm - log(simd_sum(exp(c - cm)))) * 0.25f,
                            (n - nm - log(simd_sum(exp(n - nm)))) * 0.25f,
                            depth / 6.0f, float(depth == 0), lane / 31.0f};
        if (rich) {
          const uint col = candidate_ids[depth * top_k + lane];
          for (uint side = 0; side < 2; ++side) {
            const uint row = side ? depth + 1 : depth - 1;
            if (row >= rows) continue;
            const uint offset = row * top_k;
            const uint other = candidate_ids[offset + lane];
            const float gap = candidate_logits[offset + lane] - candidate_logits[offset];
            float prior = -INFINITY;
            for (uint k = 0; k < 32; ++k) {
              const float v = simd_shuffle(gap, k);
              if (simd_shuffle(other, k) == col)
                x[8 + side] = clamp(1.0f + v * 0.125f, 0.0f, 1.0f);
            }
            if (!side) {
              prior = simd_max(column_tokens[other] == token ? gap : -INFINITY);
              x[11] = (prior - log(simd_sum(exp(gap)))) * 0.25f;
            }
          }
          x[10] = float(column_tokens[col] == token);
          x[12] = (c - cm) * 0.25f;
          x[13] = (n - nm) * 0.25f;
          x[14] = x[1] - simd_sum(x[1]) / 32.0f;
          x[15] = candidate_logits[depth * top_k] / 16.0f - 1.0f;
        }
        const uint width = rich ? 16 : 8;
        float z = w[width * (width + 2)];
        for (uint j = 0; j < width; j++) {
          float h = w[width * width + j];
          for (uint i = 0; i < width; i++) h += x[i] * w[width * j + i];
          z += max(h, 0.0f) * w[width * (width + 1) + j];
        }
        const float m = max(0.0f, simd_max(z));
        const float learned = z - m - log(simd_sum(exp(z - m)) + exp(-m));
        score = (1.0f - blend) * calibrated(draft_logprob, depth) + blend * learned;
      }
      for (uint child = 0; child < children_cap; child++) {
        const float best_score = simd_max(score);
        const uint best = simd_min(score == best_score ? lane : SELECTOR_NO_NODE);
        if (lane == best) {
          child_tokens[node * SELECTOR_MAX_CANDIDATES + child] = column_tokens[candidate_ids[depth * top_k + best]];
          child_draft_logprobs[node * SELECTOR_MAX_CANDIDATES + child] = draft_logprob;
          child_logprobs[node * SELECTOR_MAX_CANDIDATES + child] = blend > 0.0f ? score : calibrated(draft_logprob, depth);
          score = -INFINITY;
        }
      }
    }
    if (tid == 0) {
      node_child_count[node] = children_cap;
      node_next_child[node] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  if (tid == 0) {
    node_tokens[0] = root_token[0];
    node_parents[0] = SELECTOR_NO_NODE;
    node_depths[0] = 0;
    node_logprobs[0] = 0.0f;
    node_draft_logprobs[0] = 0.0f;
    node_count = 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  expand(0);

  const uint capacity = min(budget, uint(SELECTOR_MAX_NODES));
  uint count = 1;
  while (count < capacity) {
    if (tid == 0) {
      float best_logprob = -INFINITY;
      uint best_node = SELECTOR_NO_NODE;
      for (uint node = 0; node < count; node++) {
        const uint next = node_next_child[node];
        if (next >= node_child_count[node]) {
          continue;
        }
        const float logprob = node_logprobs[node] + child_logprobs[node * SELECTOR_MAX_CANDIDATES + next];
        if (best_node == SELECTOR_NO_NODE || logprob > best_logprob) {
          best_node = node;
          best_logprob = logprob;
        }
      }
      // Keep best-first order. Only scan for expert reuse in the interval between the two floors.
      bool keep = !stochastic || count == 1 || best_logprob >= min_log_path;
      if (!keep && best_node != SELECTOR_NO_NODE && best_logprob >= repeat_log_path) {
        const uint token = child_tokens[best_node * SELECTOR_MAX_CANDIDATES + node_next_child[best_node]];
        for (uint i = 0; i < count; ++i)
          keep |= node_tokens[i] == token;
      }
      if (best_node != SELECTOR_NO_NODE && keep) {
        const uint next = node_next_child[best_node];
        node_tokens[count] = child_tokens[best_node * SELECTOR_MAX_CANDIDATES + next];
        node_parents[count] = best_node;
        node_depths[count] = node_depths[best_node] + 1;
        node_logprobs[count] = best_logprob;
        node_draft_logprobs[count] = child_draft_logprobs[best_node * SELECTOR_MAX_CANDIDATES + next];
        node_next_child[best_node] = next + 1;
        node_count = count + 1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (node_count == count) {
      break;
    }
    if (count + 1 < capacity) {
      expand(count);
    }
    count += 1;
  }

  if (tid == 0) {
    if (portfolio && stochastic && budget == 8 && rows == 7 && max_depth == 8 &&
        top_k == 32 && children_cap == 4 && branch_floor == 0.f) {
      c31::Row tree[8];
      for (uint i = 0; i < count; ++i) {
        tree[i] = {node_tokens[i], i ? node_parents[i] : 0u, node_depths[i],
                   exp(node_logprobs[i]), node_draft_logprobs[i]};
      }
      count = c31::replan(tree, count, false, [&](uint p, uint j) -> c31::Row {
        const uint slot = node_next_child[p] + j;
        if (slot >= node_child_count[p]) return {};
        const uint k = p * SELECTOR_MAX_CANDIDATES + slot;
        return {child_tokens[k], p, node_depths[p] + 1, exp(node_logprobs[p] + child_logprobs[k]),
                child_draft_logprobs[k]};
      });
      for (uint i = 1; i < count; ++i) {
        node_tokens[i] = tree[i].token;
        node_parents[i] = tree[i].parent;
        node_depths[i] = tree[i].depth;
        node_draft_logprobs[i] = tree[i].draft_logp;
      }
    }
    // Nodes come after their parents, so subtree sizes accumulate in reverse creation order, and a preorder places
    // each child's subtree after its parent and its earlier siblings' subtrees. `node_next_child` and
    // `node_child_count` are reused as each node's subtree size and next free preorder index.
    for (uint node = 0; node < count; node++) {
      node_next_child[node] = 0;
    }
    for (uint node = count - 1; node > 0; node--) {
      // Price only leaves. A surviving child requires its full prefix. Deep and
      // repeated tokens were cheaper to retain in the sampled routing traces.
      if (stochastic && branch_floor > 0.0f && node > 1 && node_next_child[node] == 0) {
        bool discounted = node_depths[node] >= 4;
        for (uint i = 0; i < count; ++i)
          discounted |= i != node && node_tokens[i] == node_tokens[node];
        if (node_logprobs[node] < log(branch_floor * (discounted ? 0.45f : 1.0f)))
          continue;
      }
      node_next_child[node]++;
      node_next_child[node_parents[node]] += node_next_child[node];
    }
    node_next_child[0]++;
    threadgroup uint* flat = child_tokens;
    flat[0] = 0;
    node_child_count[0] = 1;
    for (uint node = 1; node < count; node++) {
      const uint parent = node_parents[node];
      flat[node] = node_child_count[parent];
      node_child_count[parent] += node_next_child[node];
      node_child_count[node] = flat[node] + 1;
    }
    for (uint node = 0; node < count; node++) {
      if (node_next_child[node] == 0)
        continue;
      const uint index = flat[node];
      const uint parent = node_parents[node];
      const uint depth = node_depths[node];
      nodes[index] = TrieNode{
          index,
          index + node_next_child[node] - 1,
          depth,
          parent == SELECTOR_NO_NODE ? -1 : int(flat[parent]),
      };
      token_ids[index] = node_tokens[node];
      draft_probs[index] = node == 0 ? -1.0f : exp(node_draft_logprobs[node]);
      if (stochastic) {
        seeds[index] = selector_prng_derive(prng_seed, uint64_t(root_position) + depth);
      }
    }
  }
  if (stochastic && (portfolio || branch_floor > 0.0f)) {
    // Other SIMD groups can still be reading node_count to exit growth.
    // Publish the final size through the root's subtree instead.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    count = node_next_child[0];
  }
  for (uint index = count + tid; index < budget; index += SELECTOR_THREADS) {
    nodes[index] = TrieNode{0xffffffffu, 0, 0, -1};
    token_ids[index] = 0;
    draft_probs[index] = -1.0f;
    if (stochastic) {
      seeds[index] = 0;
    }
  }
}
