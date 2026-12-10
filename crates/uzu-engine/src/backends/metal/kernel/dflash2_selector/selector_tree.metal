#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../generated/trie.h"
#include "../rng.h"

using namespace metal;
using namespace uzu::trie;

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
// the temperature `noise_scale`: the sampler draws argmax(l / T + G) = argmax(l + T G)). The tree then takes, best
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
    constant const uint& budget,
    constant const uint& max_depth,
    constant const uint& max_children,
    constant const float& noise_scale,
    constant const uint64_t& prng_seed,
    constant const uint& root_position,
    const bool stochastic SPECIALIZE,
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
    const device bfloat* predecessor = predecessor_codebook + uint64_t(token) * rank;
    const device bfloat* hidden = selector_hidden + depth * rank;
    for (uint r = tid; r < rank; r += SELECTOR_THREADS) {
      context[r] = float(predecessor[r]) * float(hidden[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t seed = selector_prng_derive(prng_seed, uint64_t(root_position) + depth);
    for (uint k = simdgroup; k < top_k; k += SELECTOR_SIMDGROUPS) {
      const uint candidate = column_tokens[candidate_ids[depth * top_k + k]];
      const device bfloat* successor = successor_codebook + uint64_t(candidate) * rank;
      float partial = 0.0f;
      for (uint r = lane; r < rank; r += METAL_SIMD_SIZE) {
        partial += context[r] * float(successor[r]);
      }
      const float transition = simd_sum(partial);
      if (lane == 0) {
        float score = candidate_logits[depth * top_k + k] + transition;
        if (stochastic) {
          score += noise_scale * target_gumbel_noise(seed, candidate, vocab_size);
        }
        scores[k] = score;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
      float maximum = -INFINITY;
      for (uint k = 0; k < top_k; k++) {
        maximum = fmax(maximum, scores[k]);
      }
      float total = 0.0f;
      for (uint k = 0; k < top_k; k++) {
        total += exp(scores[k] - maximum);
      }
      const float log_total = maximum + log(total);
      // A selection sort of the best `children_cap` candidates, best first.
      for (uint child = 0; child < children_cap; child++) {
        uint best = 0;
        for (uint k = 1; k < top_k; k++) {
          best = scores[k] > scores[best] ? k : best;
        }
        const float draft_logprob = scores[best] - log_total;
        child_tokens[node * SELECTOR_MAX_CANDIDATES + child] = column_tokens[candidate_ids[depth * top_k + best]];
        child_draft_logprobs[node * SELECTOR_MAX_CANDIDATES + child] = draft_logprob;
        child_logprobs[node * SELECTOR_MAX_CANDIDATES + child] = calibrated(draft_logprob, depth);
        scores[best] = -INFINITY;
      }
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
      if (best_node != SELECTOR_NO_NODE) {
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
    expand(count);
    count += 1;
  }

  if (tid == 0) {
    // Nodes come after their parents, so subtree sizes accumulate in reverse creation order, and a preorder places
    // each child's subtree after its parent and its earlier siblings' subtrees. `node_next_child` and
    // `node_child_count` are reused as each node's subtree size and next free preorder index.
    for (uint node = 0; node < count; node++) {
      node_next_child[node] = 1;
    }
    for (uint node = count - 1; node > 0; node--) {
      node_next_child[node_parents[node]] += node_next_child[node];
    }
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
  for (uint index = count + tid; index < budget; index += SELECTOR_THREADS) {
    nodes[index] = TrieNode{0xffffffffu, 0, 0, -1};
    token_ids[index] = 0;
    draft_probs[index] = -1.0f;
    if (stochastic) {
      seeds[index] = 0;
    }
  }
}
