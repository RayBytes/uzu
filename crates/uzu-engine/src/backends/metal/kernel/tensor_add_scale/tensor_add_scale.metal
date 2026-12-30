#include <metal_stdlib>
#include "../common/dsl.h"
#include "../common/vector_access.h"

#define ELEMENTS_PER_THREAD 4

template <typename T>
VARIANTS(T, float, half, bfloat)
PUBLIC KERNEL(TensorAddScale)(
    const device T* input OPTIONAL(!in_place),
    const device T* bias OPTIONAL(has_bias),
    device T* output,
    constant uint& num_cols,
    constant uint& length,
    constant float& scale,
    const uint position AXIS(length.div_ceil(ELEMENTS_PER_THREAD), 32),
    const bool in_place SPECIALIZE,
    const bool has_bias SPECIALIZE
) {
  if (in_place) {
    input = output;
  }
  const uint first = position * ELEMENTS_PER_THREAD;
  // The final vector and any vector straddling a bias row need scalar access.
  if (length - first < ELEMENTS_PER_THREAD || (has_bias && num_cols - first % num_cols < ELEMENTS_PER_THREAD)) {
    for (uint j = 0; j < min(4u, length - first); ++j) {
      const uint i = first + j;
      output[i] = T((float(input[i]) + (has_bias ? float(bias[i % num_cols]) : 0.0f)) * scale);
    }
    return;
  }
  float4 value = float4(load_vec4(input + first));
  if (has_bias) {
    value += float4(load_vec4(bias + first % num_cols));
  }
  store_vec4(output + first, value * scale);
}
