// The logits a chunk at a time, one chunk per simdgroup: its maximum and the sum of exp(x - maximum). The host finds
// the top tokens from the maxima (reading only chunks that can hold one) and the log-sum-exp from the sums.
// Macros: VOCAB, CHUNK.
#include "model.h"

kernel void logit_stats(const device float *logits [[buffer(0)]], device float2 *stats [[buffer(1)]],
                        uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint chunks = (VOCAB + CHUNK - 1) / CHUNK;
    const uint c = g.x * 2 + sg;
    const uint m = g.y;
    if (c >= chunks) return;
    const device float *x = logits + size_t(m) * VOCAB + c * CHUNK;
    const uint n = min(uint(CHUNK), VOCAB - c * CHUNK);
    float best = -INFINITY;
    for (uint i = lane; i < n; i += 32) best = max(best, x[i]);
    best = simd_max(best);
    float total = 0;
    for (uint i = lane; i < n; i += 32) total += exp(x[i] - best);
    total = simd_sum(total);
    if (lane == 0) stats[m * chunks + c] = float2(best, total);
}
