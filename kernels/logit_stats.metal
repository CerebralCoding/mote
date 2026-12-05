// The logits a chunk at a time, one chunk per thread: its maximum and the sum of exp(x - maximum). The host finds
// the top tokens from the maxima (reading only chunks that can hold one) and the log-sum-exp from the sums.
// Macros: VOCAB, CHUNK.
#include "model.h"

kernel void logit_stats(const device float *logits [[buffer(0)]], device float2 *stats [[buffer(1)]],
                        uint3 t [[thread_position_in_grid]]) {
    const uint chunks = (VOCAB + CHUNK - 1) / CHUNK;
    const uint c = t.x;
    const uint m = t.y;
    if (c >= chunks) return;
    const device float *x = logits + size_t(m) * VOCAB + c * CHUNK;
    const uint n = min(uint(CHUNK), VOCAB - c * CHUNK);
    float best = x[0];
    for (uint i = 1; i < n; i++) best = max(best, x[i]);
    float total = 0;
    for (uint i = 0; i < n; i++) total += exp(x[i] - best);
    stats[m * chunks + c] = float2(best, total);
}
