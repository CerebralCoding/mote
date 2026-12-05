// Attention's inputs, one head of one row per threadgroup of HD threads. Groups 0..HEADS are the query heads:
// RMS norm times w, rope, into `q` (halfs under HALF, for the chunk family's tile). The next KV are the key heads: the same, appended to the key cache at the
// row's position. The last KV are the value heads, appended as they are. A row of `qg` is per head the query then
// its output gate; the caches are [token][KVS halfs] with this layer's KV * HD at the bound offset.
// Rope turns dims (i, i + ROPE / 2) of the first ROPE by the row's angle i. KEYS: the grid starts at the key
// heads, for a history nothing queries yet. Macros: HEADS, KV, HD, ROPE, KVS, HALF, KEYS.
#include "model.h"

#if HALF
#define QT half
#else
#define QT float
#endif

kernel void attn_prep(const device float *qg [[buffer(0)]], const device float *kraw [[buffer(1)]],
                      const device float *vraw [[buffer(2)]], const device float *qw [[buffer(3)]],
                      const device float *kw [[buffer(4)]], device QT *q [[buffer(5)]],
                      device half *kc [[buffer(6)]], device half *vc [[buffer(7)]],
                      const device Ctl *ctl [[buffer(8)]],
                      uint3 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint u = group.x + KEYS * HEADS;
    const uint m = group.y;
    if (m >= ctl->n) return;
    const size_t at = size_t(ctl->pos + m) * KVS;
    if (u >= HEADS + KV) {
        const uint h = u - HEADS - KV;
        vc[at + h * HD + d] = half(vraw[(m * KV + h) * HD + d]);
        return;
    }
    const bool query = u < HEADS;
    const device float *x = query ? qg + (m * HEADS + u) * 2 * HD : kraw + (m * KV + u - HEADS) * HD;
    const device float *w = query ? qw : kw;
    threadgroup float part[HD / 32];
    const float sq = simd_sum(x[d] * x[d]);
    if (lane == 0) part[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint g = 0; g < HD / 32; g++) total += part[g];
    const float scale = rsqrt(total / HD + EPS);
    float v = x[d] * scale * w[d];
    if (d < ROPE) {
        const bool hi = d >= ROPE / 2;
        const uint pair = hi ? d - ROPE / 2 : d + ROPE / 2;
        const float other = x[pair] * scale * w[pair];
        const float c = ctl->cos[m][d % (ROPE / 2)];
        const float s = ctl->sin[m][d % (ROPE / 2)];
        v = hi ? v * c + other * s : v * c - other * s;
    }
    if (query) q[(m * HEADS + u) * HD + d] = QT(v);
    else kc[at + (u - HEADS) * HD + d] = half(v);
}
