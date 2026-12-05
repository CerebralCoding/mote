// The streams between two blocks, one stream of one row per threadgroup. ADD: h += y * inj, the block's output
// into every stream by its injection weight (`low` rows hold them after the LOW low-rank values). NORM: hn = h
// RMS-normed over the stream, times w: as halfs under HALF, for the chunk family's matrix units.
// Macros: DIM, HC, ADD, NORM, HALF, XS (the row stride of `low`), LOW.
#include "model.h"

#if HALF
#define HN half
#else
#define HN float
#endif

kernel void hc(device float *h [[buffer(0)]],
#if ADD
               const device float *y [[buffer(1)]], const device float *low [[buffer(2)]],
#endif
#if NORM
               const device float *w [[buffer(3)]], device HN *hn [[buffer(4)]],
#endif
               uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
               uint3 group_size [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint threads = group_size.x;
    const uint s = group.x;
    const uint m = group.y;
    device float *hs = h + (m * HC + s) * DIM;
    float sq = 0;
    for (uint i = tid; i < DIM; i += threads) {
#if ADD
        hs[i] += y[m * DIM + i] * low[m * XS + LOW + s];
#endif
        sq += hs[i] * hs[i];
    }
#if NORM
    threadgroup float part[32];
    sq = simd_sum(sq);
    if (lane == 0) part[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint g = 0; g < sgs; g++) total += part[g];
    const float scale = rsqrt(total / DIM + EPS);
    for (uint i = tid; i < DIM; i += threads) hn[(m * HC + s) * DIM + i] = HN(hs[i] * scale * w[s * DIM + i]);
#endif
}
