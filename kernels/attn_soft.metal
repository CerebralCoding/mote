// Attention weights of one head of one row per threadgroup, from its scores (attn_score) in place: their softmax
// over the keys the row attends. Threads stride the keys. Macros: HEADS, KV, HD, KVS, PCAP, BUDGET, RATIO.
#include "model.h"

#define SHARE (HEADS / KV)

kernel void attn_soft(device float *p [[buffer(0)]], const device Ctl *ctl [[buffer(1)]],
                      const device uint *sel [[buffer(2)]],
                      uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint3 group_size [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint threads = group_size.x;
    const uint h = group.x;
    const uint m = group.y;
    if (m >= ctl->n) return;
    const uint count = visible(ctl, m, sel).count;
    device float *ph = p + size_t(m * KV + h / SHARE) * PCAP * SHARE + h % SHARE;
    threadgroup float part[32];
    float best = -INFINITY;
    for (uint i = tid; i < count; i += threads) best = max(best, ph[i * SHARE]);
    best = simd_max(best);
    if (lane == 0) part[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sgs; g++) best = max(best, part[g]);
    float total = 0;
    for (uint i = tid; i < count; i += threads) {
        const float e = exp(ph[i * SHARE] - best);
        ph[i * SHARE] = e;
        total += e;
    }
    total = group_sum(total, part, lane, sg, sgs);
    for (uint i = tid; i < count; i += threads) ph[i * SHARE] /= total;
}
