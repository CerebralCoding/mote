// Attention scores of one key for one row per simdgroup: p[h] = q[h] . k / sqrt(HD) for each query head h that shares
// the key's key-value head, the keys in the order the row attends them (model.h `Visible`). A lane takes every
// 32nd four dims of the dots: the key's cache lines are read once for those heads, and no thread waits on more than
// a few loads, one after another. `p` is [row][key-value head][key][query head of it], PCAP keys a head: as
// attn_soft and attn_out read it. Macros: HEADS, KV, HD, KVS, PCAP, BUDGET, RATIO.
#include "model.h"

#define SHARE (HEADS / KV)

kernel void attn_score(const device float *q [[buffer(0)]], const device half *kc [[buffer(1)]],
                       device float *p [[buffer(2)]], const device Ctl *ctl [[buffer(3)]],
                       const device uint *sel [[buffer(4)]],
                       uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint i = group.x * sgs + sg;
    const uint g = group.y;
    const uint m = group.z;
    if (m >= ctl->n) return;
    const Visible keys = visible(ctl, m, sel);
    if (i >= keys.count) return;
    const device half *k = kc + g * HD + size_t(keys.token(i)) * KVS;
    const device float *qh = q + (m * HEADS + g * SHARE) * HD;
    float acc[SHARE] = {0};
    for (uint d = lane * 4; d < HD; d += 128) {
        const float4 key = float4(*(const device half4 *)(k + d));
        for (uint j = 0; j < SHARE; j++) acc[j] += dot(key, *(const device float4 *)(qh + j * HD + d));
    }
    device float *ph = p + (size_t(m * KV + g) * PCAP + i) * SHARE;
    for (uint j = 0; j < SHARE; j++) {
        const float s = simd_sum(acc[j]);
        if (lane == j) ph[j] = s * rsqrt(float(HD));
    }
}
