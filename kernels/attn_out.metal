// Attention's output before its projection: out[h] = sigmoid(gate[h]) * sum over the keys of p[h][key] v[key],
// the gate being the second half of the head's `qg` row. One threadgroup per DIMS dims of one key-value head of one
// row, its threads striding the keys the row attends: a thread weighs those dims of its keys' values into each
// query head that shares the head. A value's cache line is then read once per DIMS dims, not once per head and
// dim, and a thread walks few keys: its time is its loads, one after another.
// `p` is [row][key-value head][key][query head of it]. Macros: HEADS, KV, HD, KVS, PCAP, BUDGET, RATIO.
#include "model.h"

#define SHARE (HEADS / KV)
#define DIMS 8
#define SUMS (SHARE * DIMS / 4)

kernel void attn_out(const device float *p [[buffer(0)]], const device half *vc [[buffer(1)]],
                     const device float *qg [[buffer(2)]], device float *out [[buffer(3)]],
                     const device Ctl *ctl [[buffer(4)]], const device uint *sel [[buffer(5)]],
                     uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint3 group_size [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint d = group.x * DIMS;
    const uint g = group.y;
    const uint m = group.z;
    if (m >= ctl->n) return;
    const Visible keys = visible(ctl, m, sel);
    const device float *pg = p + size_t(m * KV + g) * PCAP * SHARE;
    const device half *v = vc + g * HD + d;
    float4 acc[SUMS] = {};
    for (uint i = tid; i < keys.count; i += group_size.x) {
        const device half4 *value = (const device half4 *)(v + size_t(keys.token(i)) * KVS);
        const device float *weight = pg + size_t(i) * SHARE;
        for (uint j = 0; j < SHARE; j++) {
            for (uint q = 0; q < DIMS / 4; q++) acc[j * (DIMS / 4) + q] += weight[j] * float4(value[q]);
        }
    }
    threadgroup float4 part[32][SUMS];
    for (uint k = 0; k < SUMS; k++) {
        const float4 total = simd_sum(acc[k]);
        if (lane == 0) part[sg][k] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= SUMS) return;
    float4 total = 0;
    for (uint s = 0; s < sgs; s++) total += part[s][tid];
    const uint at = (m * HEADS + g * SHARE + tid / (DIMS / 4)) * 2 * HD + d + tid % (DIMS / 4) * 4;
    *(device float4 *)(out + (at - (m * HEADS + g * SHARE + tid / (DIMS / 4)) * HD)) = total * sigmoid(*(const device float4 *)(qg + at + HD));
}
