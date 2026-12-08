// QSA's score of one block for one row per simdgroup: the sum over the indexer's heads of relu(q . key) / sqrt(ID).
// A lane holds its slice of every head's q in registers and reads a block's key once, coalesced; a threadgroup of
// SGS simdgroups takes SGS * BPS blocks, a simdgroup BPS of them in turn. `scores` rows are SCAP wide.
// Macros: IH, ID, RATIO, IKS, SCAP, SGS, BPS.
#include "model.h"

kernel void qsa_score(const device float *q [[buffer(0)]], const device half *blocks [[buffer(1)]],
                      device float *scores [[buffer(2)]], const device Ctl *ctl [[buffer(3)]],
                      uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint m = group.y;
    if (m >= ctl->n) return;
    const uint count = (ctl->pos + m + 1) / RATIO;
    constexpr uint C = (ID / 4 + 31) / 32;
    float4 qv[IH][C];
    for (uint h = 0; h < IH; h++) {
        for (uint c = 0; c < C; c++) {
            const uint d4 = c * 32 + lane;
            qv[h][c] = d4 * 4 < ID ? *(const device float4 *)(q + (m * IH + h) * ID + 4 * d4) : 0.0f;
        }
    }
    for (uint j = 0; j < BPS; j++) {
        const uint b = (group.x * SGS + sg) * BPS + j;
        if (b >= count) return;
        const device half *k = blocks + size_t(b) * IKS;
        float4 acc[IH] = {0};
        for (uint c = 0; c < C; c++) {
            const uint d4 = c * 32 + lane;
            if (d4 * 4 >= ID) break;
            const float4 kv = float4(*(const device half4 *)(k + 4 * d4));
            for (uint h = 0; h < IH; h++) acc[h] += kv * qv[h][c];
        }
        float total = 0;
        for (uint h = 0; h < IH; h++) total += max(simd_sum(acc[h].x + acc[h].y + acc[h].z + acc[h].w), 0.0f);
        // abs: a sum of relus is never below zero, and qsa_select orders scores by their bits, where -0 would lead.
        if (lane == 0) scores[size_t(m) * SCAP + b] = abs(total) * rsqrt(float(ID));
    }
}
