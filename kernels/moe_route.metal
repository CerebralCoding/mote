// An MoE block's routing, one row per threadgroup of N PARTS threads: the PICKS largest of the N router logits (the
// lower index on a tie, as torch.topk) with their softmax weights among themselves, which is the reference's top-k
// of the full softmax renormalized; and the shared expert's gate, sigmoid(x . wg). A logit has PARTS threads, each
// counting those ahead of it in its share of the others: a thread's time is its loads one after another.
// Macros: N, PICKS, DIM, PARTS.
#include "model.h"

struct Pick {
    uint id;
    float weight;
};

kernel void moe_route(const device float *logits [[buffer(0)]], device Pick *pick [[buffer(1)]],
                      const device float *x [[buffer(2)]], const device float *wg [[buffer(3)]],
                      device float *shared_gate [[buffer(4)]],
                      uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint m = group.x;
    const device float *l = logits + m * N;
    threadgroup float top[PICKS];
    threadgroup uint id[PICKS];
    threadgroup uint ahead[PARTS][N];
    threadgroup float part[N * PARTS / 32];
    const uint e = tid % N;
    const uint p = tid / N;
    const float mine = l[e];
    uint4 count = 0;
    for (uint j = p * (N / PARTS); j < (p + 1) * (N / PARTS); j += 4) {
        const float4 v = *(const device float4 *)(l + j);
        count += select(uint4(0), uint4(1), (v > mine) | ((v == mine) & (j + uint4(0, 1, 2, 3) < uint4(e))));
    }
    ahead[p][e] = count.x + count.y + count.z + count.w;
    float dot = 0;
    for (uint i = tid; i < DIM; i += N * PARTS) dot += x[m * DIM + i] * wg[i];
    dot = simd_sum(dot);
    if (lane == 0) part[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p == 0) {
        uint rank = 0;
        for (uint q = 0; q < PARTS; q++) rank += ahead[q][e];
        if (rank < PICKS) {
            top[rank] = mine;
            id[rank] = e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < PICKS) {
        float total = 0;
        for (uint k = 0; k < PICKS; k++) total += exp(top[k] - top[0]);
        pick[m * PICKS + tid] = Pick{id[tid], exp(top[tid] - top[0]) / total};
    }
    if (tid == 0) {
        float d = 0;
        for (uint g = 0; g < N * PARTS / 32; g++) d += part[g];
        shared_gate[m] = sigmoid(d);
    }
}
