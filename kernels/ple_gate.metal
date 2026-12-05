// The n-gram embedding's gate, one stream of one row per threadgroup. With key the stream's slice of the key
// projection and value the shared value projection:
//   g = (rms(key) wk) . (rms(h) wq) / sqrt(DIM);  g = sign(g) sqrt(max(|g|, 1e-6));  gv = sigmoid(g) value
// `gv` gets the gated value, `gn` (what the conv reads) its RMS norm times wc. Macros: DIM, HC.
#include "model.h"

kernel void ple_gate(const device float *key [[buffer(0)]], const device float *value [[buffer(1)]],
                     const device float *h [[buffer(2)]], const device float *wk [[buffer(3)]],
                     const device float *wq [[buffer(4)]], const device float *wc [[buffer(5)]],
                     device float *gv [[buffer(6)]], device float *gn [[buffer(7)]],
                     const device Ctl *ctl [[buffer(8)]],
                     uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint3 group_size [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint threads = group_size.x;
    const uint s = group.x;
    const uint m = group.y;
    if (m >= ctl->n) return;
    const device float *ks = key + (m * HC + s) * DIM;
    const device float *hs = h + (m * HC + s) * DIM;
    const device float *vm = value + m * DIM;
    threadgroup float part[4][32];
    float kk = 0, hh = 0, vv = 0;
    for (uint i = tid; i < DIM; i += threads) {
        kk += ks[i] * ks[i];
        hh += hs[i] * hs[i];
        vv += vm[i] * vm[i];
    }
    kk = simd_sum(kk);
    hh = simd_sum(hh);
    vv = simd_sum(vv);
    if (lane == 0) {
        part[0][sg] = kk;
        part[1][sg] = hh;
        part[2][sg] = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    kk = 0;
    hh = 0;
    vv = 0;
    for (uint g = 0; g < sgs; g++) {
        kk += part[0][g];
        hh += part[1][g];
        vv += part[2][g];
    }
    float dot = 0;
    for (uint i = tid; i < DIM; i += threads) dot += ks[i] * wk[s * DIM + i] * hs[i] * wq[s * DIM + i];
    dot = simd_sum(dot);
    if (lane == 0) part[3][sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dot = 0;
    for (uint g = 0; g < sgs; g++) dot += part[3][g];
    float gate = dot * rsqrt(kk / DIM + EPS) * rsqrt(hh / DIM + EPS) * rsqrt(float(DIM));
    gate = sign(gate) * sqrt(max(abs(gate), 1e-6f));
    const float open = sigmoid(gate);
    const float scale = rsqrt(open * open * vv / DIM + EPS);
    for (uint i = tid; i < DIM; i += threads) {
        const float v = open * vm[i];
        gv[(m * HC + s) * DIM + i] = v;
        gn[(m * HC + s) * DIM + i] = v * scale * wc[s * DIM + i];
    }
}
