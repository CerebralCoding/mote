// A hyper-connection's read: out[m][i] = mean over the HC streams s of sigmoid(a[m] . up[s * DIM + i]) *
// hn[m][s * DIM + i], with `a` the low-rank activations (rows XS apart) and `hn` the normed streams. When
// HC * (K / UNIT) divides 32, a simdgroup packs 32 / (HC * (K / UNIT)) outputs in parallel; for wide row batches
// (HC_STAGE = 1, M >= 3) `a` is staged once in threadgroup memory and reused across HC_R outputs.
// Macros: TY, K (the low rank), N (HC * DIM), M, XS, COLS, HC, DIM, HC_STAGE, HC_R.
#include "quant.h"
#include "model.h"

#define RPT HC
#define MV_ROWS M
#define MV_W w
#define MV_X a
#define MV_ROW(j) (mv_first / RPT + (j) * DIM)

#ifndef HC_STAGE
#define HC_STAGE 0
#endif
#ifndef HC_R
#define HC_R 1
#endif

#if HC_STAGE
template <uint ROWS, uint K4>
struct GgDotTg {
    const threadgroup float4 *x;
    float4 acc[ROWS];
    void emit(uint i, float4 v) {
        for (uint m = 0; m < ROWS; m++) acc[m] += v * x[m * K4 + i];
    }
};
#endif

kernel void hc_mix(const device uint8_t *w [[buffer(0)]], const device float *a [[buffer(1)]],
                   const device float *hn [[buffer(2)]], device float *out [[buffer(3)]], GG_ARGS) {
    GG_STAGE
#if (HC * (K / UNIT)) <= 32 && (32 % (HC * (K / UNIT))) == 0 && ((K / UNIT) & ((K / UNIT) - 1)) == 0 && (HC & (HC - 1)) == 0
    constexpr uint mv_units = K / UNIT;
    constexpr uint group_lanes = HC * mv_units;
    constexpr uint per_sg = 32 / group_lanes;
    const uint lid = thread_index_in_simdgroup;
    const uint slot = lid / group_lanes;
    const uint rem = lid % group_lanes;
    const uint s = rem / mv_units;
    const uint u = rem % mv_units;
#if HC_STAGE
    constexpr uint k4 = K / 4;
    const uint tid = thread_index_in_threadgroup;
    const uint tgs = simdgroups_per_threadgroup * 32;
    threadgroup float4 ash[M][k4];
    for (uint m = 0; m < M; m++) {
        const device float *am = a + m * XS;
        for (uint c = tid; c < k4; c += tgs) ash[m][c] = *(const device float4 *)(am + 4 * c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * (HC_R * per_sg) + slot;
    for (uint r = 0; r < HC_R; r++) {
        const uint i = base + r * per_sg;
        if (i >= DIM) break;
        GgDotTg<M, k4> o = {&ash[0][0] + u * (UNIT / 4), {0}};
        DEQ_AT(w, i + s * DIM, u / UPB, u % UPB, o);
        for (uint m = 0; m < M; m++) {
            float dot = o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
            for (uint off = 1; off < mv_units; off <<= 1) dot += simd_shuffle_xor(dot, ushort(off));
            float v = u == 0 ? sigmoid(dot) * hn[(m * HC + s) * DIM + i] : 0.0f;
            for (uint off = mv_units; off < group_lanes; off <<= 1) v += simd_shuffle_xor(v, ushort(off));
            if (rem == 0) out[m * DIM + i] = v / HC;
        }
    }
#else
    const uint i = (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * per_sg + slot;
    if (i >= DIM) return;
    GgDot<float, M, XS> o = {a + u * UNIT, {0}};
    DEQ_AT(w, i + s * DIM, u / UPB, u % UPB, o);
    for (uint m = 0; m < M; m++) {
        float dot = o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
        for (uint off = 1; off < mv_units; off <<= 1) dot += simd_shuffle_xor(dot, ushort(off));
        float v = u == 0 ? sigmoid(dot) * hn[(m * HC + s) * DIM + i] : 0.0f;
        for (uint off = mv_units; off < group_lanes; off <<= 1) v += simd_shuffle_xor(v, ushort(off));
        if (rem == 0) out[m * DIM + i] = v / HC;
    }
#endif
#else
#include "matvec.h"
    const uint i = mv_first / RPT;
    if (lid != 0 || i >= DIM) return;
    for (uint m = 0; m < M; m++) {
        float v = 0;
        for (uint s = 0; s < HC; s++) v += sigmoid(sum[s][m]) * hn[(m * HC + s) * DIM + i];
        out[m * DIM + i] = v / HC;
    }
#endif
}
