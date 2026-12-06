// A hyper-connection's read: out[m][i] = mean over the HC streams s of sigmoid(a[m] . up[s * DIM + i]) *
// hn[m][s * DIM + i], with `a` the low-rank activations (rows XS apart) and `hn` the normed streams. A simdgroup
// owns one output: its RPT = HC weight rows are that element's row in every stream. Macros: TY, K (the low rank),
// N (HC * DIM), M, XS, COLS.
#include "quant.h"
#include "model.h"

#define RPT HC
#define MV_ROWS M
#define MV_W w
#define MV_X a
#define MV_ROW(j) (mv_first / RPT + (j) * DIM)

kernel void hc_mix(const device uint8_t *w [[buffer(0)]], const device float *a [[buffer(1)]],
                   const device float *hn [[buffer(2)]], device float *out [[buffer(3)]], GG_ARGS) {
    GG_STAGE
#if (HC * (K / UNIT)) == 32 && ((K / UNIT) & ((K / UNIT) - 1)) == 0 && (HC & (HC - 1)) == 0
    const uint lid = thread_index_in_simdgroup;
    const uint i = threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (i >= DIM) return;
    constexpr uint mv_units = K / UNIT;
    const uint s = lid / mv_units;
    const uint u = lid % mv_units;
    GgDot<float, M, XS> o = {a + u * UNIT, {0}};
    DEQ_AT(w, i + s * DIM, u / UPB, u % UPB, o);
    for (uint m = 0; m < M; m++) {
        float dot = o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
        for (uint off = 1; off < mv_units; off <<= 1) dot += simd_shuffle_xor(dot, ushort(off));
        float v = u == 0 ? sigmoid(dot) * hn[(m * HC + s) * DIM + i] : 0.0f;
        for (uint off = mv_units; off < 32; off <<= 1) v += simd_shuffle_xor(v, ushort(off));
        if (lid == 0) out[m * DIM + i] = v / HC;
    }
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
