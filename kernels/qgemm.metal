// out[rows, N] = act(a[rows, K] w[N, K]^T) straight off the blocks where there are no matrix units: gemm.metal
// without its dequant pass, on simd_mm.h's tile. `a` holds the rows as halfs. Threadgroup (g, t) is rows t TR on by
// weight rows g WR on. Macros: TY, K, N, TR, NK, HC, LOW, ACT (0 to 2, gemm's), HOUT and PER as gemm's.
#define UNIT32 1
#include "quant.h"
#include "model.h"

#define WR 64

#if HOUT
#define OT half
#else
#define OT float
#endif

kernel void qgemm(const device half *a [[buffer(0)]], const device uint8_t *w [[buffer(1)]],
                  device OT *out [[buffer(2)]],
#if ACT == 2
                  const device float *aux [[buffer(3)]],
#endif
                  const device Ctl *ctl [[buffer(4)]], GG_ARGS) {
    GG_STAGE
    const uint tid = thread_index_in_threadgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int rows = int(ctl->n) * PER;
    const int m0 = int(threadgroup_position_in_grid.y) * TR;
    if (m0 >= rows) return;
    const int live = min(TR, rows - m0);
    const uint n0 = threadgroup_position_in_grid.x * WR;
    // A weight row past N decodes the last one: its sums are not stored.
    const device uint8_t *we = w;
    const uint wr = min(n0 + tid % WR, uint(N - 1));
    const uint part = tid / WR;
#define MM_X(r) (a + size_t(m0 + (r)) * K)
#include "simd_mm.h"
    for (uint e = tid; e < uint(live) * WR; e += 128) {
        const uint n = n0 + e % WR;
        if (n >= N) continue;
        const size_t o = size_t(m0 + int(e / WR)) * N + n;
        float v = stg[e];
#if ACT == 1
        v = n < LOW ? silu(v / HC) : 2.0f * sigmoid(v / HC);
#elif ACT == 2
        v *= silu(aux[o]);
#endif
        out[o] = OT(v);
    }
}
