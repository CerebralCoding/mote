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
#include "matvec.h"
    const uint i = mv_first / RPT;
    if (lid != 0 || i >= DIM) return;
    for (uint m = 0; m < M; m++) {
        float v = 0;
        for (uint s = 0; s < HC; s++) v += sigmoid(sum[s][m]) * hn[(m * HC + s) * DIM + i];
        out[m * DIM + i] = v / HC;
    }
}
