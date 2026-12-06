// Reduces SK split-K float partial tiles [SK, rows, N] into out[rows, N] in deterministic order 0..SK-1,
// applying ACT (0 none, 1 hc, 2 swiglu) and converting to OT (float or half). Four outputs per thread.
// Macros: N, SK, ACT, HC, LOW, HOUT, PER.
#include "model.h"

#if HOUT
typedef half4 OT4;
#else
typedef float4 OT4;
#endif

kernel void gemm_reduce(const device float *part [[buffer(0)]], device OT4 *out [[buffer(1)]],
#if ACT == 2
                        const device float *aux [[buffer(2)]],
#endif
                        const device Ctl *ctl [[buffer(3)]], uint3 t [[thread_position_in_grid]]) {
    const uint rows = ctl->n * PER;
    const uint m = t.y;
    const uint n4 = t.x;
    const uint n = n4 * 4;
    if (m >= rows || n >= N) return;
    const size_t stride = size_t(rows) * (N / 4);
    const size_t off = size_t(m) * (N / 4) + n4;
    const device float4 *p = (const device float4 *)part;
    float4 v = 0;
    for (uint s = 0; s < SK; s++) v += p[s * stride + off];
#if ACT == 1
    const uint4 ns = uint4(n, n + 1, n + 2, n + 3);
    const float4 scaled = v / float(HC);
    const float4 sig = sigmoid(scaled);
    v = select(2.0f * sig, scaled * sig, ns < uint(LOW));
#elif ACT == 2
    const float4 g = ((const device float4 *)aux)[off];
    v *= g * sigmoid(g);
#endif
    out[off] = OT4(v);
}
