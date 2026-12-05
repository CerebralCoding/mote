// GatedDeltaNet's output from its recurrence's: out = w o / rms(o) * sigmoid(z), as the halfs the chunk family's
// linears take, one value head of one row per threadgroup of DK threads. z is the last NV DK halfs of the row's
// `qkvz`. Macros: NK, NV, DK, XS.
#include "model.h"

kernel void gdn_gate(const device float *o [[buffer(0)]], const device half *qkvz [[buffer(1)]],
                     const device float *w [[buffer(2)]], const device Ctl *ctl [[buffer(3)]],
                     device half *out [[buffer(4)]],
                     uint3 group [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint sgs [[simdgroups_per_threadgroup]]) {
    const uint t = group.x;
    const uint m = group.y;
    if (m >= ctl->n) return;
    threadgroup float part[DK / 32];
    const size_t at = (size_t(m) * NV + t) * DK + j;
    const float v = o[at];
    const float total = group_sum(v * v, part, lane, sg, sgs);
    out[at] = half(w[j] * v * rsqrt(total / DK + EPS) * sigmoid(qkvz[size_t(m) * XS + (2 * NK + NV + t) * DK + j]));
}
