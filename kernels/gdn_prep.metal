// What GatedDeltaNet's recurrence reads, one head of one row per threadgroup of DK threads (a channel each), rows
// in parallel: the causal depthwise conv over the q | k | v projections (tap k of a channel reads its input
// TAPS - 1 - k tokens back: a row of this forward or, before it, of `state`, the last TAPS - 1 inputs) and silu;
// q and k l2-normed, q also / sqrt(DK); and per value head the state's log decay a softplus(alpha + dt) and the
// write strength sigmoid(beta), `gb` = log decay [NV] | strength [NV]. A row of `qkvz` is q [NK DK] | k [NK DK] |
// v [NV DK] | z, XS halfs; of `gin` the first three, CH halfs. Macros: NK, NV, DK, CH, TAPS, XS.
#include "model.h"

kernel void gdn_prep(const device half *qkvz [[buffer(0)]], const device float *w [[buffer(1)]],
                     const device float *state [[buffer(2)]], const device float *ba [[buffer(3)]],
                     const device float *a [[buffer(4)]], const device float *dt [[buffer(5)]],
                     device half *gin [[buffer(6)]], device float *gb [[buffer(7)]],
                     const device Ctl *ctl [[buffer(8)]],
                     uint3 group [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint sgs [[simdgroups_per_threadgroup]]) {
    const uint h = group.x;
    const uint m = group.y;
    if (m >= ctl->n) return;
    const uint c = h * DK + j;
    float v = 0;
    for (uint k = 0; k < TAPS; k++) {
        const uint back = TAPS - 1 - k;
        v += w[c * TAPS + k] * (back <= m ? qkvz[size_t(m - back) * XS + c] : state[c * (TAPS - 1) + TAPS - 1 + m - back]);
    }
    v = silu(v);
    threadgroup float part[DK / 32];
    if (h < 2 * NK) {
        v *= rsqrt(group_sum(v * v, part, lane, sg, sgs) + 1e-6f);
        if (h < NK) v *= rsqrt(float(DK));
    } else if (j == 0) {
        const uint t = h - 2 * NK;
        const float rate = ba[m * 2 * NV + NV + t] + dt[t];
        gb[m * 2 * NV + t] = a[t] * (rate > 20.0f ? rate : log(1.0f + exp(rate)));
        gb[m * 2 * NV + NV + t] = sigmoid(ba[m * 2 * NV + t]);
    }
    gin[size_t(m) * CH + c] = half(v);
}
