// GatedDeltaNet's recurrence and output gate, one value head per threadgroup of DK threads, in llama.cpp's tiled
// head order: value head t pairs with key head t % NK. Per token, with S the head's [key dim, value dim] state:
//   q, k l2-normed (q also / sqrt(DK));  S *= exp(a softplus(alpha + dt));  delta = (v - S^T k) sigmoid(beta)
//   S += k delta^T;  o = S^T q;  out = w o / rms(o) * sigmoid(z)
// Thread j owns value dim j: its column of S is contiguous (`state` is [NV][value dim][key dim], a slot (model.h
// `cur`) SLOT floats after another). A row of `qkvz` is q [NK DK] | k [NK DK] | v [NV DK] (after the conv) |
// z [NV DK]; `ba` is beta [NV] | alpha [NV]. Macros: NK, NV, DK, XS, SLOTS, SLOT.
#include "model.h"

kernel void gdn_step(const device float *qkvz [[buffer(0)]], const device float *ba [[buffer(1)]],
                     const device float *a [[buffer(2)]], const device float *dt [[buffer(3)]],
                     const device float *w [[buffer(4)]], device float *state [[buffer(5)]],
                     device float *out [[buffer(6)]], const device Ctl *ctl [[buffer(7)]],
                     uint3 group [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint t = group.x;
    threadgroup float part[3][DK / 32];
    device float *slot = state + (size_t(t) * DK + j) * DK;
    for (uint m = 0; m < ctl->n; m++) {
        const device float *col = slot + size_t(m == 0 ? ctl->cur : min(m - 1, uint(SLOTS - 1))) * SLOT;
        device float *next = slot + size_t(min(m, uint(SLOTS - 1))) * SLOT;
        const device float *row = qkvz + m * XS;
        const device float *q = row + (t % NK) * DK;
        const device float *k = row + (NK + t % NK) * DK;
        const float v = row[(2 * NK + t) * DK + j];
        const float z = row[(2 * NK + NV + t) * DK + j];
        float qq = simd_sum(q[j] * q[j]);
        float kk = simd_sum(k[j] * k[j]);
        if (lane == 0) {
            part[0][sg] = qq;
            part[1][sg] = kk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qq = 0;
        kk = 0;
        for (uint g = 0; g < DK / 32; g++) {
            qq += part[0][g];
            kk += part[1][g];
        }
        const float qs = rsqrt(qq + 1e-6f) * rsqrt(float(DK));
        const float ks = rsqrt(kk + 1e-6f);
        const float beta = sigmoid(ba[m * 2 * NV + t]);
        const float rate = ba[m * 2 * NV + NV + t] + dt[t];
        const float decay = exp(a[t] * (rate > 20.0f ? rate : log(1.0f + exp(rate))));
        float mem = 0;
        for (uint i = 0; i < DK; i++) mem += col[i] * k[i];
        const float delta = (v - decay * ks * mem) * beta;
        float o = 0;
        for (uint i = 0; i < DK; i++) {
            const float s = col[i] * decay + k[i] * ks * delta;
            next[i] = s;
            o += s * q[i];
        }
        o *= qs;
        float oo = simd_sum(o * o);
        if (lane == 0) part[2][sg] = oo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        oo = 0;
        for (uint g = 0; g < DK / 32; g++) oo += part[2][g];
        out[(m * NV + t) * DK + j] = w[j] * o * rsqrt(oo / DK + EPS) * sigmoid(z);
    }
}
