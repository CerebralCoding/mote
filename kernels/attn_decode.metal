// Single-pass FlashDecoding attention for the row family (M <= max_rows): replaces attn_score + attn_soft + attn_out
// with one online-softmax kernel per (query head, row), eliminating 20 dispatches/barriers per token and all DRAM
// traffic for the intermediate score matrix `p`.
// Each threadgroup (SGS simdgroups of 32 lanes) owns one query head h of row m: every simdgroup keeps q[h] (HD
// floats = HD/32 floats/lane, pre-scaled by log2(e)/sqrt(HD) so online softmax uses single-instruction exp2) in
// registers and strides visible keys by SGS, then reduces the SGS partial tuples once and applies sigmoid(gate).
// Macros: HEADS, KV, HD, KVS, BUDGET, RATIO, SGS.
#include "model.h"

#define SHARE (HEADS / KV)
#define DPL (HD / 32)
#define VPL (DPL / 4)

kernel void attn_decode(const device float *q [[buffer(0)]], const device half *kc [[buffer(1)]],
                        const device half *vc [[buffer(2)]], const device float *qg [[buffer(3)]],
                        device float *out [[buffer(4)]], const device Ctl *ctl [[buffer(5)]],
                        const device uint *sel [[buffer(6)]],
                        uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint h = group.x;
    const uint m = group.y;
    if (m >= ctl->n) return;
    const uint g = h / SHARE;
    const Visible keys = visible(ctl, m, sel);
    const float scale = rsqrt(float(HD)) * M_LOG2E_F;

    const device float *qh = q + size_t(m * HEADS + h) * HD;
    float4 qr[VPL];
    for (uint v = 0; v < VPL; v++) {
        qr[v] = *(const device float4 *)(qh + (v * 32 + lane) * 4) * scale;
    }

    const device half *kb = kc + g * HD;
    const device half *vb = vc + g * HD;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc[VPL];
    for (uint v = 0; v < VPL; v++) acc[v] = float4(0.0f);

    for (uint i = sg; i < keys.count; i += SGS) {
        const size_t koff = size_t(keys.token(i)) * KVS;
        const device half *kp = kb + koff;
        float dot_s = 0.0f;
        for (uint v = 0; v < VPL; v++) {
            const float4 kv = float4(*(const device half4 *)(kp + (v * 32 + lane) * 4));
            dot_s += dot(qr[v], kv);
        }
        const float score = simd_sum(dot_s);
        const float m_new = max(m_i, score);
        const float alpha = m_i == -INFINITY ? 0.0f : exp2(m_i - m_new);
        const float p = exp2(score - m_new);
        l_i = l_i * alpha + p;
        const device half *vp = vb + koff;
        for (uint v = 0; v < VPL; v++) {
            const float4 vv = float4(*(const device half4 *)(vp + (v * 32 + lane) * 4));
            acc[v] = fma(acc[v], float4(alpha), p * vv);
        }
        m_i = m_new;
    }

    threadgroup float sm[SGS];
    threadgroup float sl[SGS];
    threadgroup float4 so[SGS][VPL][32];
    if (lane == 0) {
        sm[sg] = m_i;
        sl[sg] = l_i;
    }
    for (uint v = 0; v < VPL; v++) so[sg][v][lane] = acc[v];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0) return;

    float m_all = -INFINITY;
    for (uint s = 0; s < SGS; s++) m_all = max(m_all, sm[s]);
    float l_all = 0.0f;
    float4 out_v[VPL];
    for (uint v = 0; v < VPL; v++) out_v[v] = float4(0.0f);
    for (uint s = 0; s < SGS; s++) {
        if (sl[s] == 0.0f) continue;
        const float w = exp2(sm[s] - m_all);
        l_all += sl[s] * w;
        for (uint v = 0; v < VPL; v++) out_v[v] = fma(so[s][v][lane], float4(w), out_v[v]);
    }
    const float inv_l = 1.0f / l_all;
    const device float *gate = qg + (size_t(m * HEADS + h) * 2 + 1) * HD;
    device float *oh = out + size_t(m * HEADS + h) * HD;
    for (uint v = 0; v < VPL; v++) {
        const uint d = (v * 32 + lane) * 4;
        const float4 gv = *(const device float4 *)(gate + d);
        *(device float4 *)(oh + d) = (out_v[v] * inv_l) * sigmoid(gv);
    }
}
