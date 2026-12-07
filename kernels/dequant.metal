// Raw ggml blocks as plain numbers: out[i] for weight i of the tensor read flat (K = its weights).
// For hot dense quant types (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS), 8 or 32 lanes cooperate per block so both
// weight loads and output stores are 100% coalesced across the simdgroup. Other types run one thread per unit.
#if !STAGE
#define GG_NO_STAGE
#endif
#define FLOAT_UNIT 4
#include "quant.h"

#if HALF
#define OUT half
#else
#define OUT float
#endif

kernel void dequant(const device uint8_t *w [[buffer(0)]], device OUT *out [[buffer(1)]], GG_ARGS) {
#if TY == 8
    const uint tid = thread_position_in_grid.x;
    const uint blk = tid >> 3, c = tid & 7;
    if (blk >= K / 32) return;
    const device ushort *h = (const device ushort *)(w + size_t(blk) * 34);
    const float d = float(as_type<half>(h[0]));
    const uint q = uint(h[1 + 2 * c]) | (uint(h[2 + 2 * c]) << 16);
    *(device vec<OUT, 4> *)(out + size_t(blk) * 32 + 4 * c) = vec<OUT, 4>(d * float4(as_type<char4>(q)));
#elif TY == 12 || TY == 13
    const uint tid = thread_position_in_grid.x;
    const uint blk = tid >> 5, j = (tid >> 3) & 3, c = tid & 7;
    if (blk >= K / 256) return;
    const device uint8_t *b = w + size_t(blk) * BB;
    const half2 dm = *(const device half2 *)b;
    const float d = float(dm.x), mn = float(dm.y);
    const device ushort *sc = (const device ushort *)(b + 4);
    const uint j1 = j & 1, jhi = j >> 1;
    const uint sa = sc[j1], sb = sc[j1 + 2], se = sc[j1 + 4];
    const float ds0 = d * float(jhi ? ((se & 15u) | ((sa >> 2) & 48u)) : (sa & 63u));
    const float ds1 = d * float(jhi ? (((se >> 8) & 15u) | ((sa >> 10) & 48u)) : ((sa >> 8) & 63u));
    const float mm0 = mn * float(jhi ? (((se >> 4) & 15u) | ((sb >> 2) & 48u)) : (sb & 63u));
    const float mm1 = mn * float(jhi ? (((se >> 12) & 15u) | ((sb >> 10) & 48u)) : ((sb >> 8) & 63u));
    const device uint *qp = (const device uint *)(b + (TY == 13 ? 48 : 16) + 32 * j);
    const uint4 q = uint4(as_type<uchar4>(qp[c]));
    uint4 lo = q & 0xF, hi = q >> 4;
#if TY == 13
    const uint4 qh = uint4(as_type<uchar4>(((const device uint *)(b + 16))[c])) >> (2 * j);
    lo |= (qh & 1) << 4;
    hi |= ((qh >> 1) & 1) << 4;
#endif
    device OUT *ob = out + size_t(blk) * 256 + 64 * j;
    *(device vec<OUT, 4> *)(ob + 4 * c) = vec<OUT, 4>(ds0 * float4(lo) - mm0);
    *(device vec<OUT, 4> *)(ob + 32 + 4 * c) = vec<OUT, 4>(ds1 * float4(hi) - mm1);
#elif TY == 14
    const uint tid = thread_position_in_grid.x;
    const uint blk = tid >> 5, n = (tid >> 4) & 1, p = (tid >> 3) & 1, c = tid & 7, g = c >> 2;
    if (blk >= K / 256) return;
    const device uint8_t *b = w + size_t(blk) * 210;
    const device ushort *bh = (const device ushort *)b;
    const float d = float(as_type<half>(bh[104]));
    const device ushort *ql = bh + 32 * n;
    const device ushort *qh = bh + 64 + 16 * n;
    const device int8_t *sc = (const device int8_t *)(b + 192 + 8 * n);
    const float dlo = d * float(sc[g + 2 * p]);
    const float dhi = d * float(sc[g + 2 * p + 4]);
    const uint4 q = uint4(as_type<uchar4>(uint(ql[16 * p + 2 * c]) | (uint(ql[16 * p + 2 * c + 1]) << 16)));
    const uint4 h = uint4(as_type<uchar4>(uint(qh[2 * c]) | (uint(qh[2 * c + 1]) << 16))) >> (2 * p);
    device OUT *ob = out + size_t(blk) * 256 + 128 * n;
    *(device vec<OUT, 4> *)(ob + (8 * p + c) * 4) = vec<OUT, 4>(dlo * float4((q & 0xF) | ((h & 3) << 4)) - 32.0f * dlo);
    *(device vec<OUT, 4> *)(ob + (8 * p + 16 + c) * 4) = vec<OUT, 4>(dhi * float4((q >> 4) | (((h >> 4) & 3) << 4)) - 32.0f * dhi);
#elif TY == 23
    const uint tid = thread_position_in_grid.x;
    const uint blk = tid >> 5, ib = (tid >> 2) & 7, c = tid & 3;
    if (blk >= K / 256) return;
    const device uint8_t *b = w + size_t(blk) * 136;
    const uint hdr0 = *(const device uint *)b;
    const uint scales_l = *(const device uint *)(b + 4);
    const uint ls = ((scales_l >> (4 * ib)) & 0xFu) | ((((hdr0 >> 16) >> (2 * ib)) & 3u) << 4);
    const float d = float(as_type<half>(ushort(hdr0))) * float(int(ls) - 32);
    const uchar4 q = as_type<uchar4>(((const device uint *)(b + 8 + 16 * ib))[c]);
    const uchar4 lo = q & 0xF, hi = q >> 4;
    device OUT *ob = out + size_t(blk) * 256 + 32 * ib;
    *(device vec<OUT, 4> *)(ob + 4 * c) = vec<OUT, 4>(d * float4(kvalues_iq4nl[lo.x], kvalues_iq4nl[lo.y], kvalues_iq4nl[lo.z], kvalues_iq4nl[lo.w]));
    *(device vec<OUT, 4> *)(ob + 16 + 4 * c) = vec<OUT, 4>(d * float4(kvalues_iq4nl[hi.x], kvalues_iq4nl[hi.y], kvalues_iq4nl[hi.z], kvalues_iq4nl[hi.w]));
#else
#if STAGE
    GG_STAGE
#endif
    const uint u = thread_position_in_grid.x;
    if (u >= K / UNIT) return;
    GgOut<OUT> o = {out + size_t(u) * UNIT};
    DEQ_AT(w, 0, u / UPB, u % UPB, o);
#endif
}
