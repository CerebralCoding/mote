// GatedDeltaNet's recurrence over a forward's rows on the matrix units, C tokens at a time, in llama.cpp's tiled
// head order: value head t pairs with key head t % NK. Per token, with S the head's [value dim][key dim] state and
// gdn_prep's q, k, v, log decay g and strength b:
//   S *= exp(g);  u = b (v - S k);  S += u k^T;  o = S q
// Over a block of tokens with rows K, Q, V, the state S0 ahead of it and G_i the sum of g up to token i:
//   A_ij = b_i exp(G_i - G_j) k_i.k_j (j < i)        B_ij = exp(G_i - G_j) q_i.k_j (j <= i)
//   (I + A) U = diag(b) (V - diag(exp G) K S0^T)     by forward substitution
//   O = diag(exp G) Q S0^T + B U                     S = exp(G_last) S0 + U'^T K,  U'_j = exp(G_last - G_j) u_j
// The decays enter as exp of a difference only, at most 1: their products and quotients overflow.
// Each value head is split across 4 threadgroups of 32 value dims each (256 threads, 8 simdgroups): 128
// threadgroups per layer saturate wide GPUs (M5 Ultra's 80 cores) and give each slice contiguous cache lines in
// `work`. `gin` is gdn_prep's q | k | v, halfs, `state` [NV][value dim][key dim], `kept` a copy ahead of row
// ctl->keep, `out` [row][NV][DK]. `work` holds per-slice contiguous S as halfs [NV][DK][DK], U and U' as halfs
// [NV][4][2][C][32], and the right sides as floats [NV][4][C][32]. Macros: NK, NV, DK (128), CH, RUN (model.h).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "model.h"
using namespace mpp::tensor_ops;

#if DK != 128
#error the simdgroups' parts are laid out for a state of 128 x 128
#endif
#define C 64
#define VD 32
#define VSLICES (DK / VD)
// A lane's runs of a 32 x 32 tile.
#define R32 (32 / RUN)

// The block from row M0, its rows [LO, HI) live: its running log decays, their exps, each token's decay to the
// block's end and strength.
#define LIVE(r, LO, HI) ((r) >= (LO) && (r) < (HI))
#define STAGE(M0, LO, HI) \
    if (tid < C) { \
        const bool live_ = LIVE((M0) + tid, LO, HI); \
        const float lo_ = LIVE((M0) + lane, LO, HI) ? gb[size_t((M0) + lane) * 2 * NV + t] : 0.0f; \
        const float hi_ = LIVE((M0) + 32 + lane, LO, HI) ? gb[size_t((M0) + 32 + lane) * 2 * NV + t] : 0.0f; \
        const float all_ = simd_sum(lo_) + simd_sum(hi_); \
        const float g_ = sg == 0 ? simd_prefix_inclusive_sum(lo_) : simd_sum(lo_) + simd_prefix_inclusive_sum(hi_); \
        gs[tid] = g_; \
        gam[tid] = exp(g_); \
        wl[tid] = live_ ? exp(all_ - g_) : 0.0f; \
        bs[tid] = live_ ? gb[size_t((M0) + tid) * 2 * NV + NV + t] : 0.0f; \
    }

kernel void gdn_scan(const device half *gin [[buffer(0)]], const device float *gb [[buffer(1)]],
                     device float *state [[buffer(2)]], device float *out [[buffer(3)]],
                     const device Ctl *ctl [[buffer(4)]], device float *kept [[buffer(5)]],
                     device half *work [[buffer(6)]],
                     uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint vs = group.x;
    const uint v0 = vs * VD;
    const uint t = group.y;
    const uint key = t % NK;
    const uint n = ctl->n;
    const uint keep = ctl->keep;
    const int rows = int((n + C - 1) / C * C);
    // am[j][i] = A[i][j]: a column of A in a row.
    threadgroup float am[C][C];
    threadgroup half bm[C][C];
    threadgroup float gs[C];
    threadgroup float bs[C];
    threadgroup float gam[C];
    threadgroup float wl[C];

    // This simdgroup's parts (8 simdgroups total):
    //   0-3: own the 4 32x32 tiles of S[v0..v0+32, 0..128] (ck = sg), compute A (32x32 tiles), and update S.
    //   4-7: compute B (32x32 tiles); 1 & 5 (whose upper-right A/B tiles are zero) compute P = K S^T;
    //        6-7 compute R = Q S^T and then O = R + B U.
    const bool holds = sg < 4;
    const uint ck = sg;
    const uint rb = (sg % 4) / 2, ch = sg % 2;
    // The substitution: a value dim of this slice per eight threads, 8 tokens each (32 * 8 = 256 threads).
    const uint q = tid % 8, vd = tid / 8;

    const int kcol = int((NK + key) * DK), qcol = int(key * DK), vcol = int((2 * NK + t) * DK + v0);
    const size_t sid = size_t(t) * VSLICES + vs;
    device float *st = state + (size_t(t) * DK + v0) * DK;
    device float *kt = kept + (size_t(t) * DK + v0) * DK;
    device half *sht = work + (size_t(t) * DK + v0) * DK;
    device half *u0 = work + size_t(NV) * DK * DK + sid * 2 * C * VD;
    device half *u1 = u0 + C * VD;
    device float *rt = (device float *)(work + size_t(NV) * (DK + 2 * C) * DK) + sid * C * VD;

    tensor<device half, dextents<int, 2>, tensor_inline> G((device half *)gin, dextents<int, 2>(CH, rows));
    tensor<device half, dextents<int, 2>, tensor_inline> SH(sht, dextents<int, 2>(DK, VD));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> BM((threadgroup half *)bm, dextents<int, 2>(C, C));
    tensor<device half, dextents<int, 2>, tensor_inline> U0(u0, dextents<int, 2>(VD, C));
    tensor<device half, dextents<int, 2>, tensor_inline> U1(u1, dextents<int, 2>(VD, C));

    constexpr auto d1 = matmul2d_descriptor(32, 32, DK, false, true, true);
    constexpr auto d3 = matmul2d_descriptor(32, 32, C, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d4 = matmul2d_descriptor(32, 32, C, true, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroup> op1;
    matmul2d<d3, execution_simdgroup> op3;
    matmul2d<d4, execution_simdgroup> op4;

    auto l3 = BM.slice<C, 32>(0, 0);
    auto r3 = U0.slice<32, C>(0, 0);
    auto l4 = U1.slice<32, C>(0, 0);
    auto r4 = G.slice<32, C>(0, 0);
    auto cp = op3.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l3)>, metal::remove_addrspace_t<decltype(r3)>, float>();
    auto cs = op4.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l4)>, metal::remove_addrspace_t<decltype(r4)>, float>();

    uint row32[R32], col32[R32];
    for (uint g = 0; g < R32; g++) {
        const auto at = cs.get_multidimensional_index(RUN * g);
        col32[g] = uint(at[0]);
        row32[g] = uint(at[1]);
    }

    if (holds) for (uint g = 0; g < R32; g++) {
        const uint at = row32[g] * DK + 32 * ck + col32[g];
        const FR s = *(const device FR *)(st + at);
        SETR(cs, g, s)
        *(device HR *)(sht + at) = HR(s);
    }
    // This pass's block and its live rows [lo, hi).
    uint m0 = 0, lo = 0, hi = min(uint(C), keep);
    STAGE(0, lo, hi)
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    while (lo < n) {
        const float last = gam[C - 1];
        if (holds && lo == keep) for (uint g = 0; g < R32; g++) {
            *(device FR *)(kt + row32[g] * DK + 32 * ck + col32[g]) = GETR(cs, g);
        }
        // Phase 1a: A (sg 0..3) and B (sg 4..7). The upper-right tile (rb == 0 && ch == 1) is strictly zero.
        if (rb == 0 && ch == 1) {
            for (uint g = 0; g < R32; g++) {
                const uint r = row32[g], j = 32 + col32[g];
                if (holds) {
                    for (uint e = 0; e < RUN; e++) am[j + e][r] = 0.0f;
                } else {
                    *(threadgroup HR *)&bm[r][j] = HR(0.0h);
                }
            }
        } else {
            auto ta = G.slice<DK, 32>(holds ? kcol : qcol, int(m0 + 32 * rb));
            auto tk = G.slice<DK, 32>(kcol, int(m0 + 32 * ch));
            op1.run(ta, tk, cp);
            for (uint g = 0; g < R32; g++) {
                const uint r = 32 * rb + row32[g], j = 32 * ch + col32[g];
                const FR w = exp(gs[r] - *(const threadgroup FR *)&gs[j]) * GETR(cp, g);
                const UR js = j + RUN_IOTA;
                if (holds) {
                    const FR a = select(FR(0.0f), bs[r] * w, js < r);
                    for (uint e = 0; e < RUN; e++) am[j + e][r] = a[e];
                } else {
                    *(threadgroup HR *)&bm[r][j] = HR(select(FR(0.0f), w, js <= r));
                }
            }
        }
        // Phase 1b: P = K S^T on sg 1 and 5 (whose A/B tiles were zero), R = Q S^T on sg 6 and 7 (kept in cp).
        if (sg == 1 || sg == 5) {
            const uint rh = sg == 1 ? 0 : 1;
            auto ta = G.slice<DK, 32>(kcol, int(m0 + 32 * rh));
            auto tb = SH.slice<DK, 32>(0, 0);
            op1.run(ta, tb, cp);
            for (uint g = 0; g < R32; g++) {
                const uint r = 32 * rh + row32[g], d = col32[g];
                const FR p = gam[r] * GETR(cp, g);
                const FR v = FR(*(const device HR *)(gin + size_t(m0 + r) * CH + vcol + d));
                *(device FR *)(rt + r * VD + d) = bs[r] * (v - p);
            }
        } else if (sg >= 6) {
            const uint rh = sg - 6;
            auto ta = G.slice<DK, 32>(qcol, int(m0 + 32 * rh));
            auto tb = SH.slice<DK, 32>(0, 0);
            op1.run(ta, tb, cp);
            for (uint g = 0; g < R32; g++) {
                const uint r = 32 * rh + row32[g];
                SETR(cp, g, gam[r] * GETR(cp, g))
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // The substitution: token j's u, final after step j - 1, leaves the tokens after it. The lanes of a value
        // dim share a simdgroup, so a step waits on a shuffle, not on memory.
        float4 u[2];
        for (uint w = 0; w < 2; w++) {
            const device float *from = rt + (8 * q + 4 * w) * VD + vd;
            u[w] = float4(from[0], from[VD], from[2 * VD], from[3 * VD]);
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < C - 1; j++) {
            const float uj = simd_shuffle(u[j % 8 / 4][j % 4], ushort((lane & ~7u) | (j / 8)));
            const threadgroup float4 *a4 = (const threadgroup float4 *)&am[j][8 * q];
            u[0] -= a4[0] * uj;
            u[1] -= a4[1] * uj;
        }
        for (uint w = 0; w < 2; w++) {
            const uint i = 8 * q + 4 * w;
            const half4 plain = half4(u[w]);
            const half4 aged = half4(u[w] * *(const threadgroup float4 *)&wl[i]);
            for (uint e = 0; e < 4; e++) {
                u0[(i + e) * VD + vd] = plain[e];
                u1[(i + e) * VD + vd] = aged[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        if (sg >= 6) {
            const uint rh = sg - 6;
            auto tl = BM.slice<C, 32>(0, int(32 * rh));
            auto tr = U0.slice<32, C>(0, 0);
            op3.run(tl, tr, cp);
            for (uint g = 0; g < R32; g++) {
                const uint r = m0 + 32 * rh + row32[g];
                if (LIVE(r, lo, hi)) *(device FR *)(out + (size_t(r) * NV + t) * DK + v0 + col32[g]) = GETR(cp, g);
            }
        }
        if (holds) {
            auto tl = U1.slice<32, C>(0, 0);
            auto tr = G.slice<32, C>(kcol + int(32 * ck), int(m0));
            for (uint16_t i = 0; i < cs.get_capacity(); i++) cs[i] *= last;
            op4.run(tl, tr, cs);
            for (uint g = 0; g < R32; g++) *(device HR *)(sht + row32[g] * DK + 32 * ck + col32[g]) = HR(GETR(cs, g));
        }
        // The block's second pass after a keep inside it, else the next block.
        if (hi % C != 0 && hi < n) {
            lo = hi;
            hi = min(m0 + C, n);
        } else {
            m0 += C;
            lo = m0;
            hi = min(m0 + C, keep > m0 ? keep : n);
        }
        if (lo < n) STAGE(m0, lo, hi)
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    if (holds) for (uint g = 0; g < R32; g++) *(device FR *)(st + row32[g] * DK + 32 * ck + col32[g]) = GETR(cs, g);
}
