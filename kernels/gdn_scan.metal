// GatedDeltaNet's recurrence over a forward's rows on the matrix units, C tokens at a time, in llama.cpp's tiled
// head order: value head t pairs with key head t % NK. Per token, with S the head's [value dim][key dim] state and
// gdn_prep's q, k, v, log decay g and strength b:
//   S *= exp(g);  u = b (v - S k);  S += u k^T;  o = S q
// Over a block of tokens with rows K, Q, V, the state S0 ahead of it and G_i the sum of g up to token i:
//   A_ij = b_i exp(G_i - G_j) k_i.k_j (j < i)        B_ij = exp(G_i - G_j) q_i.k_j (j <= i)
//   (I + A) U = diag(b) (V - diag(exp G) K S0^T)     by forward substitution
//   O = diag(exp G) Q S0^T + B U                     S = exp(G_last) S0 + U'^T K,  U'_j = exp(G_last - G_j) u_j
// The decays enter as exp of a difference only, at most 1: their products and quotients overflow.
// A threadgroup is one value head, 1,024 threads. `gin` is gdn_prep's q | k | v, halfs (the rows from the forward's
// last to its block's end are read too, as tokens of no strength), `state` [NV][value dim][key dim], `kept` a copy
// as it stood ahead of row ctl->keep; `out` [row][NV][DK] (gdn_gate norms and gates it). A keep inside a block splits
// it in two passes, each of the other's tokens of no strength (and its outputs not stored). `work`
// is the operands the matrix units read from memory: S as halfs [NV][DK][DK], then U and U' as halfs
// [NV][2][C][DK], then the right sides, floats [NV][C][DK]. Macros: NK, NV, DK (128), CH, RUN (model.h).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "model.h"
using namespace mpp::tensor_ops;

#if DK != 128
#error the simdgroups' parts are laid out for a state of 128 x 128
#endif
#define C 64
// A lane's runs of a 32 x 32 tile and of a 16 x 32 one.
#define R32 (32 / RUN)
#define R16 (16 / RUN)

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

#if SGS == 8
    // 256-thread (8-simdgroup) path for M1/M2 GPUs whose maxTotalThreadsPerThreadgroup is below 1,024.
    const uint rh = sg / 4, cq = sg % 4;
    const uint rb = sg / 2, ch = sg % 2;
    const uint q = tid % 8, vd0 = tid / 8;

    const int kcol = int((NK + key) * DK), qcol = int(key * DK), vcol = int((2 * NK + t) * DK);
    device float *st = state + size_t(t) * DK * DK;
    device float *kt = kept + size_t(t) * DK * DK;
    device half *sht = work + size_t(t) * DK * DK;
    device half *u0 = work + size_t(NV) * DK * DK + size_t(t) * 2 * C * DK;
    device half *u1 = u0 + C * DK;
    device float *rt = (device float *)(work + size_t(NV) * (DK + 2 * C) * DK) + size_t(t) * C * DK;

    tensor<device half, dextents<int, 2>, tensor_inline> G((device half *)gin, dextents<int, 2>(CH, rows));
    tensor<device half, dextents<int, 2>, tensor_inline> SH(sht, dextents<int, 2>(DK, DK));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> BM((threadgroup half *)bm, dextents<int, 2>(C, C));
    tensor<device half, dextents<int, 2>, tensor_inline> U0(u0, dextents<int, 2>(DK, C));
    tensor<device half, dextents<int, 2>, tensor_inline> U1(u1, dextents<int, 2>(DK, C));

    constexpr auto d1 = matmul2d_descriptor(32, 32, DK, false, true, true);
    constexpr auto d2 = matmul2d_descriptor(16, 32, DK, false, true, true);
    constexpr auto d3 = matmul2d_descriptor(32, 32, C, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d4 = matmul2d_descriptor(32, 32, C, true, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroup> op1;
    matmul2d<d2, execution_simdgroup> op2;
    matmul2d<d3, execution_simdgroup> op3;
    matmul2d<d4, execution_simdgroup> op4;

    auto a1 = G.slice<DK, 32>(0, 0);
    auto a2 = G.slice<DK, 16>(0, 0);
    auto l3 = BM.slice<C, 32>(0, 0);
    auto r3 = U0.slice<32, C>(0, 0);
    auto l4 = U1.slice<32, C>(0, 0);
    auto r4 = G.slice<32, C>(0, 0);
    auto cp = op3.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l3)>, metal::remove_addrspace_t<decltype(r3)>, float>();
    auto cg = op2.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a2)>, metal::remove_addrspace_t<decltype(a1)>, float>();
    auto cs = op4.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l4)>, metal::remove_addrspace_t<decltype(r4)>, float>();

    uint row32[R32], col32[R32], row16[R16], col16[R16];
    for (uint g = 0; g < R32; g++) {
        const auto at = cs.get_multidimensional_index(RUN * g);
        col32[g] = uint(at[0]);
        row32[g] = uint(at[1]);
    }
    for (uint g = 0; g < R16; g++) {
        const auto at = cg.get_multidimensional_index(RUN * g);
        col16[g] = uint(at[0]);
        row16[g] = uint(at[1]);
    }

    for (uint e = tid; e < DK * DK; e += 256) sht[e] = half(st[e]);
    uint m0 = 0, lo = 0, hi = min(uint(C), keep);
    STAGE(0, lo, hi)
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    while (lo < n) {
        const float last = gam[C - 1];
        if (lo == keep) for (uint e = tid; e < DK * DK; e += 256) kt[e] = st[e];
        // P = K S^T
        {
            auto ta = G.slice<DK, 32>(kcol, int(m0 + 32 * rh));
            auto tb = SH.slice<DK, 32>(0, int(32 * cq));
            op1.run(ta, tb, cp);
            for (uint g = 0; g < R32; g++) {
                const uint r = 32 * rh + row32[g], d = 32 * cq + col32[g];
                const FR p = gam[r] * GETR(cp, g);
                const FR v = FR(*(const device HR *)(gin + size_t(m0 + r) * CH + vcol + d));
                *(device FR *)(rt + r * DK + d) = bs[r] * (v - p);
            }
        }
        // A = K K^T and B = Q K^T
        {
            auto tk = G.slice<DK, 32>(kcol, int(m0 + 32 * ch));
            auto ta_k = G.slice<DK, 16>(kcol, int(m0 + 16 * rb));
            op2.run(ta_k, tk, cg);
            for (uint g = 0; g < R16; g++) {
                const uint r = 16 * rb + row16[g], j = 32 * ch + col16[g];
                const FR w = exp(gs[r] - *(const threadgroup FR *)&gs[j]) * GETR(cg, g);
                const UR js = j + RUN_IOTA;
                const FR a = select(FR(0.0f), bs[r] * w, js < r);
                for (uint e = 0; e < RUN; e++) am[j + e][r] = a[e];
            }
            auto ta_q = G.slice<DK, 16>(qcol, int(m0 + 16 * rb));
            op2.run(ta_q, tk, cg);
            for (uint g = 0; g < R16; g++) {
                const uint r = 16 * rb + row16[g], j = 32 * ch + col16[g];
                const FR w = exp(gs[r] - *(const threadgroup FR *)&gs[j]) * GETR(cg, g);
                const UR js = j + RUN_IOTA;
                *(threadgroup HR *)&bm[r][j] = HR(select(FR(0.0f), w, js <= r));
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        for (uint pass = 0; pass < 4; pass++) {
            const uint vd = vd0 + 32 * pass;
            float4 u[2];
            for (uint w = 0; w < 2; w++) {
                const device float *from = rt + (8 * q + 4 * w) * DK + vd;
                u[w] = float4(from[0], from[DK], from[2 * DK], from[3 * DK]);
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
                    u0[(i + e) * DK + vd] = plain[e];
                    u1[(i + e) * DK + vd] = aged[e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        // R = Q S^T + B U
        {
            auto ta = G.slice<DK, 32>(qcol, int(m0 + 32 * rh));
            auto tb = SH.slice<DK, 32>(0, int(32 * cq));
            op1.run(ta, tb, cp);
            for (uint g = 0; g < R32; g++) {
                const uint r = 32 * rh + row32[g];
                SETR(cp, g, gam[r] * GETR(cp, g))
            }
            auto tl = BM.slice<C, 32>(0, int(32 * rh));
            auto tr = U0.slice<32, C>(int(32 * cq), 0);
            op3.run(tl, tr, cp);
            for (uint g = 0; g < R32; g++) {
                const uint r = m0 + 32 * rh + row32[g];
                if (LIVE(r, lo, hi)) *(device FR *)(out + (size_t(r) * NV + t) * DK + 32 * cq + col32[g]) = GETR(cp, g);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        // S = last * S + U'^T K (16 tiles across 8 simdgroups, two passes)
        for (uint p = 0; p < 2; p++) {
            const uint v = 8 * p + sg;
            const uint rv = v / 4, ck = v % 4;
            for (uint g = 0; g < R32; g++) {
                const uint at = (32 * rv + row32[g]) * DK + 32 * ck + col32[g];
                SETR(cs, g, last * *(const device FR *)(st + at))
            }
            auto tl = U1.slice<32, C>(int(32 * rv), 0);
            auto tr = G.slice<32, C>(kcol + int(32 * ck), int(m0));
            op4.run(tl, tr, cs);
            for (uint g = 0; g < R32; g++) {
                const uint at = (32 * rv + row32[g]) * DK + 32 * ck + col32[g];
                const FR s = GETR(cs, g);
                *(device FR *)(st + at) = s;
                *(device HR *)(sht + at) = HR(s);
            }
        }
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
}
#else
    // This simdgroup's parts. 0-15: a tile of S (value dims 32 rv.., key dims 32 ck..). 0-7: a tile of P = K S^T
    // and 16-23 one of R = Q S^T (tokens 32 rh.., value dims 32 cq..). 8-15 and 24-31: 16 rows (16 rb..) by 32
    // columns (32 ch..) of K K^T and Q K^T.
    const bool holds = sg < 16, takes = sg % 16 < 8, reads = sg >= 16;
    const uint rv = sg / 4 % 4, ck = sg % 4;
    const uint rh = sg / 4 % 2, cq = sg % 4;
    const uint rb = sg / 2 % 4, ch = sg % 2;
    // The substitution: a value dim per eight threads, 8 tokens each.
    const uint q = tid % 8, vd = tid / 8;

    const int kcol = int((NK + key) * DK), qcol = int(key * DK), vcol = int((2 * NK + t) * DK);
    device float *st = state + size_t(t) * DK * DK;
    device float *kt = kept + size_t(t) * DK * DK;
    device half *sht = work + size_t(t) * DK * DK;
    device half *u0 = work + size_t(NV) * DK * DK + size_t(t) * 2 * C * DK;
    device half *u1 = u0 + C * DK;
    device float *rt = (device float *)(work + size_t(NV) * (DK + 2 * C) * DK) + size_t(t) * C * DK;

    tensor<device half, dextents<int, 2>, tensor_inline> G((device half *)gin, dextents<int, 2>(CH, rows));
    tensor<device half, dextents<int, 2>, tensor_inline> SH(sht, dextents<int, 2>(DK, DK));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> BM((threadgroup half *)bm, dextents<int, 2>(C, C));
    tensor<device half, dextents<int, 2>, tensor_inline> U0(u0, dextents<int, 2>(DK, C));
    tensor<device half, dextents<int, 2>, tensor_inline> U1(u1, dextents<int, 2>(DK, C));

    constexpr auto d1 = matmul2d_descriptor(32, 32, DK, false, true, true);
    constexpr auto d2 = matmul2d_descriptor(16, 32, DK, false, true, true);
    constexpr auto d3 = matmul2d_descriptor(32, 32, C, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d4 = matmul2d_descriptor(32, 32, C, true, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroup> op1;
    matmul2d<d2, execution_simdgroup> op2;
    matmul2d<d3, execution_simdgroup> op3;
    matmul2d<d4, execution_simdgroup> op4;

    auto a1 = G.slice<DK, 32>(0, 0);
    auto a2 = G.slice<DK, 16>(0, 0);
    auto l3 = BM.slice<C, 32>(0, 0);
    auto r3 = U0.slice<32, C>(0, 0);
    auto l4 = U1.slice<32, C>(0, 0);
    auto r4 = G.slice<32, C>(0, 0);
    // A 32 x 32 tile of P or R, the 16 x 32 one of a Gram matrix, and the tile of S.
    auto cp = op3.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l3)>, metal::remove_addrspace_t<decltype(r3)>, float>();
    auto cg = op2.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a2)>, metal::remove_addrspace_t<decltype(a1)>, float>();
    auto cs = op4.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l4)>, metal::remove_addrspace_t<decltype(r4)>, float>();

    // Where this lane's runs of elements sit in a 32 x 32 tile and in a 16 x 32 one.
    uint row32[R32], col32[R32], row16[R16], col16[R16];
    for (uint g = 0; g < R32; g++) {
        const auto at = cs.get_multidimensional_index(RUN * g);
        col32[g] = uint(at[0]);
        row32[g] = uint(at[1]);
    }
    for (uint g = 0; g < R16; g++) {
        const auto at = cg.get_multidimensional_index(RUN * g);
        col16[g] = uint(at[0]);
        row16[g] = uint(at[1]);
    }

    if (holds) for (uint g = 0; g < R32; g++) {
        const uint at = (32 * rv + row32[g]) * DK + 32 * ck + col32[g];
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
            *(device FR *)(kt + (32 * rv + row32[g]) * DK + 32 * ck + col32[g]) = GETR(cs, g);
        }
        if (takes) {
            // P's rows give the right sides, R's wait for U.
            auto ta = G.slice<DK, 32>(reads ? qcol : kcol, int(m0 + 32 * rh));
            auto tb = SH.slice<DK, 32>(0, int(32 * cq));
            op1.run(ta, tb, cp);
            for (uint g = 0; g < R32; g++) {
                const uint r = 32 * rh + row32[g], d = 32 * cq + col32[g];
                const FR p = gam[r] * GETR(cp, g);
                if (reads) {
                    SETR(cp, g, p)
                } else {
                    const FR v = FR(*(const device HR *)(gin + size_t(m0 + r) * CH + vcol + d));
                    *(device FR *)(rt + r * DK + d) = bs[r] * (v - p);
                }
            }
        } else {
            // [K; Q] K^T under the decays between each pair of tokens: A and B.
            auto ta = G.slice<DK, 16>(reads ? qcol : kcol, int(m0 + 16 * rb));
            auto tk = G.slice<DK, 32>(kcol, int(m0 + 32 * ch));
            op2.run(ta, tk, cg);
            for (uint g = 0; g < R16; g++) {
                const uint r = 16 * rb + row16[g], j = 32 * ch + col16[g];
                const FR w = exp(gs[r] - *(const threadgroup FR *)&gs[j]) * GETR(cg, g);
                const UR js = j + RUN_IOTA;
                if (reads) {
                    *(threadgroup HR *)&bm[r][j] = HR(select(FR(0.0f), w, js <= r));
                } else {
                    const FR a = select(FR(0.0f), bs[r] * w, js < r);
                    for (uint e = 0; e < RUN; e++) am[j + e][r] = a[e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // The substitution: token j's u, final after step j - 1, leaves the tokens after it. The lanes of a value
        // dim share a simdgroup, so a step waits on a shuffle, not on memory.
        float4 u[2];
        for (uint w = 0; w < 2; w++) {
            const device float *from = rt + (8 * q + 4 * w) * DK + vd;
            u[w] = float4(from[0], from[DK], from[2 * DK], from[3 * DK]);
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
                u0[(i + e) * DK + vd] = plain[e];
                u1[(i + e) * DK + vd] = aged[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        if (reads && takes) {
            auto tl = BM.slice<C, 32>(0, int(32 * rh));
            auto tr = U0.slice<32, C>(int(32 * cq), 0);
            op3.run(tl, tr, cp);
            for (uint g = 0; g < R32; g++) {
                const uint r = m0 + 32 * rh + row32[g];
                if (LIVE(r, lo, hi)) *(device FR *)(out + (size_t(r) * NV + t) * DK + 32 * cq + col32[g]) = GETR(cp, g);
            }
        }
        if (holds) {
            auto tl = U1.slice<32, C>(int(32 * rv), 0);
            auto tr = G.slice<32, C>(kcol + int(32 * ck), int(m0));
            for (uint16_t i = 0; i < cs.get_capacity(); i++) cs[i] *= last;
            op4.run(tl, tr, cs);
            for (uint g = 0; g < R32; g++) *(device HR *)(sht + (32 * rv + row32[g]) * DK + 32 * ck + col32[g]) = HR(GETR(cs, g));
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
    if (holds) for (uint g = 0; g < R32; g++) *(device FR *)(st + (32 * rv + row32[g]) * DK + 32 * ck + col32[g]) = GETR(cs, g);
}
#endif
