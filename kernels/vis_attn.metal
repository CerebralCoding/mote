// The vision tower's attention on the matrix units: every patch attends every patch. A threadgroup has TM patches'
// queries of one head. The keys go by TN at a time: their scores, a multiply; the softmax carried along as they
// go by, a thread a query; and their values weighed into the output, a multiply (the weights meet them as halfs:
// 11 bits, as the values' own). `heads` as vis_rope leaves it, with TN rows of zeros after it: a tile may run past
// its matrix, into the next one or those. out halfs [patch][HEADS][HD]. Macros: HEADS, HD, TM, TN, SGS.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "vision.h"
using namespace mpp::tensor_ops;

#define UNROLL _Pragma("clang loop unroll(full)")
typedef tensor<device half, dextents<int, 2>, tensor_inline> Matrix;

kernel void vis_attn(const device half *heads [[buffer(0)]], device half *out [[buffer(1)]], constant Grid &grid [[buffer(2)]],
                     uint3 group [[threadgroup_position_in_grid]], ushort me [[thread_index_in_threadgroup]]) {
    static_assert(TM <= 32 * SGS && TN % 4 == 0, "a thread a query, its keys in fours");
    threadgroup float score[TM * TN];
    threadgroup half weight[TM * TN];
    // What a query's sums so far fade by at this step; at the end, its weights' total.
    threadgroup float carry[TM];
    const int n = int(grid.rows);
    const int first = int(group.y) * TM;
    const size_t plane = size_t(n) * HD;
    Matrix q((device half *)heads + group.x * plane, dextents<int, 2>(HD, n + TM));
    Matrix k((device half *)heads + (HEADS + group.x) * plane, dextents<int, 2>(HD, n + TN));
    Matrix v((device half *)heads + (2 * HEADS + group.x) * plane, dextents<int, 2>(HD, n + TN));
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> w(weight, dextents<int, 2>(TN, TM));
    constexpr auto qk_desc = matmul2d_descriptor(TM, TN, int(dynamic_extent), false, true, true);
    constexpr auto wv_desc = matmul2d_descriptor(TM, HD, TN, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<SGS>> qk;
    matmul2d<wv_desc, execution_simdgroups<SGS>> wv;
    auto tq = q.slice(0, first);
    auto tw = w.slice(0, 0);
    auto sums = wv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tw)>, metal::remove_addrspace_t<decltype(tq)>, float>();
    UNROLL for (uint16_t i = 0; i < sums.get_capacity(); i++) {
        if (sums.is_valid_element(i)) sums[i] = 0.0f;
    }
    // exp2 below: the scores in bits.
    const float scale = rsqrt(float(HD)) * 1.44269504089f;
    float best = -FLT_MAX, total = 0.0f;
    for (int key = 0; key < n; key += TN) {
        auto tk = k.slice(0, key);
        auto dots = qk.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tq)>, metal::remove_addrspace_t<decltype(tk)>, float>();
        qk.run(tq, tk, dots);
        UNROLL for (uint16_t i = 0; i < dots.get_capacity(); i++) {
            if (!dots.is_valid_element(i)) continue;
            const auto at = dots.get_multidimensional_index(i);
            score[at[1] * TN + at[0]] = key + at[0] < n ? dots[i] * scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (me < TM) {
            const threadgroup float4 *s = (const threadgroup float4 *)(score + me * TN);
            float4 top = s[0];
            for (short j = 1; j < TN / 4; j++) top = max(top, s[j]);
            const float now = max(best, max(max(top.x, top.y), max(top.z, top.w)));
            float4 sum = 0.0f;
            for (short j = 0; j < TN / 4; j++) {
                const float4 e = fast::exp2(s[j] - now);
                *(threadgroup half4 *)(weight + me * TN + 4 * j) = half4(e);
                sum += e;
            }
            const float fade = fast::exp2(best - now);
            total = total * fade + sum.x + sum.y + sum.z + sum.w;
            carry[me] = fade;
            best = now;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint16_t i = 0; i < sums.get_capacity(); i++) {
            if (sums.is_valid_element(i)) sums[i] *= carry[sums.get_multidimensional_index(i)[1]];
        }
        auto tv = v.slice(0, key);
        wv.run(tw, tv, sums);
        // The simdgroups are in a multiply together: none starts the next while another is in this one.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (me < TM) carry[me] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL for (uint16_t i = 0; i < sums.get_capacity(); i++) {
        if (!sums.is_valid_element(i)) continue;
        const auto at = sums.get_multidimensional_index(i);
        if (first + at[1] < n) out[(size_t(first + at[1]) * HEADS + group.x) * HD + at[0]] = half(sums[i] / carry[at[1]]);
    }
}
