// The vision tower's layer norm: out[m] = (x[m] - mean) / sqrt(variance + EPS) * w + b as halfs, a patch per
// threadgroup of DIM / 4 threads. Macros: DIM.
#include "vision.h"

kernel void vis_norm(const device float *x [[buffer(0)]], const device float *w [[buffer(1)]],
                     const device float *b [[buffer(2)]], device half *out [[buffer(3)]],
                     uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint sgs [[simdgroups_per_threadgroup]]) {
    const size_t at = size_t(group.x) * DIM + 4 * tid;
    threadgroup float part[32];
    const float4 v = *(const device packed_float4 *)(x + at);
    const float4 d = v - group_sum(v.x + v.y + v.z + v.w, part, lane, sg, sgs) / DIM;
    const float scale = rsqrt(group_sum(dot(d, d), part, lane, sg, sgs) / DIM + EPS);
    *(device packed_half4 *)(out + at) = half4(d * scale * float4(*(const device packed_float4 *)(w + 4 * tid)) + float4(*(const device packed_float4 *)(b + 4 * tid)));
}
