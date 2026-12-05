// A hyper-connection's read over a chunk on the matrix units, the streams mixed down to one:
//   x[m][i] = the mean over the HC streams s of sigmoid(low[m] . up[s DIM + i]) * hn[m][s DIM + i]
// A threadgroup is 32 rows by 32 dims: each of its HC simdgroups multiplies one stream's part, and the parts add
// up in threadgroup memory. `a` is the rows' low-rank values, `up` the weight (dequant) and `hn` the normed
// streams, all halfs; x is written as floats and as the halfs the chunk family's linears take.
// Macros: DIM, HC, LOW.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "model.h"
using namespace mpp::tensor_ops;

kernel void hc_tile(const device half *a [[buffer(0)]], const device half *up [[buffer(1)]],
                    const device half *hn [[buffer(2)]], device float *x [[buffer(3)]],
                    device half *xh [[buffer(4)]], const device Ctl *ctl [[buffer(5)]],
                    uint3 group [[threadgroup_position_in_grid]], uint s [[simdgroup_index_in_threadgroup]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[HC][32 * 32];
    const uint rows = ctl->n;
    const uint m0 = group.y * 32;
    const uint i0 = group.x * 32;
    constexpr auto desc = matmul2d_descriptor(32, 32, LOW, false, true, true);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int, 2>, tensor_inline> A((device half *)a, dextents<int, 2>(LOW, int(rows)));
    tensor<device half, dextents<int, 2>, tensor_inline> B((device half *)up, dextents<int, 2>(LOW, HC * DIM));
    auto ta = A.slice(0, int(m0));
    auto tb = B.slice(0, int(s * DIM + i0));
    auto sums = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    op.run(ta, tb, sums);
    _Pragma("clang loop unroll(full)")
    for (uint16_t e = 0; e < sums.get_capacity(); e++) {
        if (!sums.is_valid_element(e)) continue;
        const auto at = sums.get_multidimensional_index(e);
        const uint m = m0 + uint(at[1]);
        if (m >= rows) continue;
        part[s][uint(at[1]) * 32 + uint(at[0])] = sigmoid(sums[e]) * float(hn[(size_t(m) * HC + s) * DIM + i0 + uint(at[0])]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < 32 * 32; c += 32 * HC) {
        const uint m = m0 + c / 32;
        if (m >= rows) continue;
        float v = 0;
        for (uint j = 0; j < HC; j++) v += part[j][c];
        x[size_t(m) * DIM + i0 + c % 32] = v / HC;
        xh[size_t(m) * DIM + i0 + c % 32] = half(v / HC);
    }
}
