// A hyper-connection's read over a chunk on the matrix units, the streams mixed down to one:
//   x[m][i] = the mean over the HC streams s of sigmoid(low[m] . up[s DIM + i]) * hn[m][s DIM + i]
// A threadgroup is 64 rows by 64 dims (2x2 simdgroups, each owning a 32x32 tile): each simdgroup loops over the
// HC streams in registers with zero threadgroup memory and zero barriers, vectorizing hn loads and x/xh stores
// in runs of RUN elements. Macros: DIM, HC, LOW, RUN.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "model.h"
using namespace mpp::tensor_ops;

#define R32 (32 / RUN)

kernel void hc_tile(const device half *a [[buffer(0)]], const device half *up [[buffer(1)]],
                    const device half *hn [[buffer(2)]], device float *x [[buffer(3)]],
                    device half *xh [[buffer(4)]], const device Ctl *ctl [[buffer(5)]],
                    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint rows = ctl->n;
    const uint m0 = group.y * 64 + (sg / 2) * 32;
    const uint i0 = group.x * 64 + (sg % 2) * 32;
    if (m0 >= rows) return;
    constexpr auto desc = matmul2d_descriptor(32, 32, LOW, false, true, true);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int, 2>, tensor_inline> A((device half *)a, dextents<int, 2>(LOW, int(rows)));
    tensor<device half, dextents<int, 2>, tensor_inline> B((device half *)up, dextents<int, 2>(LOW, HC * DIM));
    auto ta = A.slice(0, int(m0));
    auto tb0 = B.slice(0, int(i0));
    auto sums = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb0)>, float>();

    uint row[R32], col[R32];
    FR acc[R32];
    for (uint g = 0; g < R32; g++) {
        const auto at = sums.get_multidimensional_index(RUN * g);
        col[g] = uint(at[0]);
        row[g] = uint(at[1]);
        acc[g] = FR(0.0f);
    }

    for (uint s = 0; s < HC; s++) {
        auto tb = B.slice(0, int(s * DIM + i0));
        op.run(ta, tb, sums);
        for (uint g = 0; g < R32; g++) {
            const uint m = m0 + row[g];
            if (m >= rows) continue;
            const FR h = FR(*(const device HR *)(hn + (size_t(m) * HC + s) * DIM + i0 + col[g]));
            acc[g] += sigmoid(GETR(sums, g)) * h;
        }
    }

    const float inv = 1.0f / float(HC);
    for (uint g = 0; g < R32; g++) {
        const uint m = m0 + row[g];
        if (m >= rows) continue;
        const FR v = acc[g] * inv;
        const size_t o = size_t(m) * DIM + i0 + col[g];
        *(device FR *)(x + o) = v;
        *(device HR *)(xh + o) = HR(v);
    }
}
