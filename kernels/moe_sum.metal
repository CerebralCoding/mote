// A chunk's MoE block output: y[m] = the PICKS expert outputs (halfs, already times their routing weights) + the
// shared expert's times its gate, four outputs a thread. The row family sums in kernels/hc.metal (MOE) instead.
// Macros: DIM, PICKS.
#include "model.h"

kernel void moe_sum(const device half4 *experts [[buffer(0)]], const device float4 *shared [[buffer(1)]],
                    const device float *shared_gate [[buffer(2)]], device float4 *y [[buffer(3)]],
                    uint3 t [[thread_position_in_grid]]) {
    const uint i = t.x;
    const uint m = t.y;
    if (i >= DIM / 4) return;
    float4 v = shared_gate[m] * shared[m * (DIM / 4) + i];
    for (uint e = 0; e < PICKS; e++) v += float4(experts[(m * PICKS + e) * (DIM / 4) + i]);
    y[m * (DIM / 4) + i] = v;
}
