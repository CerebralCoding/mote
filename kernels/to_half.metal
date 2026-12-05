// Rows of floats as the halfs the matrix units multiply: out[m][K] from x[m], rows XS floats apart, four values a
// thread. Macros: K, XS.
#include "model.h"

kernel void to_half(const device float *x [[buffer(0)]], device half *out [[buffer(1)]],
                    const device Ctl *ctl [[buffer(2)]], uint3 t [[thread_position_in_grid]]) {
    const uint i = t.x * 4;
    const uint m = t.y;
    if (i >= K || m >= ctl->n) return;
    const device float *p = x + size_t(m) * XS + i;
    *(device packed_half4 *)(out + size_t(m) * K + i) = half4(float4(p[0], p[1], p[2], p[3]));
}
