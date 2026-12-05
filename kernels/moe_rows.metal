// The rows a chunk's sorted (token, expert) pairs multiply: out[i] = x[order[i] / PICKS], halfs, eight a thread.
// Macros: DIM, PICKS.
#include "model.h"

kernel void moe_rows(const device half *x [[buffer(0)]], const device uint *order [[buffer(1)]],
                     device half *out [[buffer(2)]], const device Ctl *ctl [[buffer(3)]],
                     uint3 t [[thread_position_in_grid]]) {
    const uint i = t.x * 8;
    if (i >= DIM || t.y >= ctl->n * PICKS) return;
    const device half4 *from = (const device half4 *)(x + size_t(order[t.y] / PICKS) * DIM + i);
    device half4 *to = (device half4 *)(out + size_t(t.y) * DIM + i);
    to[0] = from[0];
    to[1] = from[1];
}
