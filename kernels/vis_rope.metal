// The vision tower's rope, and the layout its attention takes: `qkv`, a patch's row [q | k | v], each
// [HEADS][HD] halfs, goes to `out` as [q | k | v][HEADS][patch][HD], a matrix a head. On the way dims
// (i, i + HD / 2) of a query's or a key's head turn by the patch's row in the image times 10000^(-4 i / HD) for i
// below HD / 4, and by its column times the same of i - HD / 4 from there. A thread per pair. Macros: HEADS, HD.
#include "vision.h"

kernel void vis_rope(const device half *qkv [[buffer(0)]], device half *out [[buffer(1)]], constant Grid &grid [[buffer(2)]],
                     uint3 t [[thread_position_in_grid]]) {
    const uint m = t.y;
    if (t.x >= 3 * HEADS * HD / 2 || m >= grid.rows) return;
    // Heads counted through the three parts.
    const uint i = t.x % (HD / 2), head = t.x / (HD / 2);
    const device half *p = qkv + (size_t(m) * 3 * HEADS + head) * HD + i;
    device half *to = out + (size_t(head) * grid.rows + m) * HD + i;
    const uint block = m / 4, bw = grid.gw / 2;
    const uint row = block / bw * 2 + m % 4 / 2, col = block % bw * 2 + m % 2;
    const float angle = head < 2 * HEADS ? float(i < HD / 4 ? row : col) * pow(10000.0f, -4.0f * float(i % (HD / 4)) / HD) : 0.0f;
    const float c = cos(angle), s = sin(angle), a = p[0], b = p[HD / 2];
    to[0] = half(a * c - b * s);
    to[HD / 2] = half(b * c + a * s);
}
