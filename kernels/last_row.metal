// A chunk forward's last row of streams, for its readout as a forward of one row. One float per thread.
// Macro: XS (floats a row).
#include "model.h"

kernel void last_row(const device float *h [[buffer(0)]], device float *to [[buffer(1)]],
                     const device Ctl *ctl [[buffer(2)]], uint3 t [[thread_position_in_grid]]) {
    if (t.x < XS) to[t.x] = h[size_t(ctl->n - 1) * XS + t.x];
}
