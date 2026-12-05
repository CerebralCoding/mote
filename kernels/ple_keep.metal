// The n-gram conv's history after a forward: the REACH = (TAPS - 1) * DIL rows of normed gated values ahead of the
// next token, what was kept sliding down under this forward's rows `gn`. `hist` holds it by slot (model.h `cur`):
// slot q (REACH + 1 rows: src/model.zig `State.hist`) gets the history after row q, the last slot after the last
// row. `kept` gets the history ahead of row ctl->keep. One channel per thread: ple_conv has read the old rows by
// now. Macros: DIM, HC, TAPS, DIL, SLOTS.
#include "model.h"

#define REACH ((TAPS - 1) * DIL)

kernel void ple_keep(const device float *gn [[buffer(0)]], device float *hist [[buffer(1)]],
                     const device Ctl *ctl [[buffer(2)]], device float *kept [[buffer(3)]],
                     uint3 t [[thread_position_in_grid]]) {
    const uint c = t.x;
    if (c >= HC * DIM) return;
    float old[REACH];
    for (uint i = 0; i < REACH; i++) old[i] = hist[(size_t(ctl->cur) * (REACH + 1) + i) * HC * DIM + c];
    // Channel c's history after n rows.
#define SLIDE(to, n) \
    for (uint i = 0; i < REACH; i++) (to)[i * HC * DIM + c] = i + (n) < REACH ? old[i + (n)] : gn[size_t(i + (n) - REACH) * HC * DIM + c];
    if (ctl->keep < ctl->n) SLIDE(kept, ctl->keep)
    for (uint q = 0; q < min(ctl->n, uint(SLOTS)); q++) SLIDE(hist + size_t(q) * (REACH + 1) * HC * DIM, q == SLOTS - 1 ? ctl->n : q + 1)
}
