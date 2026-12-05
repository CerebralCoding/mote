// The streams the trunk left for a forward's tokens, kept for the MTP head's next row: slot q of the state's
// `last` (a slot SLOT floats after another) gets row q's, the last slot the last row's (model.h `cur`), and
// `kept` those ahead of row ctl->keep. One channel per thread, once mtp_in has read the old ones.
// Macros: DIM, HC, SLOTS, SLOT.
#include "model.h"

kernel void mtp_keep(const device float *h [[buffer(0)]], device float *last [[buffer(1)]],
                     const device Ctl *ctl [[buffer(2)]], device float *kept [[buffer(3)]],
                     uint3 t [[thread_position_in_grid]]) {
    const uint c = t.x;
    if (c >= HC * DIM) return;
    if (ctl->keep < ctl->n) kept[c] = h[size_t(ctl->keep - 1) * HC * DIM + c];
    for (uint q = 0; q < min(ctl->n, uint(SLOTS)); q++) {
        last[size_t(q) * SLOT + c] = h[size_t(q == SLOTS - 1 ? ctl->n - 1 : q) * HC * DIM + c];
    }
}
