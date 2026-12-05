// GatedDeltaNet's conv history after a forward: the TAPS - 1 inputs of every channel ahead of the next token, what
// was kept sliding down under this forward's rows. `kept` gets the history ahead of row ctl->keep. One channel per
// thread: gdn_prep has read the old ones by now. A row of `qkvz` is XS halfs. Macros: CH, TAPS, XS.
#include "model.h"

// Channel c's history after n rows.
inline void slide(device float *to, const device float *state, const device half *qkvz, uint c, uint n) {
    for (uint k = 0; k < TAPS - 1; k++) {
        to[c * (TAPS - 1) + k] = k + n < TAPS - 1 ? state[c * (TAPS - 1) + k + n] : qkvz[size_t(k + n - (TAPS - 1)) * XS + c];
    }
}

kernel void gdn_keep(const device half *qkvz [[buffer(0)]], device float *state [[buffer(1)]],
                     const device Ctl *ctl [[buffer(2)]], device float *kept [[buffer(3)]],
                     uint3 t [[thread_position_in_grid]]) {
    if (t.x >= CH) return;
    if (ctl->keep < ctl->n) slide(kept, state, qkvz, t.x, ctl->keep);
    slide(state, state, qkvz, t.x, ctl->n);
}
