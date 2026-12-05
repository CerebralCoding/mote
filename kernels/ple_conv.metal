// The n-gram embedding into the streams, one channel of one row per thread: h += gv + silu(conv), a causal
// depthwise conv over the normed gated values `gn` with taps DIL tokens apart (tap k reads (TAPS - 1 - k) * DIL
// back, zeros before the sequence starts). A tap reaches a row of this forward or, before it, of `hist`: the
// REACH = (TAPS - 1) * DIL rows ahead of the forward (ple_keep), in the state's slot `cur`: a slot is those rows
// and one more (src/model.zig `State.hist`). Macros: DIM, HC, TAPS, DIL.
#include "model.h"

#define REACH ((TAPS - 1) * DIL)

kernel void ple_conv(device float *h [[buffer(0)]], const device float *gv [[buffer(1)]],
                     const device float *gn [[buffer(2)]], const device float *hist [[buffer(3)]],
                     const device float *w [[buffer(4)]], const device Ctl *ctl [[buffer(5)]],
                     uint3 t [[thread_position_in_grid]]) {
    const uint c = t.x;
    const uint m = t.y;
    if (m >= ctl->n || c >= HC * DIM) return;
    hist += size_t(ctl->cur) * (REACH + 1) * HC * DIM;
    float v = 0;
    for (uint k = 0; k < TAPS; k++) {
        const uint back = (TAPS - 1 - k) * DIL;
        if (back > ctl->pos + m) continue;
        v += w[c * TAPS + k] * (back <= m ? gn[size_t(m - back) * HC * DIM + c] : hist[size_t(REACH + m - back) * HC * DIM + c]);
    }
    h[size_t(m) * HC * DIM + c] += gv[size_t(m) * HC * DIM + c] + silu(v);
}
