// GatedDeltaNet's causal depthwise conv over the q | k | v projections, in place, one channel per thread: tap k of
// a channel reads its input TAPS - 1 - k tokens back, `state` keeps the last TAPS - 1 inputs, a slot (model.h
// `cur`) SLOT floats after another. Rows are XS floats apart (the gate projection follows the CH conv channels).
// Macros: CH, TAPS, XS, SLOTS, SLOT.
#include "model.h"

kernel void gdn_conv(device float *qkv [[buffer(0)]], const device float *w [[buffer(1)]],
                     device float *state [[buffer(2)]], const device Ctl *ctl [[buffer(3)]],
                     uint3 t [[thread_position_in_grid]]) {
    const uint c = t.x;
    if (c >= CH) return;
    float s[TAPS];
    for (uint k = 0; k < TAPS - 1; k++) s[k] = state[size_t(ctl->cur) * SLOT + c * (TAPS - 1) + k];
    for (uint m = 0; m < ctl->n; m++) {
        s[TAPS - 1] = qkv[m * XS + c];
        float v = 0;
        for (uint k = 0; k < TAPS; k++) v += w[c * TAPS + k] * s[k];
        qkv[m * XS + c] = silu(v);
        for (uint k = 0; k < TAPS - 1; k++) {
            s[k] = s[k + 1];
            state[size_t(min(m, uint(SLOTS - 1))) * SLOT + c * (TAPS - 1) + k] = s[k];
        }
    }
}
