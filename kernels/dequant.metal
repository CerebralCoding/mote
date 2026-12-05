// Raw ggml blocks as plain numbers, one thread per decode unit: out[i] for weight i of the tensor read flat (K =
// its weights). At load: norms, conv kernels and the other small parameters the forward reads as floats. In a
// chunk forward (HALF, and STAGE: the IQ codebooks from threadgroup memory): a whole weight for the matrix units.
#if !STAGE
#define GG_NO_STAGE
#endif
#define FLOAT_UNIT 4
#include "quant.h"

#if HALF
#define OUT half
#else
#define OUT float
#endif

kernel void dequant(const device uint8_t *w [[buffer(0)]], device OUT *out [[buffer(1)]], GG_ARGS) {
#if STAGE
    GG_STAGE
#endif
    const uint u = thread_position_in_grid.x;
    if (u >= K / UNIT) return;
    GgOut<OUT> o = {out + size_t(u) * UNIT};
    DEQ_AT(w, 0, u / UPB, u % UPB, o);
}
