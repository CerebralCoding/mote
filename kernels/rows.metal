// Rows of a weight as f32, COPIES times side by side: out[m] = COPIES x row m of w. The token embedding's rows of
// the ids tiled over the streams, and the n-gram rows, both as the host staged them. IDS: an id with the high bit
// set is an image's token, its row none: the host has put it in `out`. Macros: TY, K, COPIES, IDS.
#define GG_NO_STAGE
#define FLOAT_UNIT 4
#include "quant.h"
#include "model.h"

struct Copies {
    device float *out;
    void emit(uint i, float4 v) {
        for (uint c = 0; c < COPIES; c++) {
            device float *o = out + c * K + 4 * i;
            o[0] = v.x;
            o[1] = v.y;
            o[2] = v.z;
            o[3] = v.w;
        }
    }
};

kernel void rows(const device uint8_t *w [[buffer(0)]], device float *out [[buffer(1)]],
                 const device Ctl *ctl [[buffer(2)]], GG_ARGS) {
    const uint u = thread_position_in_grid.x;
    const uint m = thread_position_in_grid.y;
    if (u >= K / UNIT) return;
#if IDS
    if (ctl->ids[m] >> 31) return;
#endif
    const uint row = m;
    Copies o = {out + size_t(m) * COPIES * K + u * UNIT};
    DEQ_AT(w, row, u / UPB, u % UPB, o);
}
