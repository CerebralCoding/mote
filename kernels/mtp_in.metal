// The MTP head's input, one token per threadgroup: HC rows of 2 DIM for nextn.eh_proj, a stream each. A row is
// the token's embedding RMS-normed times `ew`, then that stream as it was left for the token before, normed over
// all the streams at once times `hw` (halfs under HALF, for the chunk family). The streams before row m of a
// forward are row m - 1 of `h`, the trunk's own; before its first row, what the state kept (`last`, in slot `cur`,
// a slot SLOT floats after another). A forward from position 0 has no head row for its first token: head row r
// is the trunk's row r + 1 there. DRAFT: the one row, off `last`. Macros: DIM, HC, HALF, DRAFT, SLOT.
#include "model.h"

#if HALF
#define OT half
#else
#define OT float
#endif

kernel void mtp_in(const device float *e [[buffer(0)]], const device float *h [[buffer(1)]],
                   const device float *last [[buffer(2)]], const device float *ew [[buffer(3)]],
                   const device float *hw [[buffer(4)]], device OT *out [[buffer(5)]],
                   const device Ctl *ctl [[buffer(6)]],
                   uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint3 group_size [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    const uint threads = group_size.x;
    const uint r = group.y;
#if DRAFT
    if (r != 0) return;
    const uint m = 0;
#else
    const uint m = r + (ctl->pos == 0);
    if (m >= ctl->n) return;
#endif
    const device float *x = m == 0 ? last + size_t(ctl->cur) * SLOT : h + size_t(m - 1) * HC * DIM;
    const device float *er = e + size_t(r) * DIM;
    threadgroup float part[32];
    float sq = 0;
    for (uint i = tid; i < DIM; i += threads) sq += er[i] * er[i];
    const float es = rsqrt(group_sum(sq, part, lane, sg, sgs) / DIM + EPS);
    sq = 0;
    for (uint i = tid; i < HC * DIM; i += threads) sq += x[i] * x[i];
    const float xs = rsqrt(group_sum(sq, part, lane, sg, sgs) / (HC * DIM) + EPS);
    device OT *o = out + size_t(r) * HC * 2 * DIM;
    for (uint i = tid; i < DIM; i += threads) {
        const OT v = OT(er[i] * es * ew[i]);
        for (uint s = 0; s < HC; s++) o[s * 2 * DIM + i] = v;
    }
    for (uint i = tid; i < HC * DIM; i += threads) o[(i / DIM) * 2 * DIM + DIM + i % DIM] = OT(x[i] * xs * hw[i]);
}
