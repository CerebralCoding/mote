// QSA's indexer inputs, one vector of one row per threadgroup of ID threads. Groups 0..IH are the query heads: RMS
// norm times qw, rope at the row's position, into `q` (only for a row that has blocks to pick: one past the budget,
// where qsa_score and qsa_select follow). Group IH is the row's key: stored raw in `keys` (a token's
// row is IKS halfs, this layer's ID at the bound offset), and when the row completes a block of RATIO tokens, the
// block's key into `blocks`: the mean of its raw keys, RMS norm times kw, rope at the block's first position.
// KEYS: the grid is the keys' groups alone. Macros: IH, ID, ROPE, RATIO, IKS, BUDGET, KEYS.
#include "model.h"

kernel void qsa_prep(const device float *iq [[buffer(0)]], const device float *ik [[buffer(1)]],
                     const device float *qw [[buffer(2)]], const device float *kw [[buffer(3)]],
                     device float *q [[buffer(4)]], device half *keys [[buffer(5)]],
                     device half *blocks [[buffer(6)]], const device Ctl *ctl [[buffer(7)]],
                     uint3 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint u = group.x + KEYS * IH;
    const uint m = group.y;
    if (m >= ctl->n) return;
    const uint pos = ctl->pos + m;
    threadgroup float part[ID / 32];
    if (u < IH) {
        if ((pos + 1) / RATIO <= BUDGET / RATIO) return;
        const device float *x = iq + (m * IH + u) * ID;
        const float scale = rsqrt(group_sum(x[d] * x[d], part, lane, sg, ID / 32) / ID + EPS);
        float v = x[d] * scale * qw[d];
        if (d < ROPE) v = rope(v, x[ROPE_PARTNER(d)] * scale * qw[ROPE_PARTNER(d)], d, ctl->cos[m], ctl->sin[m]);
        q[(m * IH + u) * ID + d] = v;
        return;
    }
    keys[size_t(pos) * IKS + d] = half(ik[m * ID + d]);
    if (pos % RATIO != RATIO - 1) return;
    // Every key as the history rounds it, whether this forward or an earlier one stored it.
    float mean[2];
    for (uint e = 0; e < 2; e++) {
        const uint at = e == 0 ? d : ROPE_PARTNER(d % ROPE);
        float total = 0;
        for (uint j = 0; j < RATIO; j++) {
            const uint token = pos + 1 - RATIO + j;
            total += token >= ctl->pos ? float(half(ik[(token - ctl->pos) * ID + at])) : float(keys[size_t(token) * IKS + at]);
        }
        mean[e] = total / RATIO;
    }
    const float scale = rsqrt(group_sum(mean[0] * mean[0], part, lane, sg, ID / 32) / ID + EPS);
    float v = mean[0] * scale * kw[d];
    if (d < ROPE) v = rope(v, mean[1] * scale * kw[ROPE_PARTNER(d)], d, ctl->block_cos[m], ctl->block_sin[m]);
    blocks[size_t(pos / RATIO) * IKS + d] = half(v);
}
