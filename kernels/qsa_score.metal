// QSA's score of one block for one row per thread: the sum over the indexer's heads of relu(q . key) / sqrt(ID).
// `scores` rows are SCAP wide. Macros: IH, ID, RATIO, IKS, SCAP.
#include "model.h"

kernel void qsa_score(const device float *q [[buffer(0)]], const device half *blocks [[buffer(1)]],
                      device float *scores [[buffer(2)]], const device Ctl *ctl [[buffer(3)]],
                      uint3 t [[thread_position_in_grid]]) {
    const uint b = t.x;
    const uint m = t.y;
    if (m >= ctl->n || b >= (ctl->pos + m + 1) / RATIO) return;
    const device half *k = blocks + size_t(b) * IKS;
    float total = 0;
    for (uint h = 0; h < IH; h++) {
        const device float *qh = q + (m * IH + h) * ID;
        float4 acc = 0;
        for (uint d = 0; d < ID; d += 4) acc += float4(*(const device half4 *)(k + d)) * *(const device float4 *)(qh + d);
        total += max(acc.x + acc.y + acc.z + acc.w, 0.0f);
    }
    // abs: a sum of relus is never below zero, and qsa_select orders scores by their bits, where -0 would lead.
    scores[size_t(m) * SCAP + b] = abs(total) * rsqrt(float(ID));
}
