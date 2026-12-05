// QSA's pick for one row per threadgroup: the BUDGET / RATIO best-scoring whole blocks, the lower index on a tie
// (torch.topk), written to `sel` in index order. Exact, in one pass over the scores per radix digit: threads own
// contiguous slices, the group histograms a 4-bit digit of the score bits (scores are >= 0, so their bits order
// as they do) among the scores still tied with the cut on the digits above, and steps the cut down a digit. Then
// every score above the cut is in, and the first few equal to it. A row with no more blocks than the pick
// attends them all and leaves `sel` alone. Macros: BUDGET, RATIO, SCAP.
#include "model.h"

kernel void qsa_select(const device float *scores [[buffer(0)]], device uint *sel [[buffer(1)]],
                       const device Ctl *ctl [[buffer(2)]],
                       uint3 group [[threadgroup_position_in_grid]], uint3 group_size [[threads_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint sgs [[simdgroups_per_threadgroup]]) {
    const uint m = group.x;
    const Visible keys = visible(ctl, m, sel);
    if (m >= ctl->n || keys.picked == keys.blocks) return;
    const device uint *bits = (const device uint *)(scores + size_t(m) * SCAP);
    // Slices in thread order: lanes within a simdgroup, simdgroups in turn.
    const uint per = (keys.blocks + group_size.x - 1) / group_size.x;
    const uint lo = min((sg * 32 + lane) * per, keys.blocks);
    const uint hi = min(lo + per, keys.blocks);
    threadgroup uint hist[32][16];
    threadgroup uint totals[16];
    threadgroup uint above[32];
    threadgroup uint equal[32];
    // The cut: the bits of the last score in. `want` scores are still to take among those matching its digits so far.
    uint cut = 0;
    uint want = keys.picked;
    for (int shift = 28; shift >= 0; shift -= 4) {
        const uint settled = shift == 28 ? 0u : 0xFFFFFFFFu << (shift + 4);
        uint mine[16] = {0};
        for (uint i = lo; i < hi; i++) {
            if ((bits[i] & settled) == cut) mine[(bits[i] >> shift) & 15] += 1;
        }
        for (uint digit = 0; digit < 16; digit++) {
            const uint count = simd_sum(mine[digit]);
            if (lane == 0) hist[sg][digit] = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < 16) {
            uint count = 0;
            for (uint g = 0; g < sgs; g++) count += hist[g][lane];
            totals[lane] = count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint digit = 16;
        uint count = 0;
        do {
            digit -= 1;
            want -= count;
            count = totals[digit];
        } while (count < want);
        cut |= digit << shift;
    }
    // A score's place in `sel`: the picks before it, counted over the lanes before, then the simdgroups before.
    uint gt = 0, eq = 0;
    for (uint i = lo; i < hi; i++) {
        gt += uint(bits[i] > cut);
        eq += uint(bits[i] == cut);
    }
    const uint gt_group = simd_sum(gt), eq_group = simd_sum(eq);
    gt = simd_prefix_exclusive_sum(gt);
    eq = simd_prefix_exclusive_sum(eq);
    if (lane == 0) {
        above[sg] = gt_group;
        equal[sg] = eq_group;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; g++) {
        gt += above[g];
        eq += equal[g];
    }
    device uint *out = sel + m * (BUDGET / RATIO) + gt + min(eq, want);
    for (uint i = lo; i < hi; i++) {
        if (bits[i] > cut || (bits[i] == cut && eq < want)) *out++ = i;
        eq += uint(bits[i] == cut);
    }
}
