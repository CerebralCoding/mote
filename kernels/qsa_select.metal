// QSA's pick for one row per threadgroup: the BUDGET / RATIO best-scoring whole blocks, the lower index on a tie
// (torch.topk), written to `sel` in index order. Exact, in three passes over the scores, one per radix digit (11, 11 and
// 10 bits): the group histograms a digit of the score bits (scores are >= 0, so their bits order as they do) among
// the scores still tied with the cut on the digits above, and steps the cut down a digit. Then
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
    // The histogram of an 11-bit digit, its bins zeroed and then added to by atomics, and the scan that finds the cut's
    // digit: each of the 256 threads sums 8 bins, and the one whose bins hold the `want`-th from the top says which.
    threadgroup atomic_uint bins[2048];
    threadgroup uint sums[32];
    threadgroup uint found[2];
    threadgroup uint above[32];
    threadgroup uint equal[32];
    const uint tid = sg * 32 + lane;
    // The cut: the bits of the last score in. `want` scores are still to take among those matching its digits so far.
    uint cut = 0;
    uint want = keys.picked;
    for (uint pass = 0; pass < 3; pass++) {
        const uint shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const uint mask = pass == 2 ? 1023 : 2047;
        const uint settled = pass == 0 ? 0u : 0xFFFFFFFFu << (pass == 1 ? 21 : 10);
        for (uint i = 0; i < 8; i++) atomic_store_explicit(&bins[tid * 8 + i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < keys.blocks; i += group_size.x) {
            if ((bits[i] & settled) == cut) atomic_fetch_add_explicit(&bins[(bits[i] >> shift) & mask], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mine[8];
        uint total = 0;
        for (uint i = 0; i < 8; i++) {
            mine[i] = atomic_load_explicit(&bins[tid * 8 + i], memory_order_relaxed);
            total += mine[i];
        }
        const uint lower = simd_prefix_exclusive_sum(total);
        const uint whole = simd_sum(total);
        if (lane == 0) sums[sg] = whole;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint over = whole - lower - total;
        for (uint g = sg + 1; g < sgs; g++) over += sums[g];
        if (over < want && want <= over + total) {
            uint count = over;
            for (uint i = 8; i-- > 0;) {
                if (count + mine[i] >= want) {
                    found[0] = tid * 8 + i;
                    found[1] = count;
                    break;
                }
                count += mine[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cut |= found[0] << shift;
        want -= found[1];
    }
    // Slices in thread order: lanes within a simdgroup, simdgroups in turn, as the picks are placed in index order.
    const uint per = (keys.blocks + group_size.x - 1) / group_size.x;
    const uint lo = min(tid * per, keys.blocks);
    const uint hi = min(lo + per, keys.blocks);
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
