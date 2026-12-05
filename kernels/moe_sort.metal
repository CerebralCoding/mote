// A chunk's (token, expert) pairs sorted by expert, for moe_gather: order[i] is the pair (token * PICKS + slot) at
// sorted place i, in no particular order within an expert; `runs` is each expert's first place [EXPERTS + 1], then
// its first tile of TR places [EXPERTS + 1] (the last of each: the total). One threadgroup counts the pairs of
// each expert, turns the counts into places, and hands them out. Macros: EXPERTS, PICKS, TR.
#include "model.h"

struct Pick {
    uint id;
    float weight;
};

kernel void moe_sort(const device Pick *pick [[buffer(0)]], device uint *order [[buffer(1)]],
                     device int *runs [[buffer(2)]], const device Ctl *ctl [[buffer(3)]],
                     uint tid [[thread_index_in_threadgroup]], uint3 group_size [[threads_per_threadgroup]]) {
    threadgroup atomic_int next[EXPERTS];
    const uint threads = group_size.x;
    const uint pairs = ctl->n * PICKS;
    if (tid < EXPERTS) atomic_store_explicit(&next[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < pairs; p += threads) atomic_fetch_add_explicit(&next[pick[p].id], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int first = 0, tile = 0;
    if (tid < EXPERTS) {
        for (uint e = 0; e < tid; e++) {
            const int count = atomic_load_explicit(&next[e], memory_order_relaxed);
            first += count;
            tile += (count + TR - 1) / TR;
        }
        const int mine = atomic_load_explicit(&next[tid], memory_order_relaxed);
        runs[tid] = first;
        runs[EXPERTS + 1 + tid] = tile;
        if (tid == EXPERTS - 1) {
            runs[EXPERTS] = first + mine;
            runs[2 * EXPERTS + 1] = tile + (mine + TR - 1) / TR;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < EXPERTS) atomic_store_explicit(&next[tid], first, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < pairs; p += threads) {
        order[atomic_fetch_add_explicit(&next[pick[p].id], 1, memory_order_relaxed)] = p;
    }
}
