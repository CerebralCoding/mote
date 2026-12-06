// The 8x8 simdgroup-matrix tile of the chunk family's multiplies straight off the blocks, where there are no matrix
// units (M1-M4), after llama.cpp's mul_mm: TR rows of x by the WR weight rows a threadgroup of 128 decodes, NK of K a
// step. A step decodes each weight row's unit into `sa` (8x8 blocks, a row's four weights a store, loaded transposed)
// and copies the tile's rows of x into `sb` (8x8 blocks); a simdgroup then multiplies NA blocks of weight rows by NT
// blocks of x rows, and skips the blocks past `live`. Rows of x past `live` repeat its last: nothing is read outside.
// Included inside the kernel after GG_STAGE; the kernel defines TR (8 to 64), NK, WR (64) and
//   tid, sg        its thread and simdgroup index
//   we, wr, part   the weight this thread decodes, its row of it, and which unit of a step (part < NK / UNIT)
//   live           the tile's rows of x, 1 to TR
//   MM_X(r)        row r of x (const device half *, K halfs)
// and gets `stg`, the sums as floats [TR][WR], for the rows below `live` once every thread is past it.
    constexpr uint NU = NK / UNIT, TB = TR / 8;
    constexpr uint NT = TR == 8 ? 1 : 2, SGW = 4 / (TB / NT), NA = WR / 8 / SGW;
    constexpr uint SA = WR * NK, SB = TR * NK, ST = 2 * TR * WR;
    threadgroup half sh[SA + SB > ST ? SA + SB : ST];
    threadgroup half *sa = sh, *sb = sh + SA;
    const uint rr = tid % WR;
    const uint ra = NA * (uint(sg) % SGW), tb0 = NT * (uint(sg) / SGW);
    const uint blocks = uint(live + 7) / 8;
    simdgroup_float8x8 acc[NA][NT];
    for (uint i = 0; i < NA; i++) for (uint j = 0; j < NT; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    constexpr uint XL = SB / 8 > 128 ? SB / 8 / 128 : 1;
    for (uint u = 0; u < K / UNIT; u += NU) {
        GgKeep dw;
        if (part < NU) DEQ_UNIT(we, wr, u + part, dw);
        uint4 xv[XL];
        for (uint l = 0; l < XL; l++) {
            const uint e = tid + 128 * l;
            const uint r = e / (NK / 8);
            if (r < TR) xv[l] = *(const device uint4 *)(MM_X(min(int(r), live - 1)) + u * UNIT + 8 * (e % (NK / 8)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part < NU) {
            for (uint i = 0; i < UNIT / 4; i++) {
                *(threadgroup half4 *)(sa + 64 * (WR / 8 * (part * (UNIT / 8) + i / 2) + rr / 8) + 8 * (rr % 8) + 4 * (i % 2)) = dw.v[i];
            }
        }
        for (uint l = 0; l < XL; l++) {
            const uint e = tid + 128 * l;
            const uint r = e / (NK / 8);
            if (r < TR) *(threadgroup uint4 *)(sb + 64 * (TB * (e % (NK / 8)) + r / 8) + 8 * (r % 8)) = xv[l];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tb0 < blocks) {
            for (uint ik = 0; ik < NK / 8; ik++) {
                simdgroup_half8x8 ma[NA], mb[NT];
                for (uint i = 0; i < NA; i++) simdgroup_load(ma[i], sa + 64 * (WR / 8 * ik + ra + i), 8, ulong2(0, 0), true);
                for (uint j = 0; j < NT; j++) simdgroup_load(mb[j], sb + 64 * (TB * ik + tb0 + j), 8);
                for (uint j = 0; j < NT; j++) {
                    if (tb0 + j < blocks) {
                        for (uint i = 0; i < NA; i++) simdgroup_multiply_accumulate(acc[i][j], mb[j], ma[i], acc[i][j]);
                    }
                }
            }
        }
    }
    // The sums go through the tiles' space, a row of WR (the weight rows) each.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *stg = (threadgroup float *)sh;
    for (uint j = 0; j < NT; j++) {
        if (tb0 + j < blocks) {
            for (uint i = 0; i < NA; i++) simdgroup_store(acc[i][j], stg + 8 * (tb0 + j) * WR + 8 * (ra + i), WR);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
