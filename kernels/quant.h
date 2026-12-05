// The weight side of every kernel: macro TY (a GGUF tensor type id) picks the block decoder, K is the weights per
// row. Defines BE / BB (weights and bytes per block), UNIT (weights per decode unit), UPB, NB, ROWB and
// DEQ_AT(w, row, blk, u, o): decode unit u of block blk of row `row` of the raw ggml bytes at w into emitter o
// (blocks/common.h). UNIT32 asks for 32-weight units from the K-quants' wider ones (their `_s` slice decoders), and
// DEQ_UNIT(w, row, u, o) then decodes the row's unit u, w word-aligned and K % 64 == 0.
// GG_STAGE, first statement of a kernel, copies an IQ codebook into threadgroup memory: read at data-dependent
// indices from `constant` memory those loads serialize. GG_NO_STAGE (one-thread-per-unit kernels) reads it in place.
// Decoders and tables are lifted verbatim from mlx-serve (src/sdk/quant/gguf/metal), tables generated from llama.cpp
// ggml-common.h (MIT).
#include <metal_stdlib>
using namespace metal;

// The built-in inputs every kernel names the same way (kernel bodies ported from MLX metal_kernel sources use them).
#define GG_ARGS \
    uint3 thread_position_in_grid [[thread_position_in_grid]], \
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], \
    uint3 threadgroups_per_grid [[threadgroups_per_grid]], \
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]], \
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], \
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], \
    uint simdgroups_per_threadgroup [[simdgroups_per_threadgroup]], \
    uint threads_per_simdgroup [[threads_per_simdgroup]]

#include "blocks/common.h"

#define BE 256
#define UNIT 32

#if TY == 0 || TY == 1 || TY == 30
#undef BE
#undef UNIT
#ifdef FLOAT_UNIT
#define UNIT FLOAT_UNIT
#else
#define UNIT 32
#endif
#define BE UNIT
#include "blocks/float.h"
#if TY == 0
#define BB (4 * UNIT)
#define GG_DEQ deq_f32
#elif TY == 1
#define BB (2 * UNIT)
#define GG_DEQ deq_f16
#else
#define BB (2 * UNIT)
#define GG_DEQ deq_bf16
#endif

#elif TY == 2 || TY == 3 || TY == 6 || TY == 7
#include "blocks/q4_legacy.h"
#undef BE
#define BE 32
#if TY == 2
#define BB 18
#define GG_DEQ deq_q4_0
#elif TY == 3
#define BB 20
#define GG_DEQ deq_q4_1
#elif TY == 6
#define BB 22
#define GG_DEQ deq_q5_0
#else
#define BB 24
#define GG_DEQ deq_q5_1
#endif

#elif TY == 8
#include "blocks/q8_0.h"
#undef BE
#define BE 32
#define BB 34
#define GG_DEQ deq_q8_0
#define DEQ_UNIT(w, row, u, o) deq_q8_0_words((w) + (size_t(row) * NB + (u)) * BB, (u) & 1, o)

#elif TY >= 10 && TY <= 14
#include "blocks/k_quants.h"
#ifndef UNIT32
#undef UNIT
#endif
#if TY == 10
#define BB 84
#ifdef UNIT32
#define GG_DEQ deq_q2_k_s
#else
#define UNIT 128
#define GG_DEQ deq_q2_k
#endif
#elif TY == 11
#define BB 110
#ifdef UNIT32
#define GG_DEQ deq_q3_k_s
#else
#define UNIT 128
#define GG_DEQ deq_q3_k
#endif
#elif TY == 12
#define BB 144
#ifdef UNIT32
#define GG_DEQ deq_q4_k_s
#else
#define UNIT 64
#define GG_DEQ deq_q4_k
#endif
#elif TY == 13
#define BB 176
#ifdef UNIT32
#define GG_DEQ deq_q5_k_s
#else
#define UNIT 64
#define GG_DEQ deq_q5_k
#endif
#else
#define BB 210
#ifdef UNIT32
#define GG_DEQ deq_q6_k_s
#else
#define UNIT 128
#define GG_DEQ deq_q6_k
#endif
#endif

#elif TY == 16
#include "tables/iq2xxs_grid.h"
#include "blocks/iq2_xxs.h"
#define BB 66
#define GG_DEQ deq_iq2_xxs
#define GG_DEQ_H deq_iq2_xxs_h
#define GG_GRID iq2xxs_grid
#define GG_GRID_LEN 256

#elif TY == 17
#include "tables/iq2xs_grid.h"
#include "blocks/iq2_xs.h"
#define BB 74
#define GG_DEQ deq_iq2_xs
#define GG_DEQ_H deq_iq2_xs_h
#define GG_GRID iq2xs_grid
#define GG_GRID_LEN 512

#elif TY == 22
#include "tables/iq2s_grid.h"
#include "blocks/iq2_s.h"
#define BB 82
#define GG_DEQ deq_iq2_s
#define GG_GRID iq2s_grid
#define GG_GRID_T uint64_t
#define GG_GRID_LEN 1024

#elif TY == 18
#include "tables/iq3xxs_grid.h"
#include "blocks/iq3_xxs.h"
#define BB 98
#define GG_DEQ deq_iq3_xxs
#define GG_GRID iq3xxs_grid
#define GG_GRID_T uint32_t
#define GG_GRID_LEN 256

#elif TY == 21
#include "tables/iq3s_grid.h"
#include "blocks/iq3_s.h"
#define BB 110
#define GG_DEQ deq_iq3_s
#define GG_GRID iq3s_grid
#define GG_GRID_T uint32_t
#define GG_GRID_LEN 512

#elif TY == 20 || TY == 23
#include "tables/kvalues_iq4nl.h"
#include "blocks/iq4.h"
#if TY == 20
#undef BE
#define BE 32
#define BB 18
#define GG_DEQ deq_iq4_nl
#else
#define BB 136
#define GG_DEQ deq_iq4_xs
#endif

// IQ1's 8 KB grid stays in `constant` memory: staged, it costs the kernels more occupancy than its reads cost.
#elif TY == 19 || TY == 29
#include "tables/iq1s_grid_gpu.h"
#include "blocks/iq1.h"
#if TY == 19
#define BB 50
#define GG_DEQ deq_iq1_s
#else
#define BB 56
#define GG_DEQ deq_iq1_m
#endif

#else
#error "quant.h: no decoder for this TY"
#endif

#define UPB (BE / UNIT)
#define NB (K / BE)
#define ROWB (NB * BB)

#define GG_STAGE_LANE (simdgroup_index_in_threadgroup * threads_per_simdgroup + thread_index_in_simdgroup)
#define GG_STAGE_STEP (simdgroups_per_threadgroup * threads_per_simdgroup)

#if defined(GG_GRID) && !defined(GG_NO_STAGE)
#ifdef GG_DEQ_H
// The IQ2 grids of 8 magnitudes an entry stage as two half4 each (exact): a lookup skips the byte unpack.
#define GG_STAGE \
    threadgroup half4 gg_grid[2 * GG_GRID_LEN]; \
    for (uint gg_i = GG_STAGE_LANE; gg_i < GG_GRID_LEN; gg_i += GG_STAGE_STEP) { \
        const uint64_t gg_e = GG_GRID[gg_i]; \
        gg_grid[2 * gg_i] = half4(gg_grid4(uint32_t(gg_e))); \
        gg_grid[2 * gg_i + 1] = half4(gg_grid4(uint32_t(gg_e >> 32))); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define DEQ_AT(w, row, blk, u, o) GG_DEQ_H((w) + (size_t(row) * NB + (blk)) * BB, u, o, gg_grid)
#else
#define GG_STAGE \
    threadgroup GG_GRID_T gg_grid[GG_GRID_LEN]; \
    for (uint gg_i = GG_STAGE_LANE; gg_i < GG_GRID_LEN; gg_i += GG_STAGE_STEP) gg_grid[gg_i] = GG_GRID[gg_i]; \
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define DEQ_AT(w, row, blk, u, o) GG_DEQ((w) + (size_t(row) * NB + (blk)) * BB, u, o, gg_grid)
#endif
#else
#define GG_STAGE
#define DEQ_AT(w, row, blk, u, o) GG_DEQ((w) + (size_t(row) * NB + (blk)) * BB, u, o)
#endif

#ifndef DEQ_UNIT
#define DEQ_UNIT(w, row, u, o) DEQ_AT(w, row, (u) / UPB, (u) % UPB, o)
#endif
