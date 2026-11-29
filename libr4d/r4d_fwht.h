// r4d_fwht.h - a wave-local fast Walsh-Hadamard transform in registers, with no LDS and no barrier.
//
// A butterfly staged in LDS costs seven stages, each a read-modify-write of every element plus a
// __syncthreads() (about 28 LDS operations and 7 barriers per element), several times the rest of
// a rotated quantiser; the transform's arithmetic is a fraction of a percent.
//
// Mapping: one wave holds a `HAD`-wide block, VPL = HAD/32 contiguous values per lane, so lane l
// holds indices l*VPL .. l*VPL+VPL-1. A butterfly at stride h pairs index i with i+h:
//
//   h < VPL    both indices in the same lane     -- plain register arithmetic
//   h >= VPL   the partner is lane l + h/VPL     -- one lane exchange with mask h/VPL
//
// HAD/VPL is always 32, so the cross-lane masks are 1, 2, 4, 8, 16 at any HAD: five exchanges per
// register (r4d_xor_lane, DPP) and no barrier. The lane holding the low index keeps (v + partner),
// the high one (partner - v). The caller still needs one barrier before a whole-row reduction.
#pragma once
#include <hip/hip_runtime.h>
#include "r4d_common.h"

// `hi ? (o - v) : (v + o)` written as `o + (hi ? -v : v)`, with the sign flip one XOR against a
// stage-uniform mask, so there is no per-element select. Bit-identical: negation is exact and
// addition commutes.
template <int VPL, int MASK>
__device__ __forceinline__ void r4d_fwht_xstage(float* v, int lane) {
    const unsigned int sm = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
    for (int j = 0; j < VPL; j++) {
        const float o = r4d_xor_lane<MASK>(v[j]);
        v[j] = __int_as_float(__float_as_int(v[j]) ^ sm) + o;
    }
}

// In-register FWHT of a HAD-wide block held VPL = HAD/32 values per lane, lane-major.
// Unnormalised: the caller folds 1/sqrt(HAD) into whatever scale it already applies.
template <int HAD>
__device__ __forceinline__ void r4d_fwht_wave(float* v, int lane) {
    constexpr int VPL = HAD / 32;
    // in-lane stages: stride 1 .. VPL/2, entirely within this lane's registers
#pragma unroll
    for (int h = 1; h < VPL; h <<= 1) {
#pragma unroll
        for (int j = 0; j < VPL; j++) {
            if ((j & h) == 0) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    // cross-lane stages: stride VPL*mask for mask = 1, 2, 4, 8, 16
    r4d_fwht_xstage<VPL, 1>(v, lane);
    r4d_fwht_xstage<VPL, 2>(v, lane);
    r4d_fwht_xstage<VPL, 4>(v, lane);
    r4d_fwht_xstage<VPL, 8>(v, lane);
    r4d_fwht_xstage<VPL, 16>(v, lane);
}

// The same transform of a block a part of the wave holds: VPL contiguous values per lane and LPG
// adjacent lanes (a power of two, the block HAD = VPL * LPG wide, lane-major from a lane that is a
// multiple of LPG). Stages run by ascending stride as in r4d_fwht_wave, and a butterfly's two
// results do not depend on which lane holds which index, so any (VPL, LPG) with the same product
// gives the same bits: r4d_fwht_part<8, 16> over sixteen lanes is r4d_fwht_wave<128> over a wave.
template <int VPL, int LPG>
__device__ __forceinline__ void r4d_fwht_part(float* v, int lane) {
#pragma unroll
    for (int h = 1; h < VPL; h <<= 1) {
#pragma unroll
        for (int j = 0; j < VPL; j++) {
            if ((j & h) == 0) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    if constexpr (LPG > 1)  r4d_fwht_xstage<VPL, 1>(v, lane);
    if constexpr (LPG > 2)  r4d_fwht_xstage<VPL, 2>(v, lane);
    if constexpr (LPG > 4)  r4d_fwht_xstage<VPL, 4>(v, lane);
    if constexpr (LPG > 8)  r4d_fwht_xstage<VPL, 8>(v, lane);
    if constexpr (LPG > 16) r4d_fwht_xstage<VPL, 16>(v, lane);
}

// The same transform of a block held in a tile stride rather than lane-major: NT registers of eight
// contiguous values, register t of lane l covering column 16 * t + 8 * (l >> 4) + j of the
// 16 * NT-point block, so the block's index bits 0-2 are the register's element j, bit 3 is the half
// of the wave that holds that half of a tile and bits 4-6 are the register t. A matrix-core result
// fragment has this layout (r4d_mla_sink.hip's fused and single-slot out sites: an 8-tile block of
// 128 columns for two lanes sixteen apart), so the block's rotation needs these stages instead of
// r4d_fwht_wave's. Stage order is ascending stride as there, and a butterfly's two results do not
// depend on which lane holds which index, so r4d_fwht_tile<8> gives r4d_fwht_wave<128>'s bits on the
// same values. Unnormalised, as there.
template <int NT>
__device__ __forceinline__ void r4d_fwht_tile(v8f* v, int lane) {
    static_assert(NT >= 1 && !(NT & (NT - 1)), "NT tiles is a power of two");
    // strides 1, 2, 4: the eight contiguous values of one register
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if ((j & h) == 0) {
                    const float a = v[t][j], b = v[t][j + h];
                    v[t][j] = a + b;
                    v[t][j + h] = a - b;
                }
    // stride 8: the half of the wave that holds the other eight columns of a tile
#pragma unroll
    for (int t = 0; t < NT; ++t) r4d_fwht_xstage<8, 16>((float*)&v[t], lane);
    // strides 16, 32, ... : register t pairs register t + h
#pragma unroll
    for (int h = 1; h < NT; h <<= 1)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if ((t & h) == 0)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float a = v[t][j], b = v[t + h][j];
                    v[t][j] = a + b;
                    v[t + h][j] = a - b;
                }
}
