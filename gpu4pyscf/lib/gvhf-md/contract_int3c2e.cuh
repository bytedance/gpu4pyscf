/*
 * Copyright 2025-2026 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include "warp_size.h"
#include "gvhf-md/hermite_3c2e.cuh"

#define RT2_MAX         9
#define THREADS         128
#define L_AUX_MAX       6

// Full-wavefront lane mask for __shfl_*_sync warp reductions: 32 bits on wave32
// (NVIDIA / RDNA default) and 64 bits on wave64 (CDNA, or RDNA built with
// -mwavefrontsize64 -DWARP_SIZE=64). A 32-bit 0xffffffff literal on a 64-lane
// wavefront masks out lanes 32-63 and silently breaks the reduction.
#if WARP_SIZE == 64
#define WARP_FULL_MASK 0xffffffffffffffffULL
#else
#define WARP_FULL_MASK 0xffffffffU
#endif

/**
 * Advance the non-scalar Hermite components by one recurrence level. All lanes finish reading the
 * previous level before they overwrite shared storage.
 *
 * @param[in,out] Rt             Shared recurrence for one pair. The caller supplies the scalar
 *                               term.
 * @param[in]     rx             Pair center minus auxiliary center along x.
 * @param[in]     ry             Pair center minus auxiliary center along y.
 * @param[in]     rz             Pair center minus auxiliary center along z.
 * @param[in]     l              Highest total degree generated in this step.
 * @param[in]     nsq_per_block  Spacing of successive Rt components in doubles.
 * @param[in]     gout_id        First non-scalar component assigned to this lane, zero based.
 * @param[in]     gout_stride    Number of lanes sharing one recurrence.
 */
template <int RT_SIZE> __device__ inline
void iter_Rt_n(double *Rt, double rx, double ry, double rz, int l,
               int nsq_per_block, int gout_id, int gout_stride)
{
    setup_context();
    int nf2 = (l + 1) * (l + 2) / 2;
    int nf3 = nf2 * (l + 3) / 3;
    int offsets = nf3 * l / 4 - l; //l*(l+1)*(l+2)*(l+3)/24 - l;
    const uint16_t *p1 = c_Rt_idx + offsets;
    const int8_t *tuv_fac = c_Rt_tuv_fac + offsets;
    double Rt_tmp[RT_SIZE];
    nf2 -= 1; // Drop the first element in Rt. It is assigned outside
    nf3 -= 1;
    for (int n = 0; n < RT_SIZE; ++n) {
        int i = n * gout_stride + gout_id;
        if (i >= nf3) break;
        Rt_tmp[n] = tuv_fac[i] * Rt[p1[i]*nsq_per_block];
        if (i < l) {
            Rt_tmp[n] += rz * Rt[i*nsq_per_block];
        } else if (i < nf2) {
            Rt_tmp[n] += ry * Rt[(i-l)*nsq_per_block];
        } else {
            Rt_tmp[n] += rx * Rt[(i-nf2)*nsq_per_block];
        }
    }
    __syncthreads();
    for (int n = 0; n < RT_SIZE; ++n) {
        int i = n * gout_stride + gout_id;
        if (i >= nf3) break;
        Rt[(i+1)*nsq_per_block] = Rt_tmp[n];
    }
}

/**
 * Accumulate the allowed auxiliary degrees for one orbital Hermite component.
 *
 * @param[in,out] out            Partial result for component i.
 * @param[in]     Rt             Interleaved Hermite integrals for the current pair.
 * @param[in]     auxvec         Auxiliary Hermite coefficients with derivative phase applied.
 * @param[in]     p1_ij          Table mapping auxiliary and ij indices to a combined Rt index.
 * @param[in]     nf3ij          Hermite component count for one orbital pair.
 * @param[in]     i              Orbital Hermite component index.
 * @param[in]     nsp_per_block  Rt component stride in doubles.
 */
template <int L> __device__ inline
void _dot_aux(double& out, double *Rt, double *auxvec,
              const uint16_t *p1_ij, int nf3ij, int i, int nsp_per_block)
{
    if constexpr (L == 0) {
        out += Rt[p1_ij[0*nf3ij+i]*nsp_per_block] * auxvec[0];
    } else if constexpr (L == 1) {
        out += Rt[p1_ij[1*nf3ij+i]*nsp_per_block] * auxvec[1];
        out += Rt[p1_ij[2*nf3ij+i]*nsp_per_block] * auxvec[2];
        out += Rt[p1_ij[3*nf3ij+i]*nsp_per_block] * auxvec[3];
    } else if constexpr (L == 2) {
        out += Rt[p1_ij[0*nf3ij+i]*nsp_per_block] * auxvec[0];
        out += Rt[p1_ij[2*nf3ij+i]*nsp_per_block] * auxvec[2];
        out += Rt[p1_ij[4*nf3ij+i]*nsp_per_block] * auxvec[4];
        out += Rt[p1_ij[5*nf3ij+i]*nsp_per_block] * auxvec[5];
        out += Rt[p1_ij[7*nf3ij+i]*nsp_per_block] * auxvec[7];
        out += Rt[p1_ij[8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[9*nf3ij+i]*nsp_per_block] * auxvec[9];
    } else if constexpr (L == 3) {
        out += Rt[p1_ij[ 1*nf3ij+i]*nsp_per_block] * auxvec[1];
        out += Rt[p1_ij[ 3*nf3ij+i]*nsp_per_block] * auxvec[3];
        out += Rt[p1_ij[ 4*nf3ij+i]*nsp_per_block] * auxvec[4];
        out += Rt[p1_ij[ 6*nf3ij+i]*nsp_per_block] * auxvec[6];
        out += Rt[p1_ij[ 8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[ 9*nf3ij+i]*nsp_per_block] * auxvec[9];
        out += Rt[p1_ij[10*nf3ij+i]*nsp_per_block] * auxvec[10];
        out += Rt[p1_ij[12*nf3ij+i]*nsp_per_block] * auxvec[12];
        out += Rt[p1_ij[14*nf3ij+i]*nsp_per_block] * auxvec[14];
        out += Rt[p1_ij[15*nf3ij+i]*nsp_per_block] * auxvec[15];
        out += Rt[p1_ij[17*nf3ij+i]*nsp_per_block] * auxvec[17];
        out += Rt[p1_ij[18*nf3ij+i]*nsp_per_block] * auxvec[18];
        out += Rt[p1_ij[19*nf3ij+i]*nsp_per_block] * auxvec[19];
    } else if constexpr (L == 4) {
        out += Rt[p1_ij[ 0*nf3ij+i]*nsp_per_block] * auxvec[0];
        out += Rt[p1_ij[ 2*nf3ij+i]*nsp_per_block] * auxvec[2];
        out += Rt[p1_ij[ 4*nf3ij+i]*nsp_per_block] * auxvec[4];
        out += Rt[p1_ij[ 6*nf3ij+i]*nsp_per_block] * auxvec[6];
        out += Rt[p1_ij[ 8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[ 9*nf3ij+i]*nsp_per_block] * auxvec[9];
        out += Rt[p1_ij[11*nf3ij+i]*nsp_per_block] * auxvec[11];
        out += Rt[p1_ij[13*nf3ij+i]*nsp_per_block] * auxvec[13];
        out += Rt[p1_ij[14*nf3ij+i]*nsp_per_block] * auxvec[14];
        out += Rt[p1_ij[16*nf3ij+i]*nsp_per_block] * auxvec[16];
        out += Rt[p1_ij[18*nf3ij+i]*nsp_per_block] * auxvec[18];
        out += Rt[p1_ij[19*nf3ij+i]*nsp_per_block] * auxvec[19];
        out += Rt[p1_ij[21*nf3ij+i]*nsp_per_block] * auxvec[21];
        out += Rt[p1_ij[23*nf3ij+i]*nsp_per_block] * auxvec[23];
        out += Rt[p1_ij[24*nf3ij+i]*nsp_per_block] * auxvec[24];
        out += Rt[p1_ij[25*nf3ij+i]*nsp_per_block] * auxvec[25];
        out += Rt[p1_ij[27*nf3ij+i]*nsp_per_block] * auxvec[27];
        out += Rt[p1_ij[29*nf3ij+i]*nsp_per_block] * auxvec[29];
        out += Rt[p1_ij[30*nf3ij+i]*nsp_per_block] * auxvec[30];
        out += Rt[p1_ij[32*nf3ij+i]*nsp_per_block] * auxvec[32];
        out += Rt[p1_ij[33*nf3ij+i]*nsp_per_block] * auxvec[33];
        out += Rt[p1_ij[34*nf3ij+i]*nsp_per_block] * auxvec[34];
    } else if constexpr (L == 5) {
        out += Rt[p1_ij[ 1*nf3ij+i]*nsp_per_block] * auxvec[1];
        out += Rt[p1_ij[ 3*nf3ij+i]*nsp_per_block] * auxvec[3];
        out += Rt[p1_ij[ 5*nf3ij+i]*nsp_per_block] * auxvec[5];
        out += Rt[p1_ij[ 6*nf3ij+i]*nsp_per_block] * auxvec[6];
        out += Rt[p1_ij[ 8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[10*nf3ij+i]*nsp_per_block] * auxvec[10];
        out += Rt[p1_ij[12*nf3ij+i]*nsp_per_block] * auxvec[12];
        out += Rt[p1_ij[14*nf3ij+i]*nsp_per_block] * auxvec[14];
        out += Rt[p1_ij[15*nf3ij+i]*nsp_per_block] * auxvec[15];
        out += Rt[p1_ij[17*nf3ij+i]*nsp_per_block] * auxvec[17];
        out += Rt[p1_ij[19*nf3ij+i]*nsp_per_block] * auxvec[19];
        out += Rt[p1_ij[20*nf3ij+i]*nsp_per_block] * auxvec[20];
        out += Rt[p1_ij[21*nf3ij+i]*nsp_per_block] * auxvec[21];
        out += Rt[p1_ij[23*nf3ij+i]*nsp_per_block] * auxvec[23];
        out += Rt[p1_ij[25*nf3ij+i]*nsp_per_block] * auxvec[25];
        out += Rt[p1_ij[27*nf3ij+i]*nsp_per_block] * auxvec[27];
        out += Rt[p1_ij[29*nf3ij+i]*nsp_per_block] * auxvec[29];
        out += Rt[p1_ij[30*nf3ij+i]*nsp_per_block] * auxvec[30];
        out += Rt[p1_ij[32*nf3ij+i]*nsp_per_block] * auxvec[32];
        out += Rt[p1_ij[34*nf3ij+i]*nsp_per_block] * auxvec[34];
        out += Rt[p1_ij[35*nf3ij+i]*nsp_per_block] * auxvec[35];
        out += Rt[p1_ij[37*nf3ij+i]*nsp_per_block] * auxvec[37];
        out += Rt[p1_ij[39*nf3ij+i]*nsp_per_block] * auxvec[39];
        out += Rt[p1_ij[40*nf3ij+i]*nsp_per_block] * auxvec[40];
        out += Rt[p1_ij[42*nf3ij+i]*nsp_per_block] * auxvec[42];
        out += Rt[p1_ij[44*nf3ij+i]*nsp_per_block] * auxvec[44];
        out += Rt[p1_ij[45*nf3ij+i]*nsp_per_block] * auxvec[45];
        out += Rt[p1_ij[46*nf3ij+i]*nsp_per_block] * auxvec[46];
        out += Rt[p1_ij[48*nf3ij+i]*nsp_per_block] * auxvec[48];
        out += Rt[p1_ij[50*nf3ij+i]*nsp_per_block] * auxvec[50];
        out += Rt[p1_ij[51*nf3ij+i]*nsp_per_block] * auxvec[51];
        out += Rt[p1_ij[53*nf3ij+i]*nsp_per_block] * auxvec[53];
        out += Rt[p1_ij[54*nf3ij+i]*nsp_per_block] * auxvec[54];
        out += Rt[p1_ij[55*nf3ij+i]*nsp_per_block] * auxvec[55];
    } else if constexpr (L == 6) {
        out += Rt[p1_ij[ 0*nf3ij+i]*nsp_per_block] * auxvec[0];
        out += Rt[p1_ij[ 2*nf3ij+i]*nsp_per_block] * auxvec[2];
        out += Rt[p1_ij[ 4*nf3ij+i]*nsp_per_block] * auxvec[4];
        out += Rt[p1_ij[ 6*nf3ij+i]*nsp_per_block] * auxvec[6];
        out += Rt[p1_ij[ 8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[10*nf3ij+i]*nsp_per_block] * auxvec[10];
        out += Rt[p1_ij[12*nf3ij+i]*nsp_per_block] * auxvec[12];
        out += Rt[p1_ij[13*nf3ij+i]*nsp_per_block] * auxvec[13];
        out += Rt[p1_ij[15*nf3ij+i]*nsp_per_block] * auxvec[15];
        out += Rt[p1_ij[17*nf3ij+i]*nsp_per_block] * auxvec[17];
        out += Rt[p1_ij[19*nf3ij+i]*nsp_per_block] * auxvec[19];
        out += Rt[p1_ij[21*nf3ij+i]*nsp_per_block] * auxvec[21];
        out += Rt[p1_ij[22*nf3ij+i]*nsp_per_block] * auxvec[22];
        out += Rt[p1_ij[24*nf3ij+i]*nsp_per_block] * auxvec[24];
        out += Rt[p1_ij[26*nf3ij+i]*nsp_per_block] * auxvec[26];
        out += Rt[p1_ij[27*nf3ij+i]*nsp_per_block] * auxvec[27];
        out += Rt[p1_ij[29*nf3ij+i]*nsp_per_block] * auxvec[29];
        out += Rt[p1_ij[31*nf3ij+i]*nsp_per_block] * auxvec[31];
        out += Rt[p1_ij[33*nf3ij+i]*nsp_per_block] * auxvec[33];
        out += Rt[p1_ij[34*nf3ij+i]*nsp_per_block] * auxvec[34];
        out += Rt[p1_ij[36*nf3ij+i]*nsp_per_block] * auxvec[36];
        out += Rt[p1_ij[38*nf3ij+i]*nsp_per_block] * auxvec[38];
        out += Rt[p1_ij[40*nf3ij+i]*nsp_per_block] * auxvec[40];
        out += Rt[p1_ij[42*nf3ij+i]*nsp_per_block] * auxvec[42];
        out += Rt[p1_ij[43*nf3ij+i]*nsp_per_block] * auxvec[43];
        out += Rt[p1_ij[45*nf3ij+i]*nsp_per_block] * auxvec[45];
        out += Rt[p1_ij[47*nf3ij+i]*nsp_per_block] * auxvec[47];
        out += Rt[p1_ij[48*nf3ij+i]*nsp_per_block] * auxvec[48];
        out += Rt[p1_ij[49*nf3ij+i]*nsp_per_block] * auxvec[49];
        out += Rt[p1_ij[51*nf3ij+i]*nsp_per_block] * auxvec[51];
        out += Rt[p1_ij[53*nf3ij+i]*nsp_per_block] * auxvec[53];
        out += Rt[p1_ij[55*nf3ij+i]*nsp_per_block] * auxvec[55];
        out += Rt[p1_ij[57*nf3ij+i]*nsp_per_block] * auxvec[57];
        out += Rt[p1_ij[58*nf3ij+i]*nsp_per_block] * auxvec[58];
        out += Rt[p1_ij[60*nf3ij+i]*nsp_per_block] * auxvec[60];
        out += Rt[p1_ij[62*nf3ij+i]*nsp_per_block] * auxvec[62];
        out += Rt[p1_ij[63*nf3ij+i]*nsp_per_block] * auxvec[63];
        out += Rt[p1_ij[65*nf3ij+i]*nsp_per_block] * auxvec[65];
        out += Rt[p1_ij[67*nf3ij+i]*nsp_per_block] * auxvec[67];
        out += Rt[p1_ij[68*nf3ij+i]*nsp_per_block] * auxvec[68];
        out += Rt[p1_ij[70*nf3ij+i]*nsp_per_block] * auxvec[70];
        out += Rt[p1_ij[72*nf3ij+i]*nsp_per_block] * auxvec[72];
        out += Rt[p1_ij[73*nf3ij+i]*nsp_per_block] * auxvec[73];
        out += Rt[p1_ij[74*nf3ij+i]*nsp_per_block] * auxvec[74];
        out += Rt[p1_ij[76*nf3ij+i]*nsp_per_block] * auxvec[76];
        out += Rt[p1_ij[78*nf3ij+i]*nsp_per_block] * auxvec[78];
        out += Rt[p1_ij[79*nf3ij+i]*nsp_per_block] * auxvec[79];
        out += Rt[p1_ij[81*nf3ij+i]*nsp_per_block] * auxvec[81];
        out += Rt[p1_ij[82*nf3ij+i]*nsp_per_block] * auxvec[82];
        out += Rt[p1_ij[83*nf3ij+i]*nsp_per_block] * auxvec[83];
    }
}

/**
 * Contract only degree L when the spherical auxiliary projection eliminates lower-degree traces.
 *
 * @param[in,out] out            Partial result for component i.
 * @param[in]     Rt             Interleaved Hermite integrals for the current pair.
 * @param[in]     auxvec         Auxiliary Hermite coefficients with derivative phase applied.
 * @param[in]     p1_ij          Table mapping auxiliary and ij indices to a combined Rt index.
 * @param[in]     nf3ij          Hermite component count for one orbital pair.
 * @param[in]     i              Orbital Hermite component index.
 * @param[in]     nsp_per_block  Rt component stride in doubles.
 */
template <int L> __device__ inline
void _dot_aux_top(double& out, double *Rt, double *auxvec,
                  const uint16_t *p1_ij, int nf3ij, int i, int nsp_per_block)
{
    if constexpr (L == 2) {
        out += Rt[p1_ij[2*nf3ij+i]*nsp_per_block] * auxvec[2];
        out += Rt[p1_ij[4*nf3ij+i]*nsp_per_block] * auxvec[4];
        out += Rt[p1_ij[5*nf3ij+i]*nsp_per_block] * auxvec[5];
        out += Rt[p1_ij[7*nf3ij+i]*nsp_per_block] * auxvec[7];
        out += Rt[p1_ij[8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[9*nf3ij+i]*nsp_per_block] * auxvec[9];
    } else if constexpr (L == 3) {
        out += Rt[p1_ij[ 3*nf3ij+i]*nsp_per_block] * auxvec[3];
        out += Rt[p1_ij[ 6*nf3ij+i]*nsp_per_block] * auxvec[6];
        out += Rt[p1_ij[ 8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[ 9*nf3ij+i]*nsp_per_block] * auxvec[9];
        out += Rt[p1_ij[12*nf3ij+i]*nsp_per_block] * auxvec[12];
        out += Rt[p1_ij[14*nf3ij+i]*nsp_per_block] * auxvec[14];
        out += Rt[p1_ij[15*nf3ij+i]*nsp_per_block] * auxvec[15];
        out += Rt[p1_ij[17*nf3ij+i]*nsp_per_block] * auxvec[17];
        out += Rt[p1_ij[18*nf3ij+i]*nsp_per_block] * auxvec[18];
        out += Rt[p1_ij[19*nf3ij+i]*nsp_per_block] * auxvec[19];
    } else if constexpr (L == 4) {
        out += Rt[p1_ij[ 4*nf3ij+i]*nsp_per_block] * auxvec[4];
        out += Rt[p1_ij[ 8*nf3ij+i]*nsp_per_block] * auxvec[8];
        out += Rt[p1_ij[11*nf3ij+i]*nsp_per_block] * auxvec[11];
        out += Rt[p1_ij[13*nf3ij+i]*nsp_per_block] * auxvec[13];
        out += Rt[p1_ij[14*nf3ij+i]*nsp_per_block] * auxvec[14];
        out += Rt[p1_ij[18*nf3ij+i]*nsp_per_block] * auxvec[18];
        out += Rt[p1_ij[21*nf3ij+i]*nsp_per_block] * auxvec[21];
        out += Rt[p1_ij[23*nf3ij+i]*nsp_per_block] * auxvec[23];
        out += Rt[p1_ij[24*nf3ij+i]*nsp_per_block] * auxvec[24];
        out += Rt[p1_ij[27*nf3ij+i]*nsp_per_block] * auxvec[27];
        out += Rt[p1_ij[29*nf3ij+i]*nsp_per_block] * auxvec[29];
        out += Rt[p1_ij[30*nf3ij+i]*nsp_per_block] * auxvec[30];
        out += Rt[p1_ij[32*nf3ij+i]*nsp_per_block] * auxvec[32];
        out += Rt[p1_ij[33*nf3ij+i]*nsp_per_block] * auxvec[33];
        out += Rt[p1_ij[34*nf3ij+i]*nsp_per_block] * auxvec[34];
    }
}

/**
 * Geometry shared by both contraction directions. In units of one double,
 * data holds the following arrays in sequence, with each ffloat occupying
 * one slot as a high and low FP32 word.
 *
 * @verbatim
 * [5,stride]       Pair x, y, z, u = 1/(ai+aj), w = 2*pi^(5/2)*u^(3/2)
 * [stride,2]       Split u and w for each pair
 * [naux_shells,7]  Shell x, y, z, v = 1/ak, v^(3/2), split v and v^(3/2)
 * @endverbatim
 *
 * When map is present, map[p] + map[stride + ksh - envs.nbas] selects a
 * theta row containing 1/(u+v) and w*v^(3/2)/sqrt(u+v). The packed pointer
 * addresses split Hermite inputs. See packed_row_safe for the row marker.
 * spherical indicates that the auxiliary basis uses spherical harmonics.
 */
struct PairGeometry {
    const double *data;
    int stride;
    const int *map;
    const double *theta;
    const ffloat *packed;
    bool spherical;
};

/**
 * Use shared-memory recurrence for a pair batch and one auxiliary shell. Reduce the contributions
 * from the orbital pairs before updating the shell.
 *
 * @param[in]     envs              Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk                Read orbital Hermite density from jk.dm and add to Cartesian
 *                                  auxiliary jk.vj.
 * @param[in]     shl_pair_offsets  Pair boundaries for batches of a common angular type.
 * @param[in]     bas_ij_idx        Orbital shell pair ids encoded as i*envs.nbas+j.
 * @param[in]     pair_ij_loc       Cumulative Hermite counts giving the coefficient base of each
 *                                  batch.
 * @param[in]     nsp_lookup        Pairs per block indexed by (lij,lk), with L_AUX_MAX+1 columns.
 * @param[in]     ksh               Auxiliary shell index in the combined basis.
 * @param[in]     geom              Pair and shell geometry, optional exponent cache and split
 *                                  coefficients.
 */
template <int LK, int RT_SIZE> __device__ inline
void unrolled_contract_int3c2e(RysIntEnvVars& envs, MDMatrix& jk,
                               int *shl_pair_offsets, uint32_t *bas_ij_idx,
                               int *pair_ij_loc, int *nsp_lookup, int ksh,
                               const PairGeometry& geom)
{
    setup_context();
    __syncthreads();

    DECLARE_SHARED(int, shl_pair0);
    DECLARE_SHARED(int, shl_pair1);
    DECLARE_SHARED(int, order);
    DECLARE_SHARED(int, nf3ij);
    DECLARE_SHARED(int, nsp_per_block);
    DECLARE_SHARED(int, Rt_stride);
    DYNAMIC_SHARED_PTR(double, shared_memory);
    constexpr int lk = LK;
    constexpr int nfk = (lk + 1) * (lk + 2) / 2;
    constexpr int nf3k = nfk * (lk + 3) / 3;
    int sp_block_id = blockIdx_y;
    int thread_id = threadIdx_x;
    int *bas = envs.bas;
    double *env = envs.env;
    if (thread_id == 0) {
        shl_pair0 = shl_pair_offsets[sp_block_id];
        shl_pair1 = shl_pair_offsets[sp_block_id+1];
    }
    __syncthreads();
    int bas_ij0 = bas_ij_idx[shl_pair0];
    int ish0 = bas_ij0 / envs.nbas;
    int jsh0 = bas_ij0 % envs.nbas;
    int li = bas[ANG_OF + ish0*BAS_SLOTS];
    int lj = bas[ANG_OF + jsh0*BAS_SLOTS];
    int lij = li + lj;
    if (thread_id == 0) {
        order = lij + lk;
        nf3ij = (lij+1)*(lij+2)*(lij+3) / 6;
        nsp_per_block = nsp_lookup[lij*(L_AUX_MAX+1)+lk];
        Rt_stride = blockDim_x / nsp_per_block;
    }
    __syncthreads();
    int sp_id = thread_id % nsp_per_block;
    int Rt_id = thread_id / nsp_per_block;

    double *gamma_inc = shared_memory + sp_id;
    double *Rt = shared_memory + (order+1) * nsp_per_block + sp_id;
    const uint16_t *p1_ij = Rt2_kl_ij + Rt2_idx_offsets[lij*RT2_MAX+lk];
    constexpr HermiteComponents<LK> aux_terms;
    const double *rk_geom = geom.data + 7*(geom.stride + ksh - envs.nbas);
    const double ck_raw = env[bas[ksh*BAS_SLOTS+PTR_COEFF]];
    const double ak = env[bas[ksh*BAS_SLOTS+PTR_EXP]];
    double vj_xyz[nf3k];
#pragma unroll
    for (int n = 0; n < nf3k; ++n) {
        vj_xyz[n] = 0;
    }
    for (int pair_ij = shl_pair0+sp_id; pair_ij < shl_pair1+sp_id; pair_ij += nsp_per_block) {
        __syncthreads();
        int p = pair_ij < shl_pair1 ? pair_ij : shl_pair0;
        double xpq = geom.data[p] - rk_geom[0];
        double ypq = geom.data[p + geom.stride] - rk_geom[1];
        double zpq = geom.data[p + 2*geom.stride] - rk_geom[2];
        if (Rt_id == 0) {
            if (pair_ij >= shl_pair1) {
                for (int n = 0; n <= order; ++n) gamma_inc[n*nsp_per_block] = 0.;
            } else {
                double rr = xpq*xpq + ypq*ypq + zpq*zpq;
                double u = geom.data[p + 3*geom.stride];
                double c4 = geom.data[p + 4*geom.stride];
                if (jk.omega == 0.) {
                    double cutoff_m = (double)boys_cutoff(order);
                    double theta = 0., fac = 0., arg = 0.;
                    bool far;
                    if (geom.map) {
                        int idx = geom.map[p] + geom.map[geom.stride + ksh - envs.nbas];
                        double2 item = ((const double2 *)geom.theta)[idx];
                        theta = D2X(item);
                        fac = D2Y(item) * ck_raw;
                        arg = theta * rr;
                        far = (arg >= cutoff_m);
                    } else {
                        far = (rr >= cutoff_m * (u + rk_geom[3]));
                        if (!far) {
                            double s = rsqrt(u + rk_geom[3]);
                            theta = s * s;
                            fac = (c4 * rk_geom[4] * ck_raw) * s;
                            arg = theta * rr;
                        }
                    }
                    if (far) {
                        constexpr double HALF_SQRT_PI = 0.88622692545275801365;
                        double inv = rsqrt(rr), inv2 = inv * inv;
                        double f = (c4 * rk_geom[4] * ck_raw) * (HALF_SQRT_PI * inv);
                        gamma_inc[0] = f;
                        for (int n = 1; n <= order; ++n) {
                            f *= (1 - 2*n) * inv2;
                            gamma_inc[n*nsp_per_block] = f;
                        }
                    } else {
                        boys_taylor(jk.boys[order], gamma_inc, arg, order, nsp_per_block);
                        double a2 = -2. * theta;
                        for (int n = 0; n <= order; ++n) {
                            gamma_inc[n*nsp_per_block] *= fac;
                            fac *= a2;
                        }
                    }
                } else {
                    double s = rsqrt(u + rk_geom[3]);
                    double theta = s * s;
                    double fac = (c4 * rk_geom[4] * ck_raw) * s;
                    boys_fn(jk.boys, gamma_inc, theta, rr, jk.omega, fac, order, 0, nsp_per_block);
                }
            }
        }
        if (Rt_id == 0) {
            Rt[0] = gamma_inc[order*nsp_per_block];
            if (order >= 1) {
                double _Rt_0 = Rt[0];
                Rt[1*nsp_per_block] = zpq * _Rt_0;
                Rt[2*nsp_per_block] = ypq * _Rt_0;
                Rt[3*nsp_per_block] = xpq * _Rt_0;
                Rt[0] = gamma_inc[(order-1)*nsp_per_block];
            }
            if (order >= 2) {
                double _Rt_0 = Rt[0];
                double _Rt_1 = Rt[1*nsp_per_block];
                double _Rt_2 = Rt[2*nsp_per_block];
                double _Rt_3 = Rt[3*nsp_per_block];
                Rt[1*nsp_per_block] = zpq * _Rt_0;
                Rt[2*nsp_per_block] = zpq * _Rt_1 + _Rt_0;
                Rt[3*nsp_per_block] = ypq * _Rt_0;
                Rt[4*nsp_per_block] = ypq * _Rt_1;
                Rt[5*nsp_per_block] = ypq * _Rt_2 + _Rt_0;
                Rt[6*nsp_per_block] = xpq * _Rt_0;
                Rt[7*nsp_per_block] = xpq * _Rt_1;
                Rt[8*nsp_per_block] = xpq * _Rt_2;
                Rt[9*nsp_per_block] = xpq * _Rt_3 + _Rt_0;
                Rt[0] = gamma_inc[(order-2)*nsp_per_block];
            }
        }
        for (int n = 3; n <= order; ++n) {
            __syncthreads();
            iter_Rt_n<RT_SIZE>(Rt, xpq, ypq, zpq, n, nsp_per_block, Rt_id, Rt_stride);
            if (Rt_id == 0) {
                Rt[0] = gamma_inc[(order-n)*nsp_per_block];
            }
        }
        __syncthreads();

        if (pair_ij < shl_pair1) {
            int ij_loc0 = pair_ij_loc[shl_pair0] + (pair_ij - shl_pair0);
            const double *dm = jk.dm + ij_loc0;
            if (geom.spherical) {
                for (int i = Rt_id; i < nf3ij; i += Rt_stride) {
                    double dm_ij = dm[i*(shl_pair1-shl_pair0)];
#pragma unroll
                    for (int k = 0; k < nf3k; k++) {
                        Component b = aux_terms.xyz[k];
                        if (b.x + b.y + b.z == LK) {
                            double s = Rt[p1_ij[k * nf3ij + i]*nsp_per_block];
                            vj_xyz[k] += s * dm_ij;
                        }
                    }
                }
            } else {
                for (int i = Rt_id; i < nf3ij; i += Rt_stride) {
                    double dm_ij = dm[i*(shl_pair1-shl_pair0)];
#pragma unroll
                    for (int k = 0; k < nf3k; k++) {
                        Component b = aux_terms.xyz[k];
                        if ((b.x + b.y + b.z + LK) % 2 == 0) {
                            double s = Rt[p1_ij[k * nf3ij + i]*nsp_per_block];
                            vj_xyz[k] += s * dm_ij;
                        }
                    }
                }
            }
        }
    }
    if constexpr (LK % 2 != 0) {
#pragma unroll
        for (int k = 0; k < nf3k; k++) {
            Component b = aux_terms.xyz[k];
            if ((b.x + b.y + b.z + LK) % 2 == 0) {
                vj_xyz[k] = -vj_xyz[k];
            }
        }
    }

    __syncthreads();
    double vj_aux[nfk];
    if (geom.spherical) dot_Et_top_3c<LK>(vj_aux, vj_xyz, ak);
    else dot_Et_3c<LK>(vj_aux, vj_xyz, ak);
    int *ao_loc = envs.ao_loc;
    int k0 = ao_loc[ksh] - ao_loc[envs.nbas];
    int lane = thread_id % WARP_SIZE;
    int wid  = thread_id / WARP_SIZE;
    constexpr int nwarps = THREADS / WARP_SIZE;
#pragma unroll
    for (int k = 0; k < nfk; k++) {
        double val = vj_aux[k];
        for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(WARP_FULL_MASK, val, offset, WARP_SIZE);
        }
        if (lane == 0) {
            shared_memory[k * nwarps + wid] = val;
        }
    }
    __syncthreads();
    for (int k = thread_id; k < nfk; k += THREADS) {
        double val = 0.;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            val += shared_memory[k * nwarps + w];
        }
        atomicAdd(jk.vj + k0 + k, val);
    }
}

/**
 * Distribute the orbital components across lanes when a full recurrence is too large for one
 * thread. Each lane accumulates its components over the auxiliary batch.
 *
 * Each lane handles at most IJ_SIZE components starting at Rt_id and advancing by Rt_stride.
 * The bound depends on LK and the block dimensions chosen in j_engine_3c2e.py.
 *
 * @param[in]     envs              Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk                Read auxiliary Hermite coefficients from jk.dm and add to
 *                                  orbital Hermite jk.vj.
 * @param[in]     shl_pair_offsets  Pair boundaries for batches of a common angular type.
 * @param[in]     ksh_offsets       Auxiliary batch boundaries in the combined shell list.
 * @param[in]     bas_ij_idx        Orbital shell pair ids encoded as i*envs.nbas+j.
 * @param[in]     pair_ij_loc       Cumulative Hermite counts giving the coefficient base of each
 *                                  batch.
 * @param[in]     aux_loc           Auxiliary Hermite offsets indexed relative to envs.nbas.
 * @param[in]     nsp_lookup        Pairs per block indexed by (lij,lk), with L_AUX_MAX+1 columns.
 * @param[in]     geom              Pair and shell geometry, optional exponent cache and split
 *                                  coefficients.
 */
template <int LK, int IJ_SIZE, int RT_SIZE> __device__ inline
void unroll_contract_auxvec(RysIntEnvVars& envs, MDMatrix& jk,
                            int *shl_pair_offsets, int *ksh_offsets,
                            uint32_t *bas_ij_idx, int *pair_ij_loc,
                            int *aux_loc, int *nsp_lookup,
                            const PairGeometry& geom)
{
    setup_context();

    DECLARE_SHARED(int, shl_pair0);
    DECLARE_SHARED(int, shl_pair1);
    DECLARE_SHARED(int, ksh0);
    DECLARE_SHARED(int, ksh1);
    DECLARE_SHARED(int, order);
    DECLARE_SHARED(int, nf3ij);
    DECLARE_SHARED(int, nsp_per_block);
    DECLARE_SHARED(int, Rt_stride);
    DYNAMIC_SHARED_PTR(double, shared_memory);
    constexpr int lk = LK;
    constexpr int nfk = (lk + 1) * (lk + 2) / 2;
    constexpr int nf3k = nfk * (lk + 3) / 3;
    int sp_block_id = gridDim_x - blockIdx_x - 1;
    int ksh_block_id = gridDim_y - blockIdx_y - 1;
    int thread_id = threadIdx_x;
    int *bas = envs.bas;
    if (thread_id == 0) {
        ksh0 = ksh_offsets[ksh_block_id];
        ksh1 = ksh_offsets[ksh_block_id+1];
        shl_pair0 = shl_pair_offsets[sp_block_id];
        shl_pair1 = shl_pair_offsets[sp_block_id+1];
    }
    __syncthreads();
    int bas_ij0 = bas_ij_idx[shl_pair0];
    int ish0 = bas_ij0 / envs.nbas;
    int jsh0 = bas_ij0 % envs.nbas;
    int li = bas[ANG_OF + ish0*BAS_SLOTS];
    int lj = bas[ANG_OF + jsh0*BAS_SLOTS];
    int lij = li + lj;
    if (thread_id == 0) {
        order = lij + lk;
        nf3ij = (lij+1)*(lij+2)*(lij+3) / 6;
        nsp_per_block = nsp_lookup[lij*(L_AUX_MAX+1)+lk];
        Rt_stride = blockDim_x / nsp_per_block;
    }
    __syncthreads();
    int sp_id = thread_id % nsp_per_block;
    int Rt_id = thread_id / nsp_per_block;
    double *auxvec_cache = shared_memory;
    double *gamma_inc = auxvec_cache + nf3k + sp_id;
    double *Rt = gamma_inc + (order+1) * nsp_per_block;
    const uint16_t *p1_ij = Rt2_kl_ij + Rt2_idx_offsets[lij*RT2_MAX+lk];
    const int8_t *efg_phase = c_Rt2_efg_phase + Rt2_idx_offsets[lk];
    double *auxvec = jk.dm;

    for (int pair_ij = shl_pair0+sp_id; pair_ij < shl_pair1+sp_id; pair_ij += nsp_per_block) {
        double vj_xyz[IJ_SIZE];
#pragma unroll
        for (int n = 0; n < IJ_SIZE; ++n) {
            vj_xyz[n] = 0;
        }
        int p = pair_ij < shl_pair1 ? pair_ij : shl_pair0;
        double xij = geom.data[p];
        double yij = geom.data[p + geom.stride];
        double zij = geom.data[p + 2*geom.stride];
        double u_ij = 0., c4_ij = 0.;
        int map_p = 0;
        if (Rt_id == 0 && pair_ij < shl_pair1) {
            u_ij = geom.data[p + 3*geom.stride];
            c4_ij = geom.data[p + 4*geom.stride];
            if (geom.map) map_p = geom.map[p];
        }

        for (int ksh = ksh0; ksh < ksh1; ++ksh) {
            __syncthreads();
            int k_loc0 = aux_loc[ksh - envs.nbas];
            if (thread_id < nf3k) {
                auxvec_cache[thread_id] = efg_phase[thread_id] *
                    auxvec[k_loc0+thread_id];
            }
            const double *rk_geom = geom.data + 7*(geom.stride + ksh - envs.nbas);
            double xpq = xij - rk_geom[0];
            double ypq = yij - rk_geom[1];
            double zpq = zij - rk_geom[2];
            if (Rt_id == 0) {
                if (pair_ij >= shl_pair1) {
                    for (int n = 0; n <= order; ++n) gamma_inc[n*nsp_per_block] = 0.;
                } else {
                    double rr = xpq*xpq + ypq*ypq + zpq*zpq;
                    if (jk.omega == 0.) {
                        double cutoff_m = (double)boys_cutoff(order);
                        double theta = 0., fac = 0., arg = 0.;
                        bool far;
                        if (geom.map) {
                            int idx = map_p + geom.map[geom.stride + ksh - envs.nbas];
                            double2 item = ((const double2 *)geom.theta)[idx];
                            theta = D2X(item);
                            fac = D2Y(item);
                            arg = theta * rr;
                            far = (arg >= cutoff_m);
                        } else {
                            far = (rr >= cutoff_m * (u_ij + rk_geom[3]));
                            if (!far) {
                                double s = rsqrt(u_ij + rk_geom[3]);
                                theta = s * s;
                                fac = (c4_ij * rk_geom[4]) * s;
                                arg = theta * rr;
                            }
                        }
                        if (far) {
                            constexpr double HALF_SQRT_PI = 0.88622692545275801365;
                            double inv = rsqrt(rr), inv2 = inv * inv;
                            double f = (c4_ij * rk_geom[4]) * (HALF_SQRT_PI * inv);
                            gamma_inc[0] = f;
                            for (int n = 1; n <= order; ++n) {
                                f *= (1 - 2*n) * inv2;
                                gamma_inc[n*nsp_per_block] = f;
                            }
                        } else {
                            boys_taylor(jk.boys[order], gamma_inc, arg, order, nsp_per_block);
                            double a2 = -2. * theta;
                            for (int n = 0; n <= order; ++n) {
                                gamma_inc[n*nsp_per_block] *= fac;
                                fac *= a2;
                            }
                        }
                    } else {
                        double s = rsqrt(u_ij + rk_geom[3]);
                        double theta = s * s;
                        double fac = (c4_ij * rk_geom[4]) * s;
                        boys_fn(jk.boys, gamma_inc, theta, rr, jk.omega, fac, order, 0, nsp_per_block);
                    }
                }
            }
            if (Rt_id == 0) {
                Rt[0] = gamma_inc[order*nsp_per_block];
                if (order >= 1) {
                    double _Rt_0 = Rt[0];
                    Rt[1*nsp_per_block] = zpq * _Rt_0;
                    Rt[2*nsp_per_block] = ypq * _Rt_0;
                    Rt[3*nsp_per_block] = xpq * _Rt_0;
                    Rt[0] = gamma_inc[(order-1)*nsp_per_block];
                }
                if (order >= 2) {
                    double _Rt_0 = Rt[0];
                    double _Rt_1 = Rt[1*nsp_per_block];
                    double _Rt_2 = Rt[2*nsp_per_block];
                    double _Rt_3 = Rt[3*nsp_per_block];
                    Rt[1*nsp_per_block] = zpq * _Rt_0;
                    Rt[2*nsp_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3*nsp_per_block] = ypq * _Rt_0;
                    Rt[4*nsp_per_block] = ypq * _Rt_1;
                    Rt[5*nsp_per_block] = ypq * _Rt_2 + _Rt_0;
                    Rt[6*nsp_per_block] = xpq * _Rt_0;
                    Rt[7*nsp_per_block] = xpq * _Rt_1;
                    Rt[8*nsp_per_block] = xpq * _Rt_2;
                    Rt[9*nsp_per_block] = xpq * _Rt_3 + _Rt_0;
                    Rt[0] = gamma_inc[(order-2)*nsp_per_block];
                }
            }
            for (int n = 3; n <= order; ++n) {
                __syncthreads();
                iter_Rt_n<RT_SIZE>(Rt, xpq, ypq, zpq, n, nsp_per_block, Rt_id, Rt_stride);
                if (Rt_id == 0) {
                    Rt[0] = gamma_inc[(order-n)*nsp_per_block];
                }
            }
            __syncthreads();

            if (pair_ij < shl_pair1) {
                if constexpr (LK >= 2 && LK <= 4) {
                    if (geom.spherical) {
#pragma unroll
                        for (int n = 0, i = Rt_id; n < IJ_SIZE; ++n, i += Rt_stride) {
                            if (i >= nf3ij) break;
                            _dot_aux_top<LK>(vj_xyz[n], Rt, auxvec_cache, p1_ij, nf3ij, i,
                                             nsp_per_block);
                        }
                    } else {
#pragma unroll
                        for (int n = 0, i = Rt_id; n < IJ_SIZE; ++n, i += Rt_stride) {
                            if (i >= nf3ij) break;
                            _dot_aux<LK>(vj_xyz[n], Rt, auxvec_cache, p1_ij, nf3ij, i,
                                         nsp_per_block);
                        }
                    }
                } else {
#pragma unroll
                    for (int n = 0, i = Rt_id; n < IJ_SIZE; ++n, i += Rt_stride) {
                        if (i >= nf3ij) break;
                        _dot_aux<LK>(vj_xyz[n], Rt, auxvec_cache, p1_ij, nf3ij, i,
                                     nsp_per_block);
                    }
                }
            }
        }

        if (pair_ij < shl_pair1) {
            int ij_loc0 = pair_ij_loc[shl_pair0] + (pair_ij - shl_pair0);
#pragma unroll
            for (int n = 0, i = Rt_id; n < IJ_SIZE; ++n, i += Rt_stride) {
                if (i >= nf3ij) break;
                atomicAdd(jk.vj+ij_loc0+i*(shl_pair1-shl_pair0), vj_xyz[n]);
            }
        }
    }
}

// Shared-memory recurrence for batches outside either mode's specialized kernels.
__device__ static inline void contract_dm_general(RysIntEnvVars &envs, MDMatrix &jk,
        int *shl_pair_offsets, uint32_t *bas_ij_idx, int *pair_ij_loc, int *nsp_lookup,
        PairGeometry geom, int lk, int ksh0, int ksh1)
{
    switch (lk) {
    case 0:
        for (int ksh = ksh0; ksh < ksh1; ++ksh)
            unrolled_contract_int3c2e<0,42>(envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, ksh, geom);
        break;
    case 1:
        for (int ksh = ksh0; ksh < ksh1; ++ksh)
            unrolled_contract_int3c2e<1,42>(envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, ksh, geom);
        break;
    case 2: unrolled_contract_int3c2e<2,42>(envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, ksh0, geom); break;
    case 3: unrolled_contract_int3c2e<3,42>(envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, ksh0, geom); break;
    case 4: unrolled_contract_int3c2e<4,42>(envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, ksh0, geom); break;
    case 5: unrolled_contract_int3c2e<5,42>(envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, ksh0, geom); break;
    case 6: unrolled_contract_int3c2e<6,30>(envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, ksh0, geom); break;
    }
}

__device__ static inline void contract_auxvec_general(RysIntEnvVars &envs, MDMatrix &jk,
        int *shl_pair_offsets, int *ksh_offsets, uint32_t *bas_ij_idx, int *pair_ij_loc,
        int *aux_loc, int *nsp_lookup, PairGeometry geom, int lk)
{
    switch (lk) {
    case 0: unroll_contract_auxvec<0,35,35>(envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, geom); break;
    case 1: unroll_contract_auxvec<1,21,35>(envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, geom); break;
    case 2: unroll_contract_auxvec<2,15,35>(envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, geom); break;
    case 3: unroll_contract_auxvec<3,11,35>(envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, geom); break;
    case 4: unroll_contract_auxvec<4, 8,35>(envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, geom); break;
    case 5: unroll_contract_auxvec<5, 8,21>(envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, geom); break;
    case 6: unroll_contract_auxvec<6, 8,21>(envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, geom); break;
    }
}

void launch_mixed_dm(RysIntEnvVars *envs, MDMatrix jk, PairGeometry geom,
                     int nbatches_shl_pair, int nbatches_ksh, int *shl_pair_offsets,
                     int *ksh_offsets, uint32_t *bas_ij_idx, int *pair_ij_loc,
                     int *nsp_lookup, int shm_size, int nshort, int nk_low, cudaStream_t stream);

void launch_mixed_auxvec(RysIntEnvVars *envs, MDMatrix jk, PairGeometry geom,
                         int nbatches_shl_pair, int nbatches_ksh, int *shl_pair_offsets,
                         int *ksh_offsets, uint32_t *bas_ij_idx, int *pair_ij_loc, int *aux_loc,
                         int *nsp_lookup, int shm_size, int nshort, int nk_low, cudaStream_t stream);
