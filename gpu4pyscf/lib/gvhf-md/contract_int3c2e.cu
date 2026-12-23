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
 * Check the first coefficient for the 4096 marker written by contract_Et.cu when a row cannot use
 * split arithmetic.
 *
 * @param[in] coeff  First split coefficient of the source row.
 * @return Whether the row can use ffloat. On CUDA all active lanes must agree.
 */
__device__ static inline bool packed_row_safe(const ffloat *coeff)
{
    bool safe = fabsf(coeff[0].hi) < 4096.f;
#ifdef USE_SYCL
    return safe;
#else
    return __all_sync(__activemask(), safe);
#endif
}

/**
 * Contract Cartesian auxiliary moments into scalar or first-order orbital components.
 *
 * The lower-degree rows already contain the traces of each Cartesian auxiliary shell. Their radial
 * factors at degree K-2 are F[K-2]+a F[K-1]. At degree K-4 they are F[0]+2a F[1]+a^2 F[2], with a
 * = 1/(2 alpha).
 *
 * @param[in,out] sum  Orbital Hermite accumulators through order L.
 * @param[in]     d    Source Hermite coefficients.
 * @param[in]     f    Radial seeds including the exponent powers.
 * @param[in]     x    x displacement used by the source polynomial.
 * @param[in]     y    y displacement used by the source polynomial.
 * @param[in]     z    z displacement used by the source polynomial.
 * @param[in]     a    Half the reciprocal auxiliary exponent.
 */
template<int L, int K, class T>
__device__ static inline void aux_moments(T *sum, const T *d,
        const T *f, T x, T y, T z, T a)
{
    constexpr HermiteComponents<K> terms;
    T p[] = {x,y,z};
    T mon[nf3(K)];
    mon[0] = T{1};
#pragma unroll
    for (int i = 1; i < nf3(K); ++i) {
        Component b = terms.xyz[i];
        int j = b.x ? 0 : b.y ? 1 : 2;
        int h = addr<K>(b.x-(j==0),b.y-(j==1),b.z-(j==2));
        mon[i] = p[j]*mon[h];
    }
    T t[L+1] = {}, w[3] = {};
#pragma unroll
    for (int e = 0; e <= K/2; ++e) {
        int m = K-2*e;
        T v = {}, grad[3] = {};
#pragma unroll
        for (int i = 0; i < nf3(K); ++i) {
            Component b = terms.xyz[i];
            if (b.x+b.y+b.z != m) continue;
            v += d[i] * mon[i];
            if constexpr (L == 1) {
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    int k = j == 0 ? b.x : j == 1 ? b.y : b.z;
                    if (!k) continue;
                    int h = addr<K>(b.x-(j==0),b.y-(j==1),b.z-(j==2));
                    grad[j] += k*d[i]*mon[h];
                }
            }
        }
#pragma unroll
        for (int n = 0; n <= L; ++n) {
            T r = f[m+n];
            if (e >= 1) r += a*f[m+n+1];
            if (e == 2) r += a*(f[m+n+1]+a*f[m+n+2]);
            t[n] += v*r;
            if (n == 0 && L == 1) {
#pragma unroll
                for (int j = 0; j < 3; ++j) w[j] += grad[j]*r;
            }
        }
    }
    constexpr int sign = L == 1 && K%2 ? -1 : 1;
    sum[0] += sign*t[0];
    if constexpr (L == 1) {
#pragma unroll
        for (int j = 0; j < 3; ++j) sum[3-j] += sign*(p[j]*t[1]+w[j]);
    }
}

/**
 * Compute the gradient part of p-shell moments once per pair for reuse across same-center
 * auxiliary exponents.
 *
 * @param[out] g  Three rows of gradient coefficients for radial orders below L.
 * @param[in]  d  Source Hermite coefficients.
 * @param[in]  s  Source component stride in elements.
 * @param[in]  x  Pair center minus auxiliary center along x.
 * @param[in]  y  Pair center minus auxiliary center along y.
 * @param[in]  z  Pair center minus auxiliary center along z.
 */
template<int L, class T>
__device__ static inline void dm_p_grad_moments(T g[3][L > 0 ? L : 1], const T *d, int s, T x, T y, T z)
{
    if constexpr (L == 1) {
        g[0][0] = d[3*s];
        g[1][0] = d[2*s];
        g[2][0] = d[1*s];
    }
    else if constexpr (L == 2) {
        g[0][0] = d[6*s];
        g[0][1] = (x*(2*d[9*s]) + (y*(d[8*s]) + z*(d[7*s])));
        g[1][0] = d[3*s];
        g[1][1] = (x*(d[8*s]) + (y*(2*d[5*s]) + z*(d[4*s])));
        g[2][0] = d[1*s];
        g[2][1] = (x*(d[7*s]) + (y*(d[4*s]) + z*(2*d[2*s])));
    }
    else if constexpr (L == 3) {
        g[0][0] = d[10*s];
        g[0][1] = (x*(2*d[16*s]) + (y*(d[13*s]) + (z*(d[11*s]) + (d[12*s] + d[15*s] + 3*d[19*s]))));
        g[0][2] = (x*((x*(3*d[19*s]) + (y*(2*d[18*s]) + z*(2*d[17*s])))) + (y*((y*(d[15*s]) + z*(d[14*s]))) + z*(z*(d[12*s]))));
        g[1][0] = d[4*s];
        g[1][1] = (x*(d[13*s]) + (y*(2*d[7*s]) + (z*(d[5*s]) + (d[6*s] + d[18*s] + 3*d[9*s]))));
        g[1][2] = (x*((x*(d[18*s]) + (y*(2*d[15*s]) + z*(d[14*s])))) + (y*((y*(3*d[9*s]) + z*(2*d[8*s]))) + z*(z*(d[6*s]))));
        g[2][0] = d[1*s];
        g[2][1] = (x*(d[11*s]) + (y*(d[5*s]) + (z*(2*d[2*s]) + (d[8*s] + d[17*s] + 3*d[3*s]))));
        g[2][2] = (x*((x*(d[17*s]) + (y*(d[14*s]) + z*(2*d[12*s])))) + (y*((y*(d[8*s]) + z*(2*d[6*s]))) + z*(z*(3*d[3*s]))));
    }
    else if constexpr (L == 4) {
        g[0][0] = d[15*s];
        g[0][1] = (x*(2*d[25*s]) + (y*(d[19*s]) + (z*(d[16*s]) + (d[17*s] + d[22*s] + 3*d[31*s]))));
        g[0][2] = (x*((x*(3*d[31*s]) + (y*(2*d[28*s]) + (z*(2*d[26*s]) + (2*(d[27*s] + d[30*s]) + 12*d[34*s]))))) + (y*((y*(d[22*s]) + (z*(d[20*s]) + (d[21*s] + 3*(d[24*s] + d[33*s]))))) + z*((z*(d[17*s]) + (d[23*s] + 3*(d[18*s] + d[32*s]))))));
        g[0][3] = (x*((x*((x*(4*d[34*s]) + (y*(3*d[33*s]) + z*(3*d[32*s])))) + (y*((y*(2*d[30*s]) + z*(2*d[29*s]))) + z*(z*(2*d[27*s]))))) + (y*((y*((y*(d[24*s]) + z*(d[23*s]))) + z*(z*(d[21*s])))) + z*(z*(z*(d[18*s])))));
        g[1][0] = d[5*s];
        g[1][1] = (x*(d[19*s]) + (y*(2*d[9*s]) + (z*(d[6*s]) + (d[7*s] + d[28*s] + 3*d[12*s]))));
        g[1][2] = (x*((x*(d[28*s]) + (y*(2*d[22*s]) + (z*(d[20*s]) + (d[21*s] + 3*(d[24*s] + d[33*s])))))) + (y*((y*(3*d[12*s]) + (z*(2*d[10*s]) + (2*(d[11*s] + d[30*s]) + 12*d[14*s])))) + z*((z*(d[7*s]) + (d[29*s] + 3*(d[8*s] + d[13*s]))))));
        g[1][3] = (x*((x*((x*(d[33*s]) + (y*(2*d[30*s]) + z*(d[29*s])))) + (y*((y*(3*d[24*s]) + z*(2*d[23*s]))) + z*(z*(d[21*s]))))) + (y*((y*((y*(4*d[14*s]) + z*(3*d[13*s]))) + z*(z*(2*d[11*s])))) + z*(z*(z*(d[8*s])))));
        g[2][0] = d[1*s];
        g[2][1] = (x*(d[16*s]) + (y*(d[6*s]) + (z*(2*d[2*s]) + (d[10*s] + d[26*s] + 3*d[3*s]))));
        g[2][2] = (x*((x*(d[26*s]) + (y*(d[20*s]) + (z*(2*d[17*s]) + (d[23*s] + 3*(d[18*s] + d[32*s])))))) + (y*((y*(d[10*s]) + (z*(2*d[7*s]) + (d[29*s] + 3*(d[8*s] + d[13*s]))))) + z*((z*(3*d[3*s]) + (2*(d[11*s] + d[27*s]) + 12*d[4*s])))));
        g[2][3] = (x*((x*((x*(d[32*s]) + (y*(d[29*s]) + z*(2*d[27*s])))) + (y*((y*(d[23*s]) + z*(2*d[21*s]))) + z*(z*(3*d[18*s]))))) + (y*((y*((y*(d[13*s]) + z*(2*d[11*s]))) + z*(z*(3*d[8*s])))) + z*(z*(z*(4*d[4*s])))));
    }
}

/**
 * Remove the binary scale after the ffloat contraction. Higher orders combine both words in double
 * precision.
 *
 * @param[in] v  Scaled ffloat contribution.
 * @return FP64 contribution divided by 2^SHIFT.
 */
template<int M, int SHIFT>
__device__ static inline double unscale_dm_pair(ffloat v)
{
    if constexpr (M <= 6) return widen_pair<SHIFT>(v);
    else return ffloat_to_double(v) * (1.0 / double(1ULL << SHIFT));
}

/**
 * Reuse radial density moments across up to eight s shells at one center. Each shell has its own
 * radial factors.
 *
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        Read orbital Hermite density from jk.dm and add to Cartesian auxiliary
 *                          jk.vj.
 * @param[in]     p0        First orbital pair of the batch.
 * @param[in]     p1        Exclusive end of the orbital pair batch.
 * @param[in]     k0        First auxiliary shell in the combined basis.
 * @param[in]     k1        Exclusive end of the auxiliary shell batch.
 * @param[in]     geom      Pair and shell geometry, optional exponent cache and split
 *                          coefficients.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 */
template<int LIJ, bool MIXED>
__device__ static inline void contract_dm_s_batch(RysIntEnvVars envs, MDMatrix jk,
        int p0, int p1, int k0, int k1, PairGeometry geom, int *pair_loc)
{
    setup_context();
    constexpr int MAX_DM_S = 8;
    constexpr int cutoff[] = {36, 40, 44, 47, 50, 52, 55, 57, 60};
    constexpr float threshold = cutoff[LIJ] + 1.f/64;
    constexpr double HALF_SQRT_PI = 0.88622692545275801365;
    double sum_s[MAX_DM_S] = {};
    int nb = k1 - k0;
    int pair_base = pair_loc[p0];
    const double *rk0 = geom.data + 7*(geom.stride + k0 - envs.nbas);

    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        double center[5];
#pragma unroll
        for (int d = 0; d < 5; ++d) center[d] = geom.data[p + d*geom.stride];
        int loc = pair_base + (p-p0);
        double x = center[0] - rk0[0];
        double y = center[1] - rk0[1];
        double z = center[2] - rk0[2];
        if constexpr (MIXED) {
            constexpr int shift = 32;
            constexpr float weight_scale = float(1ULL << shift);
            const ffloat *powers = (const ffloat *)(geom.data + 5*geom.stride);
            ffloat p_inv = powers[2*p];
            ffloat p_pow = {powers[2*p+1].hi * weight_scale, powers[2*p+1].lo * weight_scale};
            if constexpr (LIJ == 0) {
                double d0 = jk.dm[loc];
                ffloat xx = double_to_ffloat_fast(x), yy = double_to_ffloat_fast(y), zz = double_to_ffloat_fast(z);
                ffloat rr = positive_madd(xx, xx, positive_madd(yy, yy, zz*zz));
                bool have_far = false;
                double s_far = 0.;
#pragma unroll 1
                for (int b = 0; b < nb; ++b) {
                    const double *rk = rk0 + 7*b;
                    const ffloat *kp = (const ffloat *)(rk+5);
                    ffloat inv = ffloat_add(p_inv, kp[0]);
                    if (rr.hi >= threshold * inv.hi) {
                        if (!have_far) {
                            ffloat r2;
                            ffloat s = ffloat_rsqrt(rr, r2);
                            ffloat f0 = ffloat_mul_normalized(p_pow*s, double_to_ffloat_fast(HALF_SQRT_PI));
                            s_far = d0 * widen_pair<shift>(f0);
                            have_far = true;
                        }
                        sum_s[b] += s_far * rk[4];
                    } else {
                        ffloat ff[1];
                        boys_ffloat<0>(jk.boys[0], ff, inv, rr, p_pow * kp[1]);
                        sum_s[b] += d0 * widen_pair<shift>(ff[0]);
                    }
                }
                continue;
            } else {
                int stride = p1 - p0;
                const ffloat *coeff = geom.packed + loc;
                if (packed_row_safe(coeff)) {
                    ffloat xx = double_to_ffloat_fast(x), yy = double_to_ffloat_fast(y), zz = double_to_ffloat_fast(z);
                    ffloat rr = positive_madd(xx, xx, positive_madd(yy, yy, zz*zz));
                    ffloat m[LIJ+1];
                    dm_radial_moments<LIJ>(m, coeff, stride, xx, yy, zz);
                    bool have_far = false;
                    double s_far = 0.;
#pragma unroll 1
                    for (int b = 0; b < nb; ++b) {
                        const double *rk = rk0 + 7*b;
                        const ffloat *kp = (const ffloat *)(rk+5);
                        ffloat inv = ffloat_add(p_inv, kp[0]);
                        if (rr.hi >= threshold * inv.hi) {
                            if (!have_far) {
                                ffloat r2;
                                ffloat s = ffloat_rsqrt(rr, r2);
                                ffloat f = ffloat_mul_normalized(p_pow*s, double_to_ffloat_fast(HALF_SQRT_PI));
                                ffloat v = m[0] * f;
#pragma unroll
                                for (int n = 1; n <= LIJ; ++n) {
                                    f = ffloat_mul_normalized(f, -((2*n-1) * r2));
                                    v += m[n] * f;
                                }
                                s_far = widen_pair<shift>(v);
                                have_far = true;
                            }
                            sum_s[b] += s_far * rk[4];
                        } else {
                            ffloat ff[LIJ+1];
                            boys_ffloat<LIJ>(jk.boys[LIJ], ff, inv, rr, p_pow * kp[1]);
                            ffloat v = m[0] * ff[0];
#pragma unroll
                            for (int n = 1; n <= LIJ; ++n) v += m[n] * ff[n];
                            sum_s[b] += widen_pair<shift>(v);
                        }
                    }
                    continue;
                }
            }
        }
        double rr = x*x + y*y + z*z;
        const double *src = jk.dm + loc;
        double m[LIJ+1];
        dm_radial_moments<LIJ>(m, src, p1-p0, x, y, z);
        bool have_far = false;
        double s_far = 0.;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const double *rk = rk0 + 7*b;
            double theta, fac, arg = 0.;
            if (geom.map) {
                int idx = geom.map[p] + geom.map[geom.stride + k0 + b - envs.nbas];
                double2 item = ((const double2 *)geom.theta)[idx];
                theta = D2X(item);
                fac = D2Y(item);
                arg = theta * rr;
            }
            if (arg >= threshold) {
                if (!have_far) {
                    double inv = rsqrt(rr), inv2 = inv * inv;
                    double f = center[4] * (HALF_SQRT_PI * inv);
                    double v = m[0] * f;
#pragma unroll
                    for (int n = 1; n <= LIJ; ++n) {
                        f *= (1 - 2*n) * inv2;
                        v += m[n] * f;
                    }
                    s_far = v;
                    have_far = true;
                }
                sum_s[b] += s_far * rk[4];
            } else {
                if (!geom.map) {
                    double s = rsqrt(fmax(center[3] + rk[3], rr * (1./threshold)));
                    theta = s * s;
                    fac = (center[4] * rk[4]) * s;
                    arg = theta * rr;
                }
                double f[LIJ+1];
                boys_taylor(jk.boys[LIJ], f, arg, LIJ, 1);
                double v = 0.;
#pragma unroll
                for (int n = 0; n <= LIJ; ++n) {
                    v += m[n] * (f[n] * fac);
                    fac *= -2. * theta;
                }
                sum_s[b] += v;
            }
        }
    }

#pragma unroll
    for (int b = 0; b < MAX_DM_S; ++b) {
        if (b >= nb) break;
        double val = sum_s[b];
        for (int off = WARP_SIZE/2; off > 0; off /= 2) {
            val += __shfl_down_sync(WARP_FULL_MASK, val, off, WARP_SIZE);
        }
        if (threadIdx_x % WARP_SIZE == 0) {
            const int *bk = envs.bas + (k0 + b)*BAS_SLOTS;
            double ck = envs.env[bk[PTR_COEFF]];
            int out_loc = envs.ao_loc[k0 + b] - envs.ao_loc[envs.nbas];
            atomicAdd(jk.vj + out_loc, val * ck);
        }
    }
}

/**
 * Reuse the three directional density moments across up to six p shells at one center.
 *
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        Read orbital Hermite density from jk.dm and add to Cartesian auxiliary
 *                          jk.vj.
 * @param[in]     p0        First orbital pair of the batch.
 * @param[in]     p1        Exclusive end of the orbital pair batch.
 * @param[in]     k0        First auxiliary shell in the combined basis.
 * @param[in]     k1        Exclusive end of the auxiliary shell batch.
 * @param[in]     geom      Pair and shell geometry, optional exponent cache and split
 *                          coefficients.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 */
template<int LIJ, bool MIXED>
__device__ static inline void contract_dm_p_batch(RysIntEnvVars envs, MDMatrix jk,
        int p0, int p1, int k0, int k1, PairGeometry geom, int *pair_loc)
{
    setup_context();
    constexpr int M = LIJ + 1;
    constexpr int MAX_DM_P = 6;
    constexpr int cutoff[] = {36, 40, 44, 47, 50, 52, 55, 57, 60};
    constexpr float threshold = cutoff[M] + 1.f/64;
    constexpr double HALF_SQRT_PI = 0.88622692545275801365;
    double sum_p[MAX_DM_P][3] = {};
    int nb = k1 - k0;
    int pair_base = pair_loc[p0];
    const double *rk0 = geom.data + 7*(geom.stride + k0 - envs.nbas);

    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        double center[5];
#pragma unroll
        for (int d = 0; d < 5; ++d) center[d] = geom.data[p + d*geom.stride];
        int loc = pair_base + (p-p0);
        double x = center[0] - rk0[0];
        double y = center[1] - rk0[1];
        double z = center[2] - rk0[2];
        if constexpr (MIXED) {
            constexpr int shift = 32;
            constexpr float weight_scale = float(1ULL << shift);
            const ffloat *powers = (const ffloat *)(geom.data + 5*geom.stride);
            ffloat p_inv = powers[2*p];
            ffloat p_pow = {powers[2*p+1].hi * weight_scale, powers[2*p+1].lo * weight_scale};
            if constexpr (LIJ == 0) {
                double d0 = jk.dm[loc];
                ffloat xx = double_to_ffloat_fast(x), yy = double_to_ffloat_fast(y), zz = double_to_ffloat_fast(z);
                ffloat rr = positive_madd(xx, xx, positive_madd(yy, yy, zz*zz));
                bool have_far = false;
                double s_far[3] = {};
#pragma unroll 1
                for (int b = 0; b < nb; ++b) {
                    const double *rk = rk0 + 7*b;
                    const ffloat *kp = (const ffloat *)(rk+5);
                    ffloat inv = ffloat_add(p_inv, kp[0]);
                    if (rr.hi >= threshold * inv.hi) {
                        if (!have_far) {
                            ffloat r2;
                            ffloat s = ffloat_rsqrt(rr, r2);
                            ffloat f0 = ffloat_mul_normalized(p_pow*s, double_to_ffloat_fast(HALF_SQRT_PI));
                            double f1 = d0 * widen_pair<shift>(ffloat_mul_normalized(f0, -r2));
                            s_far[0] = x * f1;
                            s_far[1] = y * f1;
                            s_far[2] = z * f1;
                            have_far = true;
                        }
                        sum_p[b][0] += s_far[0] * rk[4];
                        sum_p[b][1] += s_far[1] * rk[4];
                        sum_p[b][2] += s_far[2] * rk[4];
                    } else {
                        ffloat ff[2];
                        boys_ffloat<1>(jk.boys[1], ff, inv, rr, p_pow * kp[1]);
                        double f1 = d0 * widen_pair<shift>(ff[1]);
                        sum_p[b][0] += x * f1;
                        sum_p[b][1] += y * f1;
                        sum_p[b][2] += z * f1;
                    }
                }
                continue;
            } else {
                int stride = p1 - p0;
                const ffloat *coeff = geom.packed + loc;
                if (packed_row_safe(coeff)) {
                    ffloat xx = double_to_ffloat_fast(x), yy = double_to_ffloat_fast(y), zz = double_to_ffloat_fast(z);
                    ffloat rr = positive_madd(xx, xx, positive_madd(yy, yy, zz*zz));
                    ffloat pm[3][LIJ+1];
                    {
                        ffloat m[LIJ+1];
                        ffloat g[3][LIJ];
                        dm_radial_moments<LIJ>(m, coeff, stride, xx, yy, zz);
                        dm_p_grad_moments<LIJ>(g, coeff, stride, xx, yy, zz);
                        ffloat xyz[3] = {xx, yy, zz};
#pragma unroll
                        for (int ax = 0; ax < 3; ++ax) {
#pragma unroll
                            for (int n = 0; n < LIJ; ++n) {
                                ffloat t = xyz[ax] * m[n] + g[ax][n];
                                pm[ax][n] = exact_add(t.hi, t.lo);
                            }
                            ffloat t = xyz[ax] * m[LIJ];
                            pm[ax][LIJ] = exact_add(t.hi, t.lo);
                        }
                    }
                    bool have_far = false;
                    double s_far[3] = {};
#pragma unroll 1
                    for (int b = 0; b < nb; ++b) {
                        const double *rk = rk0 + 7*b;
                        const ffloat *kp = (const ffloat *)(rk+5);
                        ffloat inv = ffloat_add(p_inv, kp[0]);
                        if (rr.hi >= threshold * inv.hi) {
                            if (!have_far) {
                                ffloat r2;
                                ffloat s = ffloat_rsqrt(rr, r2);
                                ffloat f = ffloat_mul_normalized(p_pow*s, double_to_ffloat_fast(HALF_SQRT_PI));
                                f = ffloat_mul_normalized(f, -r2);
                                ffloat v0 = pm[0][0] * f, v1 = pm[1][0] * f, v2 = pm[2][0] * f;
#pragma unroll
                                for (int n = 1; n <= LIJ; ++n) {
                                    f = ffloat_mul_normalized(f, -((2*n+1) * r2));
                                    v0 += pm[0][n] * f;
                                    v1 += pm[1][n] * f;
                                    v2 += pm[2][n] * f;
                                }
                                s_far[0] = unscale_dm_pair<M, shift>(v0);
                                s_far[1] = unscale_dm_pair<M, shift>(v1);
                                s_far[2] = unscale_dm_pair<M, shift>(v2);
                                have_far = true;
                            }
                            sum_p[b][0] += s_far[0] * rk[4];
                            sum_p[b][1] += s_far[1] * rk[4];
                            sum_p[b][2] += s_far[2] * rk[4];
                        } else {
                            ffloat ff[M+1];
                            boys_ffloat<M>(jk.boys[M], ff, inv, rr, p_pow * kp[1]);
                            ffloat v0 = pm[0][0] * ff[1], v1 = pm[1][0] * ff[1], v2 = pm[2][0] * ff[1];
#pragma unroll
                            for (int n = 1; n <= LIJ; ++n) {
                                v0 += pm[0][n] * ff[n+1];
                                v1 += pm[1][n] * ff[n+1];
                                v2 += pm[2][n] * ff[n+1];
                            }
                            sum_p[b][0] += unscale_dm_pair<M, shift>(v0);
                            sum_p[b][1] += unscale_dm_pair<M, shift>(v1);
                            sum_p[b][2] += unscale_dm_pair<M, shift>(v2);
                        }
                    }
                    continue;
                }
            }
        }
        double rr = x*x + y*y + z*z;
        const double *src = jk.dm + loc;
        double pm[3][LIJ+1];
        {
            double m[LIJ+1];
            dm_radial_moments<LIJ>(m, src, p1-p0, x, y, z);
            if constexpr (LIJ > 0) {
                double g[3][LIJ > 0 ? LIJ : 1];
                dm_p_grad_moments<LIJ>(g, src, p1-p0, x, y, z);
                double xyz[3] = {x, y, z};
#pragma unroll
                for (int ax = 0; ax < 3; ++ax) {
#pragma unroll
                    for (int n = 0; n < LIJ; ++n) pm[ax][n] = xyz[ax] * m[n] + g[ax][n];
                    pm[ax][LIJ] = xyz[ax] * m[LIJ];
                }
            } else {
                pm[0][0] = x * m[0];
                pm[1][0] = y * m[0];
                pm[2][0] = z * m[0];
            }
        }
        bool have_far = false;
        double s_far[3] = {};
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const double *rk = rk0 + 7*b;
            double theta, fac, arg = 0.;
            if (geom.map) {
                int idx = geom.map[p] + geom.map[geom.stride + k0 + b - envs.nbas];
                double2 item = ((const double2 *)geom.theta)[idx];
                theta = D2X(item);
                fac = D2Y(item);
                arg = theta * rr;
            }
            if (arg >= threshold) {
                if (!have_far) {
                    double inv = rsqrt(rr), inv2 = inv * inv;
                    double f = center[4] * (HALF_SQRT_PI * inv) * (-inv2);
                    double v0 = pm[0][0] * f, v1 = pm[1][0] * f, v2 = pm[2][0] * f;
#pragma unroll
                    for (int n = 1; n <= LIJ; ++n) {
                        f *= (-1 - 2*n) * inv2;
                        v0 += pm[0][n] * f;
                        v1 += pm[1][n] * f;
                        v2 += pm[2][n] * f;
                    }
                    s_far[0] = v0;
                    s_far[1] = v1;
                    s_far[2] = v2;
                    have_far = true;
                }
                sum_p[b][0] += s_far[0] * rk[4];
                sum_p[b][1] += s_far[1] * rk[4];
                sum_p[b][2] += s_far[2] * rk[4];
            } else {
                if (!geom.map) {
                    double s = rsqrt(fmax(center[3] + rk[3], rr * (1./threshold)));
                    theta = s * s;
                    fac = (center[4] * rk[4]) * s;
                    arg = theta * rr;
                }
                double f[M+1];
                boys_taylor(jk.boys[M], f, arg, M, 1);
                double scale = fac * (-2. * theta);
                double v0 = 0., v1 = 0., v2 = 0.;
#pragma unroll
                for (int n = 0; n <= LIJ; ++n) {
                    double fn1 = f[n+1] * scale;
                    v0 += pm[0][n] * fn1;
                    v1 += pm[1][n] * fn1;
                    v2 += pm[2][n] * fn1;
                    scale *= -2. * theta;
                }
                sum_p[b][0] += v0;
                sum_p[b][1] += v1;
                sum_p[b][2] += v2;
            }
        }
    }

#pragma unroll
    for (int b = 0; b < MAX_DM_P; ++b) {
        if (b >= nb) break;
        const int *bk = envs.bas + (k0 + b)*BAS_SLOTS;
        double scale_k = (-0.5 / envs.env[bk[PTR_EXP]]) * envs.env[bk[PTR_COEFF]];
        int out_loc = envs.ao_loc[k0 + b] - envs.ao_loc[envs.nbas];
#pragma unroll
        for (int ax = 0; ax < 3; ++ax) {
            double val = sum_p[b][ax];
            for (int off = WARP_SIZE/2; off > 0; off /= 2) {
                val += __shfl_down_sync(WARP_FULL_MASK, val, off, WARP_SIZE);
            }
            if (threadIdx_x % WARP_SIZE == 0) {
                atomicAdd(jk.vj + out_loc + ax, val * scale_k);
            }
        }
    }
}

/**
 * Accumulate same-center s, p or d seeds before forming the orbital derivatives. This shares the
 * displacement recurrence across the auxiliary batch.
 *
 * @param[in]     envs         Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk           Read auxiliary Hermite coefficients from jk.dm and add to orbital
 *                             Hermite jk.vj.
 * @param[in]     p            Orbital pair index for the split exponent data.
 * @param[in]     loc          First output offset of this pair in jk.vj.
 * @param[in]     pair_stride  Number of pairs between successive output components.
 * @param[in]     k0           First auxiliary shell in the combined basis.
 * @param[in]     k1           Exclusive end of the auxiliary shell batch.
 * @param[in]     aux_base     Coefficient offset for the start of this auxiliary batch.
 * @param[in]     center       [5] Product center, reciprocal exponent and pair weight.
 * @param[in]     geom         Pair and shell geometry, optional exponent cache and split
 *                             coefficients.
 */
template<int LIJ, int LK>
__device__ static inline void contract_aux_spd_ffloat(
        const RysIntEnvVars &envs, const MDMatrix &jk, int p, int loc, int pair_stride,
        int k0, int k1, int aux_base, const double center[5], const PairGeometry &geom)
{
    constexpr int M = LIJ + LK;
    constexpr int shift = 32;
    constexpr float weight_scale = float(1ULL << shift);
    constexpr int cutoff[] = {36, 40, 44, 47, 50, 52, 55, 57, 60};
    constexpr float threshold = cutoff[M] + 1.f/64;
    constexpr int NROWS = LK == 2 ? 7 : LK == 1 ? 3 : 1;

    const double *rk0 = geom.data + 7*(geom.stride + k0 - envs.nbas);
    double x = center[0] - rk0[0];
    double y = center[1] - rk0[1];
    double z = center[2] - rk0[2];
    ffloat xx = double_to_ffloat_fast(x), yy = double_to_ffloat_fast(y), zz = double_to_ffloat_fast(z);
    ffloat rr = positive_madd(xx, xx, positive_madd(yy, yy, zz*zz));

    const ffloat *powers = (const ffloat *)(geom.data + 5*geom.stride);
    ffloat p_inv = powers[2*p];
    ffloat p_pow = {powers[2*p+1].hi * weight_scale, powers[2*p+1].lo * weight_scale};
    int stride = k1 - k0;

    ffloat fseeds[NROWS][LIJ+1] = {};
    int first = k0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LK <= 2) {
        float cut = rr.hi * (1.f/threshold) - p_inv.hi;
        unsigned u = __float_as_uint(cut > 0.f && isfinite(cut) ? cut : 0.f);
        float bound = __uint_as_float(__reduce_min_sync(__activemask(), u));
        ffloat fweight[NROWS] = {};
#pragma unroll 1
        for (; first < k1; ++first) {
            const double *rk = rk0 + 7*(first-k0);
            const ffloat *kp = (const ffloat *)(rk+5);
            if (bound <= 0.f || kp[0].hi > bound) break;
            const ffloat *coeff = geom.packed + aux_base + (first-k0);
            if constexpr (LK == 0) {
                fweight[0] += kp[1] * coeff[0];
            } else if constexpr (LK == 1) {
#pragma unroll
                for (int j = 0; j < 3; ++j) fweight[j] += kp[1] * coeff[(3-j)*stride];
            } else {
                if (!geom.spherical) fweight[0] += kp[1] * coeff[0];
                fweight[1] += kp[1] * coeff[9*stride];
                fweight[2] += kp[1] * coeff[8*stride];
                fweight[3] += kp[1] * coeff[7*stride];
                fweight[4] += kp[1] * coeff[5*stride];
                fweight[5] += kp[1] * coeff[4*stride];
                fweight[6] += kp[1] * coeff[2*stride];
            }
        }
        if (first > k0) {
            constexpr double HALF_SQRT_PI = 0.88622692545275801365;
            ffloat r2;
            ffloat s = ffloat_rsqrt(rr, r2);
            ffloat base_f = ffloat_mul_normalized(p_pow * s, double_to_ffloat_fast(HALF_SQRT_PI));
            if constexpr (LK == 0) {
                fweight[0] = exact_add(fweight[0].hi, fweight[0].lo);
                ffloat f = ffloat_mul_normalized(base_f, fweight[0]);
                fseeds[0][0] = f;
#pragma unroll
                for (int n = 1; n <= M; ++n) {
                    f = ffloat_mul_normalized(f, -((2*n-1) * r2));
                    fseeds[0][n] = f;
                }
            } else if constexpr (LK == 1) {
#pragma unroll
                for (int j = 0; j < 3; ++j)
                    fweight[j] = exact_add(fweight[j].hi, fweight[j].lo);
                ffloat f = ffloat_mul_normalized(base_f, r2);
#pragma unroll
                for (int n = 0; n <= LIJ; ++n) {
#pragma unroll
                    for (int j = 0; j < 3; ++j) fseeds[j][n] = ffloat_mul_normalized(fweight[j], f);
                    if (n < LIJ) f = ffloat_mul_normalized(f, -((2*n+3) * r2));
                }
            } else {
#pragma unroll
                for (int j = 1; j < 7; ++j)
                    fweight[j] = exact_add(fweight[j].hi, fweight[j].lo);
                ffloat uf[M+1];
                uf[0] = base_f;
#pragma unroll
                for (int n = 1; n <= M; ++n)
                    uf[n] = ffloat_mul_normalized(uf[n-1], -((2*n-1) * r2));
                if (!geom.spherical) {
                    fweight[0] = exact_add(fweight[0].hi, fweight[0].lo);
                    ffloat w_trace = fweight[1] + fweight[4] + fweight[6];
#pragma unroll
                    for (int n = 0; n <= LIJ; ++n)
                        fseeds[0][n] = fweight[0] * uf[n] + w_trace * uf[n+1];
                }
#pragma unroll
                for (int n = 0; n <= LIJ; ++n) {
#pragma unroll
                    for (int j = 1; j < 7; ++j) fseeds[j][n] = fweight[j] * uf[n+2];
                }
            }
        }
    }
#endif

#pragma unroll 1
    for (int k = first; k < k1; ++k) {
        const double *rk = rk0 + 7*(k - k0);
        const ffloat *kp = (const ffloat *)(rk+5);
        ffloat scale = p_pow * kp[1];
        if constexpr (LK == 1) scale = {-scale.hi, -scale.lo};
        ffloat inv = ffloat_add(p_inv, kp[0]);
        ffloat ff[M+1];
        if (rr.hi >= threshold * inv.hi) {
            ffloat r2;
            ffloat s = ffloat_rsqrt(rr, r2);
            constexpr double HALF_SQRT_PI = 0.88622692545275801365;
            ff[0] = ffloat_mul_normalized(scale*s, double_to_ffloat_fast(HALF_SQRT_PI));
#pragma unroll
            for (int n = 1; n <= M; ++n) {
                ff[n] = ffloat_mul_normalized(ff[n-1], -((2*n-1) * r2));
            }
        } else {
            boys_ffloat<M>(jk.boys[M], ff, inv, rr, scale);
        }
        const ffloat *coeff = geom.packed + aux_base + (k - k0);
        if constexpr (LK == 0) {
            ffloat c0 = coeff[0];
#pragma unroll
            for (int n = 0; n <= LIJ; ++n) fseeds[0][n] += c0 * ff[n];
        } else if constexpr (LK == 1) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                ffloat cj = coeff[(3-j)*stride];
#pragma unroll
                for (int n = 0; n <= LIJ; ++n) fseeds[j][n] += cj * ff[n+1];
            }
        } else {
            ffloat c9 = coeff[9*stride], c8 = coeff[8*stride], c7 = coeff[7*stride];
            ffloat c5 = coeff[5*stride], c4 = coeff[4*stride], c2 = coeff[2*stride];
            if (!geom.spherical) {
                ffloat c0 = coeff[0];
                ffloat trace = c2 + c5 + c9;
#pragma unroll
                for (int n = 0; n <= LIJ; ++n)
                    fseeds[0][n] += c0 * ff[n] + trace * ff[n+1];
            }
#pragma unroll
            for (int n = 0; n <= LIJ; ++n) {
                fseeds[1][n] += c9 * ff[n+2];
                fseeds[2][n] += c8 * ff[n+2];
                fseeds[3][n] += c7 * ff[n+2];
                fseeds[4][n] += c5 * ff[n+2];
                fseeds[5][n] += c4 * ff[n+2];
                fseeds[6][n] += c2 * ff[n+2];
            }
        }
    }

    int r0_norm = (LK == 2 && geom.spherical) ? 1 : 0;
#pragma unroll
    for (int r = 0; r < NROWS; ++r) {
        if (r < r0_norm) continue;
#pragma unroll
        for (int n = 0; n <= LIJ; ++n)
            fseeds[r][n] = exact_add(fseeds[r][n].hi, fseeds[r][n].lo);
    }

    ffloat v[nf3(LIJ)];
    if constexpr (LK == 0) {
        hermite_R<LIJ>(v, fseeds[0], xx, yy, zz);
    } else if constexpr (LK == 1) {
        contract_p<LIJ>(v, fseeds, xx, yy, zz);
    } else {
        contract_d<LIJ>(v, fseeds, xx, yy, zz, geom.spherical);
    }
#pragma unroll
    for (int i = 0; i < nf3(LIJ); ++i) {
        atomicAdd(jk.vj+loc+i*pair_stride, widen_pair<shift>(v[i]));
    }
}

/**
 * Switch to the far-field recurrence when Q(M + 1/2, T) falls below 3.5e-17.
 *
 * @param[in] order  Combined order LIJ + LK.
 * @return Boys argument cutoff including half a table interval for FP32 rounding.
 */
__device__ static constexpr float radial_cutoff_3c(int order)
{
    constexpr int cutoff[] = {36, 40, 44, 47, 50, 52, 55, 57, 60};
    return cutoff[order] + 1.f/64;
}

/**
 * Build FP64 radial seeds for one orbital pair and auxiliary shell. NEGATE
 * supplies the odd auxiliary phase when the contraction omits that sign.
 *
 * @param[out] f       M+1 radial seeds including the geometric prefactor.
 * @param[in]  boys    Interpolation table for order M.
 * @param[in]  geom    Optional cache of exponent combinations.
 * @param[in]  p       Orbital pair index.
 * @param[in]  k       Auxiliary shell index relative to the auxiliary basis.
 * @param[in]  center  Pair coordinates, inverse exponent and weight.
 * @param[in]  rk      Auxiliary shell record in PairGeometry.
 * @param[in]  x       Pair center minus auxiliary center along x.
 * @param[in]  y       Corresponding y displacement.
 * @param[in]  z       Corresponding z displacement.
 */
template<int M, bool NEGATE>
__device__ static inline void radial_seeds_3c(double *f, const BoysTaylor &boys,
        const PairGeometry &geom, int p, int k, const double center[5], const double *rk,
        double x, double y, double z)
{
    constexpr float threshold = radial_cutoff_3c(M);
    double rr = x*x+y*y+z*z;
    double theta, fac;
    double arg = 0.;
    if (geom.map) {
        int idx = geom.map[p] + geom.map[geom.stride + k];
        double2 item = ((const double2 *)geom.theta)[idx];
        theta = D2X(item);
        fac = D2Y(item);
        arg = theta * rr;
    }
    if (arg >= threshold) {
        constexpr double HALF_SQRT_PI = 0.88622692545275801365;
        double inv = rsqrt(rr);
        fac = center[4] * rk[4];
        if constexpr (NEGATE) fac = -fac;
        f[0] = fac * (HALF_SQRT_PI * inv);
#pragma unroll
        for (int n = 1; n <= M; ++n) {
            f[n] = f[n-1] * ((1-2*n) * (inv*inv));
        }
    } else {
        if (!geom.map) {
            double s = rsqrt(fmax(center[3] + rk[3], rr * (1./threshold)));
            theta = s * s;
            fac = (center[4] * rk[4]) * s;
            arg = theta * rr;
        }
        if constexpr (NEGATE) fac = -fac;
        boys_taylor(boys, f, arg, M, 1);
#pragma unroll
        for (int n = 0; n <= M; ++n) {
            f[n] *= fac;
            fac *= -2. * theta;
        }
    }
}

// Protect the low word of coefficients as small as 2^-96, even at low orders.
template<int M>
static constexpr int seed_shift_3c = M <= 4 ? 32 : ffloat_boys_shift(M);

/**
 * Build scaled ffloat seeds using the split powers stored in PairGeometry.
 * NEGATE follows the same phase convention as the FP64 overload.
 *
 * @param[out] ff    M+1 radial seeds scaled by 2^seed_shift_3c<M>.
 * @param[in]  boys  Interpolation table for order M.
 * @param[in]  geom  Geometry containing the split pair powers.
 * @param[in]  p     Orbital pair index.
 * @param[in]  rk    Auxiliary shell record including split powers.
 * @param[in]  xx    Pair center minus auxiliary center along x.
 * @param[in]  yy    Corresponding y displacement.
 * @param[in]  zz    Corresponding z displacement.
 */
template<int M, bool NEGATE>
__device__ static inline void radial_seeds_3c(ffloat *ff, const BoysTaylor &boys,
        const PairGeometry &geom, int p, const double *rk,
        ffloat xx, ffloat yy, ffloat zz)
{
    constexpr float threshold = radial_cutoff_3c(M);
    const ffloat *powers = (const ffloat *)(geom.data + 5*geom.stride);
    const ffloat *kp = (const ffloat *)(rk+5);
    ffloat scale = powers[2*p+1] * kp[1];
    if constexpr (NEGATE) scale = {-scale.hi,-scale.lo};
    constexpr float weight = float(1ULL << seed_shift_3c<M>);
    scale = {scale.hi*weight, scale.lo*weight};
    // The squared terms are nonnegative, allowing an ordered sum.
    ffloat rr = positive_madd(xx, xx, positive_madd(yy, yy, zz*zz));
    ffloat inv = ffloat_add(powers[2*p], kp[0]);
    if (rr.hi >= threshold * inv.hi) {
        ffloat r2;
        ffloat s = ffloat_rsqrt(rr, r2);
        constexpr double HALF_SQRT_PI = 0.88622692545275801365;
        ff[0] = ffloat_mul_normalized(scale*s, double_to_ffloat_fast(HALF_SQRT_PI));
#pragma unroll
        for (int n = 1; n <= M; ++n) {
            ffloat ratio = -((2*n-1) * r2);
            ff[n] = ffloat_mul_normalized(ff[n-1], ratio);
        }
    } else {
        boys_ffloat<M>(boys, ff, inv, rr, scale);
    }
}

/**
 * Reuse the mixed radial evaluation when the contraction needs FP64 coefficients.
 *
 * @param[out] f   M+1 unscaled FP64 seeds.
 * @param[in]  ff  Scaled seeds from radial_seeds_3c.
 */
template<int M>
__device__ static inline void widen_seeds_3c(double *f, const ffloat *ff)
{
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        // The normalization in widen_normalized can overflow at orders 7 and 8.
        if constexpr (M <= 6) f[n] = widen_normalized<seed_shift_3c<M>>(ff[n]);
        else f[n] = ffloat_to_double(ff[n]) / ffloat_boys_scale<M>;
    }
}

/**
 * Contract one d, f or g auxiliary shell with the orbital density. Each lane sums its
 * orbital pairs before the Cartesian transform and warp reduction.
 *
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        Read orbital Hermite density from jk.dm and add to Cartesian jk.vj.
 * @param[in]     p0        First orbital pair of the batch.
 * @param[in]     p1        Exclusive end of the orbital pair batch.
 * @param[in]     k         Auxiliary shell in the combined basis.
 * @param[in]     geom      Pair and shell geometry, exponent cache and split coefficients.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 */
template<int LIJ, int LK, bool MIXED>
__device__ static inline void contract_dm_dfg(RysIntEnvVars envs, MDMatrix jk,
        int p0, int p1, int k, PairGeometry geom, int *pair_loc)
{
    setup_context();
    constexpr int M = LIJ + LK;
    constexpr bool negate = LIJ == 0 && LK % 2;
    constexpr HermiteComponents<LK> aux;
    double sum[nf3(LK)] = {};
    int pair_base = pair_loc[p0];
    const double *rk = geom.data + 7*(geom.stride + k - envs.nbas);
    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        double center[5];
#pragma unroll
        for (int d = 0; d < 5; ++d) center[d] = geom.data[p + d*geom.stride];
        int loc = pair_base + (p-p0);
        double x = center[0] - rk[0], y = center[1] - rk[1], z = center[2] - rk[2];
        double f[M+1];
        if constexpr (MIXED) {
            ffloat ff[M+1];
            ffloat xx = double_to_ffloat_fast(x);
            ffloat yy = double_to_ffloat_fast(y);
            ffloat zz = double_to_ffloat_fast(z);
            radial_seeds_3c<M,negate>(ff, jk.boys[M], geom, p, rk, xx, yy, zz);
            if constexpr (LIJ == 0) {
                // Keep the scalar density in FP64 and apply it after widening.
                ffloat r[nf3(LK)] = {};
                if (geom.spherical) {
                    ffloat unit = FFLOAT_ONE;
                    contract_dm_spherical<0,LK>(r, &unit, ff, xx, yy, zz);
                } else {
                    hermite_R<LK>(r, ff, xx, yy, zz);
                }
#pragma unroll
                for (int j = 0; j < nf3(LK); ++j) {
                    Component a = aux.xyz[j];
                    int degree = a.x+a.y+a.z;
                    if (degree == LK || (!geom.spherical && (degree+LK)%2 == 0))
                        sum[j] += jk.dm[loc]*widen_pair<seed_shift_3c<M>>(r[j]);
                }
            } else {
                const ffloat *coeff = geom.packed + loc;
                if (packed_row_safe(coeff)) {
                    ffloat dm[nf3(LIJ)], v[nf3(LK)] = {};
#pragma unroll
                    for (int i = 0; i < nf3(LIJ); ++i) dm[i] = coeff[i*(p1-p0)];
                    if (!geom.spherical) {
                        contract_polynomial<LIJ,LK>(v, dm, ff, xx, yy, zz);
                    } else if constexpr (LIJ <= 2) {
                        contract_dm_spherical<LIJ,LK>(v, dm, ff, xx, yy, zz);
                    } else {
                        contract_polynomial<LIJ,LK,ffloat,true,false>(v, dm, ff, xx, yy, zz);
                    }
#pragma unroll
                    for (int j = 0; j < nf3(LK); ++j) {
                        Component a = aux.xyz[j];
                        int degree = a.x+a.y+a.z;
                        if (degree == LK || (!geom.spherical && (degree+LK)%2 == 0))
                            sum[j] += unscale_dm_pair<M,seed_shift_3c<M>>(v[j]);
                    }
                    continue;
                }
                widen_seeds_3c<M>(f, ff);
            }
        } else {
            radial_seeds_3c<M,negate>(f, jk.boys[M], geom, p, k-envs.nbas, center, rk,
                                     x, y, z);
        }
        if constexpr (!MIXED || LIJ > 0) {
            double dm[nf3(LIJ)];
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) dm[i] = jk.dm[loc+i*(p1-p0)];
            if (geom.spherical) {
                if constexpr (LIJ <= 2) contract_dm_spherical<LIJ,LK>(sum, dm, f, x, y, z);
                else contract_polynomial<LIJ,LK,double,true,false>(sum, dm, f, x, y, z);
            } else if constexpr (LIJ == 0) {
                double r[nf3(LK)];
                hermite_R<LK>(r, f, x, y, z);
#pragma unroll
                for (int j = 0; j < nf3(LK); ++j) {
                    Component a = aux.xyz[j];
                    if ((a.x+a.y+a.z+LK)%2 == 0) sum[j] += r[j]*dm[0];
                }
            } else {
                contract_polynomial<LIJ,LK>(sum, dm, f, x, y, z);
            }
        }
    }
    const int *bk = envs.bas + k*BAS_SLOTS;
    double ck = envs.env[bk[PTR_COEFF]];
    constexpr int ncart = (LK+1)*(LK+2)/2;
    double v[ncart];
    if (geom.spherical) dot_Et_top_3c<LK>(v, sum, envs.env[bk[PTR_EXP]]);
    else dot_Et_3c<LK>(v, sum, envs.env[bk[PTR_EXP]]);
    int loc = envs.ao_loc[k] - envs.ao_loc[envs.nbas];
#pragma unroll
    for (int i = 0; i < ncart; ++i) {
        double val = v[i];
        for (int off = WARP_SIZE/2; off > 0; off /= 2)
            val += __shfl_down_sync(WARP_FULL_MASK, val, off, WARP_SIZE);
        if (threadIdx_x % WARP_SIZE == 0) atomicAdd(jk.vj+loc+i, val * ck);
    }
}

/**
 * Accumulate s, p or d seeds at one center before applying the orbital recurrence once.
 * Use contract_aux_spd_ffloat when the entire batch has usable split coefficients.
 *
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        Read auxiliary coefficients from jk.dm and add to orbital Hermite jk.vj.
 * @param[in]     p0        First orbital pair of the batch.
 * @param[in]     p1        Exclusive end of the orbital pair batch.
 * @param[in]     k0        First auxiliary shell in the combined basis.
 * @param[in]     k1        Exclusive end of the auxiliary shell batch.
 * @param[in]     geom      Pair and shell geometry, exponent cache and split coefficients.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 * @param[in]     aux_loc   Auxiliary Hermite offsets relative to envs.nbas.
 */
template<int LIJ, int LK, bool MIXED>
__device__ static inline void contract_aux_spd(RysIntEnvVars envs, MDMatrix jk,
        int p0, int p1, int k0, int k1, PairGeometry geom, int *pair_loc, int *aux_loc)
{
    setup_context();
    constexpr bool ffloat_aux_spd = MIXED && LIJ <= 4;
    constexpr int M = LIJ + LK;
    int pair_base = pair_loc[p0];
    int aux_base = aux_loc[k0-envs.nbas];
    const double *rk0 = geom.data + 7*(geom.stride + k0 - envs.nbas);
    bool group_safe = false;
    if constexpr (ffloat_aux_spd) {
        group_safe = true;
        for (int k = k0; k < k1; ++k) {
            group_safe &= fabsf(geom.packed[aux_base + (k - k0)].hi) < 4096.f;
        }
    }
    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        double center[5];
#pragma unroll
        for (int d = 0; d < 5; ++d) center[d] = geom.data[p + d*geom.stride];
        int loc = pair_base + (p-p0);
        if constexpr (ffloat_aux_spd) {
            if (group_safe) {
                contract_aux_spd_ffloat<LIJ, LK>(envs, jk, p, loc, p1-p0, k0, k1, aux_base, center, geom);
                continue;
            }
        }
        double seeds[LK == 2 ? 7 : LK == 1 ? 3 : 1][LIJ+1] = {};
        double x = center[0]-rk0[0], y = center[1]-rk0[1], z = center[2]-rk0[2];
        int first = k0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        {
            // The first primitives of a shell group are usually tight.
            // Combine the prefix whose Boys arguments all exceed the cap.
            float a = x, b = y, c = z;
            float cut = (a*a+b*b+c*c) * (1.f/radial_cutoff_3c(M)) - (float)center[3];
            unsigned u = __float_as_uint(cut > 0.f && isfinite(cut) ? cut : 0.f);
            float bound = __uint_as_float(__reduce_min_sync(__activemask(), u));
            double weight[LK == 2 ? 7 : LK == 1 ? 3 : 1] = {};
#pragma unroll 1
            for (; first < k1; ++first) {
                const double *rk = rk0 + 7*(first-k0);
                if (bound <= 0.f || (float)rk[3] > bound) break;
                const double *src = jk.dm + aux_base + (first-k0)*nf3(LK);
                if constexpr (LK == 0) {
                    weight[0] += rk[4] * src[0];
                } else if constexpr (LK == 1) {
#pragma unroll
                    for (int j = 0; j < 3; ++j) weight[j] += rk[4] * src[3-j];
                } else {
                    if (!geom.spherical) weight[0] += rk[4] * src[0];
                    weight[1] += rk[4] * src[9];
                    weight[2] += rk[4] * src[8];
                    weight[3] += rk[4] * src[7];
                    weight[4] += rk[4] * src[5];
                    weight[5] += rk[4] * src[4];
                    weight[6] += rk[4] * src[2];
                }
            }
            if (first > k0) {
                constexpr double HALF_SQRT_PI = 0.88622692545275801365;
                double inv = rsqrt(x*x+y*y+z*z), inv2 = inv * inv;
                if constexpr (LK == 0) {
                    seeds[0][0] = center[4]*weight[0] * (HALF_SQRT_PI*inv);
#pragma unroll
                    for (int n = 1; n <= M; ++n) {
                        seeds[0][n] = seeds[0][n-1] * ((1-2*n) * inv2);
                    }
                } else if constexpr (LK == 1) {
                    // For p shells the negative phase cancels the sign of F_1.
                    double f = center[4] * (HALF_SQRT_PI*inv) * inv2;
#pragma unroll
                    for (int n = 0; n <= LIJ; ++n) {
#pragma unroll
                        for (int j = 0; j < 3; ++j) seeds[j][n] = weight[j]*f;
                        f *= (-3-2*n) * inv2;
                    }
                } else {
                    double uf[M+1];
                    uf[0] = center[4] * (HALF_SQRT_PI * inv);
#pragma unroll
                    for (int n = 1; n <= M; ++n) uf[n] = uf[n-1] * ((1-2*n) * inv2);
                    if (!geom.spherical) {
                        double w_trace = weight[1] + weight[4] + weight[6];
#pragma unroll
                        for (int n = 0; n <= LIJ; ++n)
                            seeds[0][n] = weight[0] * uf[n] + w_trace * uf[n+1];
                    }
#pragma unroll
                    for (int n = 0; n <= LIJ; ++n) {
#pragma unroll
                        for (int j = 1; j < 7; ++j) seeds[j][n] = weight[j] * uf[n+2];
                    }
                }
            }
        }
#endif
#pragma unroll 1
        for (int k = first; k < k1; ++k) {
            const double *rk = geom.data + 7*(geom.stride + k - envs.nbas);
            double f[M+1];
            if constexpr (MIXED) {
                ffloat ff[M+1];
                radial_seeds_3c<M,LK == 1>(ff, jk.boys[M], geom, p, rk,
                        double_to_ffloat_fast(x), double_to_ffloat_fast(y),
                        double_to_ffloat_fast(z));
                widen_seeds_3c<M>(f, ff);
            } else {
                radial_seeds_3c<M,LK == 1>(f, jk.boys[M], geom, p, k-envs.nbas, center, rk,
                                          x, y, z);
            }
            const double *src = jk.dm + aux_base + (k-k0)*nf3(LK);
            if constexpr (LK == 0) {
                // The Hermite recurrence is linear in its seeds at fixed
                // displacement. Apply it once for all s shells on this atom.
#pragma unroll
                for (int n = 0; n <= M; ++n) seeds[0][n] += src[0] * f[n];
            } else if constexpr (LK == 1) {
#pragma unroll
                for (int j = 0; j < 3; ++j) {
#pragma unroll
                    for (int n = 0; n <= LIJ; ++n) seeds[j][n] += src[3-j] * f[n+1];
                }
            } else {
                if (!geom.spherical) {
                    double trace = src[2] + src[5] + src[9];
#pragma unroll
                    for (int n = 0; n <= LIJ; ++n)
                        seeds[0][n] += src[0]*f[n] + trace*f[n+1];
                }
#pragma unroll
                for (int n = 0; n <= LIJ; ++n) {
#pragma unroll
                    for (int j = 0; j < 3; ++j) {
#pragma unroll
                        for (int k = j; k < 3; ++k) {
                            seeds[d_seed_row(j,k)][n] += src[derivative<2>(j,k)]*f[n+2];
                        }
                    }
                }
            }
        }
        double sum[nf3(LIJ)] = {};
        if constexpr (LK == 0) {
            hermite_R<LIJ>(sum, seeds[0], x, y, z);
        } else if constexpr (LK == 1) {
            contract_p<LIJ>(sum, seeds, x, y, z);
        } else {
            contract_d<LIJ>(sum, seeds, x, y, z, geom.spherical);
        }
#pragma unroll
        for (int i = 0; i < nf3(LIJ); ++i)
            atomicAdd(jk.vj+loc+i*(p1-p0), sum[i]);
    }
}

/**
 * Contract an f or g shell. Only degree LK survives for a spherical source.
 * Cartesian shells also contribute lower degrees of the same parity.
 *
 * @param[in,out] sum           Orbital Hermite components through LIJ.
 * @param[in]     src           First auxiliary coefficient of this shell.
 * @param[in]     stride        Component spacing, one for FP64 or the batch size for ffloat.
 * @param[in]     f             Radial seeds through LIJ + LK.
 * @param[in]     x             Pair center minus auxiliary center along x.
 * @param[in]     y             Corresponding y displacement.
 * @param[in]     z             Corresponding z displacement.
 * @param[in]     half_inv_exp  1/(2*ak) for the Cartesian trace terms.
 * @param[in]     spherical     Whether the auxiliary basis is spherical.
 */
template<int LIJ, int LK, class T>
__device__ static inline void contract_fg_moments(T *sum, const T *src, int stride,
        const T *f, T x, T y, T z, T half_inv_exp, bool spherical)
{
    constexpr HermiteComponents<LK> aux;
    T d[nf3(LK)] = {};
#pragma unroll
    for (int i = 0; i < nf3(LK); ++i) {
        Component a = aux.xyz[i];
        int degree = a.x+a.y+a.z;
        if (degree == LK || (!spherical && (degree+LK)%2 == 0)) d[i] = src[i*stride];
    }
    if constexpr (LIJ <= 1) {
        if (spherical) contract_aux_spherical<LIJ,LK>(sum, d, f, x, y, z);
        else aux_moments<LIJ,LK>(sum, d, f, x, y, z, half_inv_exp);
    } else {
        // The polynomial recurrence takes the displacement from target to source.
        if (spherical) contract_polynomial<LK,LIJ,T,false,true>(sum, d, f, -x, -y, -z);
        else contract_polynomial<LK,LIJ>(sum, d, f, -x, -y, -z);
    }
}

/**
 * Contract f or g auxiliary polynomials into one orbital pair at a time.
 * Shells in the batch can have different centers.
 *
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        Read auxiliary coefficients from jk.dm and add to orbital Hermite jk.vj.
 * @param[in]     p0        First orbital pair of the batch.
 * @param[in]     p1        Exclusive end of the orbital pair batch.
 * @param[in]     k0        First auxiliary shell in the combined basis.
 * @param[in]     k1        Exclusive end of the auxiliary shell batch.
 * @param[in]     geom      Pair and shell geometry, exponent cache and split coefficients.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 * @param[in]     aux_loc   Auxiliary Hermite offsets relative to envs.nbas.
 */
template<int LIJ, int LK, bool MIXED>
__device__ static inline void contract_aux_fg(RysIntEnvVars envs, MDMatrix jk,
        int p0, int p1, int k0, int k1, PairGeometry geom, int *pair_loc, int *aux_loc)
{
    setup_context();
    constexpr int M = LIJ + LK;
    constexpr bool negate = LIJ == 0 && LK % 2;
    int pair_base = pair_loc[p0];
    int aux_base = aux_loc[k0-envs.nbas];
    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        double center[5];
#pragma unroll
        for (int d = 0; d < 5; ++d) center[d] = geom.data[p + d*geom.stride];
        double sum[nf3(LIJ)] = {};
#pragma unroll 1
        for (int k = k0; k < k1; ++k) {
            const double *rk = geom.data + 7*(geom.stride + k - envs.nbas);
            double x = center[0] - rk[0], y = center[1] - rk[1], z = center[2] - rk[2];
            double f[M+1];
            if constexpr (MIXED) {
                ffloat ff[M+1];
                ffloat xx = double_to_ffloat_fast(x);
                ffloat yy = double_to_ffloat_fast(y);
                ffloat zz = double_to_ffloat_fast(z);
                radial_seeds_3c<M,negate>(ff, jk.boys[M], geom, p, rk, xx, yy, zz);
                const ffloat *coeff = geom.packed + aux_base + (k-k0);
                if (packed_row_safe(coeff)) {
                    const ffloat *kp = (const ffloat *)(rk+5);
                    ffloat v[nf3(LIJ)] = {};
                    contract_fg_moments<LIJ,LK>(v, coeff, k1-k0, ff, xx, yy, zz, .5f*kp[0], geom.spherical);
#pragma unroll
                    for (int j = 0; j < nf3(LIJ); ++j)
                        sum[j] += unscale_dm_pair<M,seed_shift_3c<M>>(v[j]);
                    continue;
                }
                widen_seeds_3c<M>(f, ff);
            } else {
                radial_seeds_3c<M,negate>(f, jk.boys[M], geom, p, k-envs.nbas, center, rk,
                                         x, y, z);
            }
            const double *src = jk.dm + aux_base + (k-k0)*nf3(LK);
            contract_fg_moments<LIJ,LK>(sum, src, 1, f, x, y, z, .5*rk[3], geom.spherical);
        }
        int loc = pair_base + (p-p0);
#pragma unroll
        for (int i = 0; i < nf3(LIJ); ++i)
            atomicAdd(jk.vj+loc+i*(p1-p0), sum[i]);
    }
}

/**
 * Dispatch full-range, single-primitive auxiliary batches. LIJ = li + lj is the orbital
 * pair order, identified by its nf3(LIJ) components. LK is the auxiliary shell order.
 *
 * @verbatim
 * LIJ    LK     Density (DM=true)     Auxiliary vector (DM=false)
 * 0-4    0      contract_dm_s_batch   contract_aux_spd
 * 0-4    1      contract_dm_p_batch   contract_aux_spd
 * 0-4    2      contract_dm_dfg       contract_aux_spd
 * 0-4    3-4    contract_dm_dfg       contract_aux_fg
 * 5      0-1    general               contract_aux_spd
 * 6      0      general               contract_aux_spd
 * all other     general               general
 * @endverbatim
 *
 * CUDA FP64 density batches bypass this dispatcher. MD_contract_int3c2e_dm_fast
 * already covers every specialized entry in the density column.
 * The s and p helpers reuse density moments across shells on the same center.
 * General cases return false so the caller can use the shared-memory recurrence.
 * Mixed grids with LOW_ORDER_ONLY set reserve no dynamic shared memory and cover only LIJ <= 2
 * and LK <= 2. The mixed density dispatcher excludes those cases from its
 * general grid. The auxiliary-vector dispatcher also supports them there.
 *
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        DM selects orbital density to auxiliary output. Otherwise contract the
 *                          auxiliary vector into orbital pairs.
 * @param[in]     lk        Auxiliary angular momentum.
 * @param[in]     offsets   Two adjacent offsets delimiting the current orbital pair batch.
 * @param[in]     k0        First auxiliary shell in the combined basis.
 * @param[in]     k1        Exclusive end of the auxiliary shell batch.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 * @param[in]     aux_loc   Auxiliary Hermite offsets, unused in DM mode.
 * @param[in]     geom      Pair and shell geometry, optional exponent cache and split
 *                          coefficients.
 * @return True for a handled or empty batch. False requests the general path.
 */
template<bool DM, bool MIXED, bool LOW_ORDER_ONLY = false>
__device__ static inline bool try_contract_low_order(RysIntEnvVars envs, MDMatrix jk, int lk,
        int *offsets, int k0, int k1, int *pair_loc, int *aux_loc, PairGeometry geom)
{
    if (jk.omega != 0. || envs.bas[k0*BAS_SLOTS+NPRIM_OF] != 1) return false;
    int p0 = offsets[0];
    int p1 = offsets[1];
    if (p0 == p1) return true;
    // Prefix sums give the component count even with component-major storage.
    int size = pair_loc[p0+1] - pair_loc[p0];
#define SMALL(I,K) case nf3(I)*10+K: \
        if constexpr (!MIXED || (!DM && !LOW_ORDER_ONLY) || LOW_ORDER_ONLY == (I <= 2 && K <= 2)) { \
            if constexpr (DM) { \
                if constexpr (I >= 5) return false; \
                else if constexpr (K == 0) \
                    contract_dm_s_batch<I,MIXED>(envs, jk, p0, p1, k0, k1, geom, pair_loc); \
                else if constexpr (K == 1) \
                    contract_dm_p_batch<I,MIXED>(envs, jk, p0, p1, k0, k1, geom, pair_loc); \
                else \
                    contract_dm_dfg<I,K,MIXED>(envs, jk, p0, p1, k0, geom, pair_loc); \
            } else if constexpr (K <= 2) { \
                contract_aux_spd<I,K,MIXED>(envs, jk, p0, p1, k0, k1, geom, pair_loc, aux_loc); \
            } else { \
                contract_aux_fg<I,K,MIXED>(envs, jk, p0, p1, k0, k1, geom, pair_loc, aux_loc); \
            } \
            return true; \
        } else return false
    switch (size*10+lk) {
    SMALL(0,0); SMALL(0,1); SMALL(0,2); SMALL(0,3); SMALL(0,4);
    SMALL(1,0); SMALL(1,1); SMALL(1,2); SMALL(1,3); SMALL(1,4);
    SMALL(2,0); SMALL(2,1); SMALL(2,2); SMALL(2,3); SMALL(2,4);
    SMALL(3,0); SMALL(3,1); SMALL(3,2); SMALL(3,3); SMALL(3,4);
    SMALL(4,0); SMALL(4,1); SMALL(4,2); SMALL(4,3); SMALL(4,4);
    SMALL(5,0); SMALL(5,1);
    SMALL(6,0);
    default: return false;
    }
#undef SMALL
}

/**
 * Assign one block to a pair batch and an auxiliary batch. The general grid uses the
 * shared-memory recurrence for cases try_contract_low_order leaves unhandled.
 *
 * @param[in]     envs              Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk                Read orbital Hermite density from jk.dm and add to Cartesian
 *                                  auxiliary jk.vj.
 * @param[in]     shl_pair_offsets  Pair boundaries for batches of a common angular type.
 * @param[in]     ksh_offsets       Auxiliary batch boundaries in the combined shell list.
 * @param[in]     bas_ij_idx        Orbital shell pair ids encoded as i*envs.nbas+j.
 * @param[in]     pair_ij_loc       Cumulative Hermite counts giving the coefficient base of each
 *                                  batch.
 * @param[in]     nsp_lookup        Pairs per block indexed by (lij,lk), with L_AUX_MAX+1 columns.
 * @param[in]     geom              Pair and shell geometry, optional exponent cache and split
 *                                  coefficients.
 * @param[in]     kb0               First auxiliary batch in this grid, before reversing traversal.
 */
template<bool MIXED, bool LOW_ORDER_ONLY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(LOW_ORDER_ONLY ? 80 : 255) static
#else
__global__ static
#endif
void contract_int3c2e_kernel(RysIntEnvVars envs, MDMatrix jk,
                             int *shl_pair_offsets, int *ksh_offsets, uint32_t *bas_ij_idx,
                             int *pair_ij_loc, int *nsp_lookup, PairGeometry geom, int kb0)
{
    setup_context();
    int kb = gridDim_x - blockIdx_x - 1 + kb0;
    int ksh0 = ksh_offsets[kb];
    int ksh1 = ksh_offsets[kb+1];
    int lk = envs.bas[ANG_OF + ksh0*BAS_SLOTS];
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
    // CUDA sends only the remaining FP64 batches to this kernel.
    constexpr bool use_small = MIXED;
#else
    constexpr bool use_small = true;
#endif
    if constexpr (use_small) {
        if (try_contract_low_order<true,MIXED,LOW_ORDER_ONLY>(
                envs, jk, lk, shl_pair_offsets + blockIdx_y, ksh0, ksh1,
                pair_ij_loc, nullptr, geom)) return;
    }
    if constexpr (!LOW_ORDER_ONLY) {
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
    double *env = envs.env;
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

/**
 * Contract one auxiliary batch into one orbital pair batch. Only the general grid includes the
 * shared-memory fallback.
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
template<bool MIXED, bool LOW_ORDER_ONLY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(LOW_ORDER_ONLY ? 96 : 255) static
#else
__global__ static
#endif
void contract_auxvec_kernel(RysIntEnvVars envs, MDMatrix jk,
                            int *shl_pair_offsets, int *ksh_offsets,
                            uint32_t *bas_ij_idx, int *pair_ij_loc,
                            int *aux_loc, int *nsp_lookup, PairGeometry geom)
{
    setup_context();
    int ksh_block_id = gridDim_y - blockIdx_y - 1;
    int ksh = ksh_offsets[ksh_block_id];
    int lk = envs.bas[ANG_OF + ksh*BAS_SLOTS];
    if (try_contract_low_order<false,MIXED,LOW_ORDER_ONLY>(
            envs, jk, lk, shl_pair_offsets + (gridDim_x - blockIdx_x - 1),
            ksh, ksh_offsets[ksh_block_id+1], pair_ij_loc, aux_loc, geom)) return;
    if constexpr (LOW_ORDER_ONLY) return;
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

extern "C" {
/**
 * Accumulate (ij|P) Dji for one transformed density. Mixed mode separates the first nshort pair
 * batches so the low-order grid can run without dynamic shared memory.
 *
 * @param[in,out] vj                 Cartesian auxiliary output, accumulated across pair batches.
 * @param[in]     dm                 Orbital Hermite density, component-major within each batch.
 * @param[in]     n_dm               Number of input vectors, required to be one.
 * @param[in]     nk_low             Number of leading auxiliary batches through d shells.
 * @param[in]     envs               Sorted shell data and device pointers to basis parameters.
 * @param[in]     shm_size           Dynamic shared memory per general block in bytes.
 * @param[in]     nbatches_shl_pair  Number of orbital pair batches.
 * @param[in]     nbatches_ksh       Number of auxiliary shell batches.
 * @param[in]     shl_pair_offsets   Pair boundaries for batches of a common angular type.
 * @param[in]     ksh_offsets        Auxiliary batch boundaries in the combined shell list.
 * @param[in]     bas_ij_idx         Orbital shell pair ids encoded as i*envs.nbas+j.
 * @param[in]     pair_ij_loc        Cumulative Hermite counts giving the coefficient base of each
 *                                   batch.
 * @param[in]     nsp_lookup         Pairs per block indexed by (lij,lk), with L_AUX_MAX+1 columns.
 * @param[in]     centers            Pair planes, split inverse powers and auxiliary records. See
 *                                   PairGeometry.
 * @param[in]     npairs             Orbital pair count and stride of each FP64 pair plane.
 * @param[in]     map                Optional pair and shell indices whose sum selects a theta
 *                                   entry.
 * @param[in]     theta              Cached (theta, geometric prefactor) rows, used only with map.
 * @param[in]     omega              Range-separation parameter. Zero selects the full Coulomb
 *                                   operator.
 * @param[in]     boys               Device Boys tables indexed by total order.
 * @param[in]     mixed              Enable mixed arithmetic for eligible batches.
 * @param[in]     spherical          Nonzero when the auxiliary basis uses spherical projection.
 * @param[in]     nxyz               FP64 input length in doubles before the optional ffloat copy.
 * @param[in]     nshort             Leading pair batches assigned to separate grids in mixed mode.
 * @param[in]     stream             CUDA stream for asynchronous launches.
 * @return Zero on success, nonzero on a CUDA launch error.
 */
int contract_int3c2e_dm(double *vj, double *dm, int n_dm, int nk_low,
                        RysIntEnvVars *envs, int shm_size,
                        int nbatches_shl_pair, int nbatches_ksh,
                        int *shl_pair_offsets, int *ksh_offsets, uint32_t *bas_ij_idx,
                        int *pair_ij_loc, int *nsp_lookup, const double *centers, int npairs,
                        const int *map, const double *theta,
                        double omega, const BoysTaylor *boys, int mixed, int spherical,
                        int nxyz, int nshort, cudaStream_t stream)
{
    assert(n_dm == 1);
    ffloat *pack = mixed ? (ffloat *)(dm+nxyz) : nullptr;
    PairGeometry geom = {centers, npairs, map, theta, pack, (bool)spherical};
    MDMatrix jk = {vj, dm, n_dm, omega, boys};
    auto launch = [&](auto mode) {
        constexpr bool MIXED = decltype(mode)::value;
        auto threads = make_block(THREADS, 1);
        if constexpr (MIXED) {
            if (nshort && nk_low) {
                auto blocks = make_grid(nk_low, nshort);
                LAUNCH_KERNEL((contract_int3c2e_kernel<MIXED,true>), blocks, threads, 0, stream,
                            *envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, geom, 0);
            }
            if (nshort && nk_low < nbatches_ksh) {
                auto blocks = make_grid(nbatches_ksh-nk_low, nshort);
                LAUNCH_KERNEL((contract_int3c2e_kernel<MIXED,false>), blocks, threads, 0, stream,
                            *envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, geom, nk_low);
            }
        } else {
            nshort = 0;
        }
        if (nbatches_shl_pair > nshort) {
            if (shm_size > 0) {
                cudaFuncSetAttribute((contract_int3c2e_kernel<MIXED,false>), cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
            }
            auto blocks = make_grid(nbatches_ksh, nbatches_shl_pair-nshort);
            LAUNCH_KERNEL((contract_int3c2e_kernel<MIXED,false>), blocks, threads, shm_size, stream,
                        *envs, jk, shl_pair_offsets+nshort, ksh_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, geom, 0);
        }
    };
    if (mixed) launch(std::true_type{});
    else launch(std::false_type{});
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in contract_int3c2e_dm, error message = %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

/**
 * Accumulate (ij|P) cP in orbital Hermite order for the reverse Et transform. The low-order
 * grid covers the intersection of the leading nshort and nk_low batches in mixed mode.
 *
 * @param[in,out] vj                 Orbital Hermite output, accumulated across auxiliary batches.
 * @param[in]     auxvec             Auxiliary coefficients after the auxiliary Et transform.
 * @param[in]     n_dm               Number of input vectors, required to be one.
 * @param[in]     nk_low             Number of leading auxiliary batches through d shells.
 * @param[in]     envs               Sorted shell data and device pointers to basis parameters.
 * @param[in]     shm_size           Dynamic shared memory per general block in bytes.
 * @param[in]     nbatches_shl_pair  Number of orbital pair batches.
 * @param[in]     nbatches_ksh       Number of auxiliary shell batches.
 * @param[in]     shl_pair_offsets   Pair boundaries for batches of a common angular type.
 * @param[in]     ksh_offsets        Auxiliary batch boundaries in the combined shell list.
 * @param[in]     bas_ij_idx         Orbital shell pair ids encoded as i*envs.nbas+j.
 * @param[in]     pair_ij_loc        Cumulative Hermite counts giving the coefficient base of each
 *                                   batch.
 * @param[in]     aux_loc            Auxiliary Hermite offsets indexed relative to envs.nbas.
 * @param[in]     nsp_lookup         Pairs per block indexed by (lij,lk), with L_AUX_MAX+1 columns.
 * @param[in]     centers            Pair planes, split inverse powers and auxiliary records. See
 *                                   PairGeometry.
 * @param[in]     npairs             Orbital pair count and stride of each FP64 pair plane.
 * @param[in]     map                Optional pair and shell indices whose sum selects a theta
 *                                   entry.
 * @param[in]     theta              Cached (theta, geometric prefactor) rows, used only with map.
 * @param[in]     omega              Range-separation parameter. Zero selects the full Coulomb
 *                                   operator.
 * @param[in]     boys               Device Boys tables indexed by total order.
 * @param[in]     mixed              Enable mixed arithmetic for eligible batches.
 * @param[in]     spherical          Nonzero when the auxiliary basis uses spherical projection.
 * @param[in]     nxyz               FP64 input length in doubles before the optional ffloat copy.
 * @param[in]     nshort             Leading pair batches assigned to separate grids in mixed mode.
 * @param[in]     stream             CUDA stream for asynchronous launches.
 * @return Zero on success, nonzero on a CUDA launch error.
 */
int contract_int3c2e_auxvec(double *vj, double *auxvec, int n_dm, int nk_low,
                            RysIntEnvVars *envs, int shm_size,
                            int nbatches_shl_pair, int nbatches_ksh,
                            int *shl_pair_offsets, int *ksh_offsets,
                            uint32_t *bas_ij_idx, int *pair_ij_loc, int *aux_loc,
                            int *nsp_lookup, const double *centers, int npairs,
                            const int *map, const double *theta,
                            double omega, const BoysTaylor *boys, int mixed, int spherical,
                            int nxyz, int nshort,
                            cudaStream_t stream)
{
    assert(n_dm == 1);
    ffloat *pack = mixed ? (ffloat *)(auxvec+nxyz) : nullptr;
    PairGeometry geom = {centers, npairs, map, theta, pack, (bool)spherical};
    MDMatrix jk = {vj, auxvec, n_dm, omega, boys};
    auto launch = [&](auto mode) {
        constexpr bool MIXED = decltype(mode)::value;
        auto threads = make_block(THREADS, 1);
        if constexpr (!MIXED) nshort = 0;
        if (nbatches_shl_pair > nshort) {
            if (shm_size > 0) {
                cudaFuncSetAttribute((contract_auxvec_kernel<MIXED,false>), cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
            }
            auto blocks = make_grid(nbatches_shl_pair-nshort, nbatches_ksh);
            LAUNCH_KERNEL((contract_auxvec_kernel<MIXED,false>), blocks, threads, shm_size, stream,
                            *envs, jk, shl_pair_offsets+nshort, ksh_offsets, bas_ij_idx, pair_ij_loc,
                            aux_loc, nsp_lookup, geom);
        }
        if constexpr (MIXED) {
            if (nshort && nbatches_ksh > nk_low) {
                auto blocks = make_grid(nshort, nbatches_ksh-nk_low);
                LAUNCH_KERNEL((contract_auxvec_kernel<MIXED,false>), blocks, threads, 0, stream,
                                *envs, jk, shl_pair_offsets, ksh_offsets+nk_low, bas_ij_idx, pair_ij_loc,
                                aux_loc, nsp_lookup, geom);
            }
            if (nshort && nk_low) {
                auto blocks = make_grid(nshort, nk_low);
                LAUNCH_KERNEL((contract_auxvec_kernel<MIXED,true>), blocks, threads, 0, stream,
                                *envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc,
                                aux_loc, nsp_lookup, geom);
            }
        }
    };
    if (mixed) launch(std::true_type{});
    else launch(std::false_type{});
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in contract_int3c2e_auxvec, error message = %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
}
