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
#include "gvhf-md/boys_mixed.cuh"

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

/*
Et_base is generated using the recursion
def get_E_tensor(l):
    Et = np.zeros((l+1, l+1))
    pow_a = np.zeros((l+1, l+1), dtype=int)
    Et[0,0] = 1
    for i in range(1, l+1):
        Et[i,0] = Et[i-1,1]
        pow_a[i,0] = pow_a[i-1,1]
        for t in range(1, l+1):
            Et[i,t] = i/(2*t)*Et[i-1,t-1]
            pow_a[i,t] = pow_a[i-1,t-1] + 1

    for i, (ix, iy, iz) in enumerate((ix, iy, l-ix-iy) for ix in reversed(range(l+1)) for iy in reversed(range(l+1-ix))):
        for n, (t, u, v) in enumerate((t, u, v) for t in range(l+1) for u in range(l+1-t) for v in range(l+1-t-u)):
            if Et[ix,t] * Et[iy,u] * Et[iz,v] != 0:
                a_idx = pow_a[ix,t] + pow_a[iy,u] + pow_a[iz,v] - 1
                if a_idx >= 0:
                    print(f'out[{i}] += Rt[{n}] * aa[{a_idx}] * {Et[ix,t] * Et[iy,u] * Et[iz,v]};')
                else:
                    print(f'out[{i}] += Rt[{n}] * {Et[ix,t] * Et[iy,u] * Et[iz,v]};')
 */
template <int L> __device__ inline
void _dot_Et(double *out, double *Rt, double ai)
{
    double aa[L+1];
    aa[0] = .5 / ai;
#pragma unroll
    for (int n = 1; n < L; n++) {
        aa[n] = aa[n-1] * aa[0];
    }
    if constexpr (L == 0) {
        out[0] = Rt[0];
    } else if constexpr (L == 1) {
        out[0] = Rt[3] * aa[0];
        out[1] = Rt[2] * aa[0];
        out[2] = Rt[1] * aa[0];
    } else if constexpr (L == 2) {
        out[0] = Rt[0] * aa[0] + Rt[9] * aa[1];
        out[1] = Rt[8] * aa[1];
        out[2] = Rt[7] * aa[1];
        out[3] = Rt[0] * aa[0] + Rt[5] * aa[1];
        out[4] = Rt[4] * aa[1];
        out[5] = Rt[0] * aa[0] + Rt[2] * aa[1];
    } else if constexpr (L == 3) {
        out[0] = Rt[10] * aa[1] * 3 + Rt[19] * aa[2];
        out[1] = Rt[4] * aa[1] + Rt[18] * aa[2];
        out[2] = Rt[1] * aa[1] + Rt[17] * aa[2];
        out[3] = Rt[10] * aa[1] + Rt[15] * aa[2];
        out[4] = Rt[14] * aa[2];
        out[5] = Rt[10] * aa[1] + Rt[12] * aa[2];
        out[6] = Rt[4] * aa[1] * 3 + Rt[9] * aa[2];
        out[7] = Rt[1] * aa[1] + Rt[8] * aa[2];
        out[8] = Rt[4] * aa[1] + Rt[6] * aa[2];
        out[9] = Rt[1] * aa[1] * 3 + Rt[3] * aa[2];
    } else if constexpr (L == 4) {
        out[0] = Rt[0] * aa[1] * 3 + Rt[25] * aa[2] * 6 + Rt[34] * aa[3];
        out[1] = Rt[19] * aa[2] * 3 + Rt[33] * aa[3];
        out[2] = Rt[16] * aa[2] * 3 + Rt[32] * aa[3];
        out[3] = Rt[0] * aa[1] + Rt[9] * aa[2] + Rt[25] * aa[2] + Rt[30] * aa[3];
        out[4] = Rt[6] * aa[2] + Rt[29] * aa[3];
        out[5] = Rt[0] * aa[1] + Rt[2] * aa[2] + Rt[25] * aa[2] + Rt[27] * aa[3];
        out[6] = Rt[19] * aa[2] * 3 + Rt[24] * aa[3];
        out[7] = Rt[16] * aa[2] + Rt[23] * aa[3];
        out[8] = Rt[19] * aa[2] + Rt[21] * aa[3];
        out[9] = Rt[16] * aa[2] * 3 + Rt[18] * aa[3];
        out[10] = Rt[0] * aa[1] * 3 + Rt[9] * aa[2] * 6 + Rt[14] * aa[3];
        out[11] = Rt[6] * aa[2] * 3 + Rt[13] * aa[3];
        out[12] = Rt[0] * aa[1] + Rt[2] * aa[2] + Rt[9] * aa[2] + Rt[11] * aa[3];
        out[13] = Rt[6] * aa[2] * 3 + Rt[8] * aa[3];
        out[14] = Rt[0] * aa[1] * 3 + Rt[2] * aa[2] * 6 + Rt[4] * aa[3];
    } else if constexpr (L == 5) {
        out[0] = Rt[21] * aa[2] * 15 + Rt[46] * aa[3] * 10 + Rt[55] * aa[4];
        out[1] = Rt[6] * aa[2] * 3 + Rt[40] * aa[3] * 6 + Rt[54] * aa[4];
        out[2] = Rt[1] * aa[2] * 3 + Rt[37] * aa[3] * 6 + Rt[53] * aa[4];
        out[3] = Rt[21] * aa[2] * 3 + Rt[30] * aa[3] * 3 + Rt[46] * aa[3] + Rt[51] * aa[4];
        out[4] = Rt[27] * aa[3] * 3 + Rt[50] * aa[4];
        out[5] = Rt[21] * aa[2] * 3 + Rt[23] * aa[3] * 3 + Rt[46] * aa[3] + Rt[48] * aa[4];
        out[6] = Rt[6] * aa[2] * 3 + Rt[15] * aa[3] + Rt[40] * aa[3] * 3 + Rt[45] * aa[4];
        out[7] = Rt[1] * aa[2] + Rt[12] * aa[3] + Rt[37] * aa[3] + Rt[44] * aa[4];
        out[8] = Rt[6] * aa[2] + Rt[8] * aa[3] + Rt[40] * aa[3] + Rt[42] * aa[4];
        out[9] = Rt[1] * aa[2] * 3 + Rt[3] * aa[3] + Rt[37] * aa[3] * 3 + Rt[39] * aa[4];
        out[10] = Rt[21] * aa[2] * 3 + Rt[30] * aa[3] * 6 + Rt[35] * aa[4];
        out[11] = Rt[27] * aa[3] * 3 + Rt[34] * aa[4];
        out[12] = Rt[21] * aa[2] + Rt[23] * aa[3] + Rt[30] * aa[3] + Rt[32] * aa[4];
        out[13] = Rt[27] * aa[3] * 3 + Rt[29] * aa[4];
        out[14] = Rt[21] * aa[2] * 3 + Rt[23] * aa[3] * 6 + Rt[25] * aa[4];
        out[15] = Rt[6] * aa[2] * 15 + Rt[15] * aa[3] * 10 + Rt[20] * aa[4];
        out[16] = Rt[1] * aa[2] * 3 + Rt[12] * aa[3] * 6 + Rt[19] * aa[4];
        out[17] = Rt[6] * aa[2] * 3 + Rt[8] * aa[3] * 3 + Rt[15] * aa[3] + Rt[17] * aa[4];
        out[18] = Rt[1] * aa[2] * 3 + Rt[3] * aa[3] + Rt[12] * aa[3] * 3 + Rt[14] * aa[4];
        out[19] = Rt[6] * aa[2] * 3 + Rt[8] * aa[3] * 6 + Rt[10] * aa[4];
        out[20] = Rt[1] * aa[2] * 15 + Rt[3] * aa[3] * 10 + Rt[5] * aa[4];
    } else if constexpr (L == 6) {
        out[0] = Rt[0] * aa[2] * 15 + Rt[49] * aa[3] * 45 + Rt[74] * aa[4] * 15 + Rt[83] * aa[5];
        out[1] = Rt[34] * aa[3] * 15 + Rt[68] * aa[4] * 10 + Rt[82] * aa[5];
        out[2] = Rt[29] * aa[3] * 15 + Rt[65] * aa[4] * 10 + Rt[81] * aa[5];
        out[3] = Rt[0] * aa[2] * 3 + Rt[13] * aa[3] * 3 + Rt[49] * aa[3] * 6 + Rt[58] * aa[4] * 6 + Rt[74] * aa[4] + Rt[79] * aa[5];
        out[4] = Rt[8] * aa[3] * 3 + Rt[55] * aa[4] * 6 + Rt[78] * aa[5];
        out[5] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 3 + Rt[49] * aa[3] * 6 + Rt[51] * aa[4] * 6 + Rt[74] * aa[4] + Rt[76] * aa[5];
        out[6] = Rt[34] * aa[3] * 9 + Rt[43] * aa[4] * 3 + Rt[68] * aa[4] * 3 + Rt[73] * aa[5];
        out[7] = Rt[29] * aa[3] * 3 + Rt[40] * aa[4] * 3 + Rt[65] * aa[4] + Rt[72] * aa[5];
        out[8] = Rt[34] * aa[3] * 3 + Rt[36] * aa[4] * 3 + Rt[68] * aa[4] + Rt[70] * aa[5];
        out[9] = Rt[29] * aa[3] * 9 + Rt[31] * aa[4] * 3 + Rt[65] * aa[4] * 3 + Rt[67] * aa[5];
        out[10] = Rt[0] * aa[2] * 3 + Rt[13] * aa[3] * 6 + Rt[22] * aa[4] + Rt[49] * aa[3] * 3 + Rt[58] * aa[4] * 6 + Rt[63] * aa[5];
        out[11] = Rt[8] * aa[3] * 3 + Rt[19] * aa[4] + Rt[55] * aa[4] * 3 + Rt[62] * aa[5];
        out[12] = Rt[0] * aa[2] + Rt[2] * aa[3] + Rt[13] * aa[3] + Rt[15] * aa[4] + Rt[49] * aa[3] + Rt[51] * aa[4] + Rt[58] * aa[4] + Rt[60] * aa[5];
        out[13] = Rt[8] * aa[3] * 3 + Rt[10] * aa[4] + Rt[55] * aa[4] * 3 + Rt[57] * aa[5];
        out[14] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 6 + Rt[4] * aa[4] + Rt[49] * aa[3] * 3 + Rt[51] * aa[4] * 6 + Rt[53] * aa[5];
        out[15] = Rt[34] * aa[3] * 15 + Rt[43] * aa[4] * 10 + Rt[48] * aa[5];
        out[16] = Rt[29] * aa[3] * 3 + Rt[40] * aa[4] * 6 + Rt[47] * aa[5];
        out[17] = Rt[34] * aa[3] * 3 + Rt[36] * aa[4] * 3 + Rt[43] * aa[4] + Rt[45] * aa[5];
        out[18] = Rt[29] * aa[3] * 3 + Rt[31] * aa[4] + Rt[40] * aa[4] * 3 + Rt[42] * aa[5];
        out[19] = Rt[34] * aa[3] * 3 + Rt[36] * aa[4] * 6 + Rt[38] * aa[5];
        out[20] = Rt[29] * aa[3] * 15 + Rt[31] * aa[4] * 10 + Rt[33] * aa[5];
        out[21] = Rt[0] * aa[2] * 15 + Rt[13] * aa[3] * 45 + Rt[22] * aa[4] * 15 + Rt[27] * aa[5];
        out[22] = Rt[8] * aa[3] * 15 + Rt[19] * aa[4] * 10 + Rt[26] * aa[5];
        out[23] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 3 + Rt[13] * aa[3] * 6 + Rt[15] * aa[4] * 6 + Rt[22] * aa[4] + Rt[24] * aa[5];
        out[24] = Rt[8] * aa[3] * 9 + Rt[10] * aa[4] * 3 + Rt[19] * aa[4] * 3 + Rt[21] * aa[5];
        out[25] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 6 + Rt[4] * aa[4] + Rt[13] * aa[3] * 3 + Rt[15] * aa[4] * 6 + Rt[17] * aa[5];
        out[26] = Rt[8] * aa[3] * 15 + Rt[10] * aa[4] * 10 + Rt[12] * aa[5];
        out[27] = Rt[0] * aa[2] * 15 + Rt[2] * aa[3] * 45 + Rt[4] * aa[4] * 15 + Rt[6] * aa[5];
    }
}

template <int L> __device__ inline
void _dot_Et_top(double *out, const double *Rt, double ai)
{
    double aL = 1.0, a1 = .5 / ai;
#pragma unroll
    for (int i = 0; i < L; ++i) aL *= a1;
    int n = 0;
#pragma unroll
    for (int x = L; x >= 0; --x) {
#pragma unroll
        for (int y = L - x; y >= 0; --y) {
            out[n++] = Rt[addr<L>(x, y, L - x - y)] * aL;
        }
    }
}

// Dot the P-tensor of the aux basis (efg_phase-weighted auxvec, already cached
// at "auxvec") into Rt at Hermite index i (out of nf3ij), producing the
// ij-Cartesian component contribution of contract('ijP,P->ij', int3c2e, auxvec).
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

struct PairGeometry {
    const double *data;
    int stride;
    const int *map;
    const double *theta;
    const ffloat *packed;
    bool spherical;
};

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
            int ij_loc0 = pair_ij_loc[pair_ij];
            const double *dm = jk.dm + ij_loc0;
            if (geom.spherical) {
                for (int i = Rt_id; i < nf3ij; i += Rt_stride) {
                    double dm_ij = dm[i];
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
                    double dm_ij = dm[i];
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
    if (geom.spherical) _dot_Et_top<LK>(vj_aux, vj_xyz, ak);
    else _dot_Et<LK>(vj_aux, vj_xyz, ak);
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

// Check each coefficient before converting. For out-of-range values
// the original FP64 vector remains available to the general contraction.
__device__ static inline bool can_split(double x)
{
    unsigned hi = __double2hiint(x) & 0x7fffffffU;
    constexpr unsigned low = (1023-96) << 20;
    return hi-low < ((96+12) << 20) || (hi | __double2loint(x)) == 0;
}

__global__ static void pack_sources(ffloat *out, const double *d, const int *groups,
                                    const int *loc, int first, int min_m, int max_m)
{
    setup_context();
    int p0 = groups[blockIdx_x];
    int n = groups[blockIdx_x+1] - p0;
    p0 -= first;
    if (n == 0) return;
    int m = loc[p0+1] - loc[p0];
    if (m < min_m || m > max_m) return;
    d += loc[p0];
    out += loc[p0];
    for (int i = threadIdx_x + blockIdx_y*blockDim_x; i < n; i += blockDim_x*gridDim_y) {
        // Transpose within the angular group so lanes read consecutive
        // pairs. A leading word of 2^12 marks a row that needs FP64.
        bool safe = true;
        for (int j = 0; j < m; ++j) {
            double v = d[i*m+j];
            safe &= can_split(v);
            out[j*n+i] = split_double(v);
        }
        if (!safe) out[i] = {4096.f,0.f};
    }
}

__device__ static constexpr int d_seed_row(int j, int k)
{
    int lo = j < k ? j : k;
    int hi = j < k ? k : j;
    return lo == 0 ? 1 + hi : lo == 1 ? 3 + hi : 6;
}

// R_{a+e_j} = x_j R_a^(1) + a_j R_{a-e_j}^(1). Contract the first
// term on all three axes before applying the Hermite recurrence.
template<int L, class T>
__device__ static inline void contract_p(T *sum, const T seeds[3][L+1],
                                         T x, T y, T z,
                                         const T *trace=nullptr,
                                         bool half_without_trace=false)
{
    T v[L+1];
#pragma unroll
    for (int n = 0; n <= L; ++n) {
        v[n] = x*seeds[0][n] + y*seeds[1][n] + z*seeds[2][n];
        if (trace) v[n] = .5f*v[n] + trace[n];
        else if (half_without_trace) v[n] = .5f*v[n];
    }
    hermite_R<L>(sum, v, x, y, z);
    if constexpr (L > 0) {
        constexpr HermiteComponents<L-1> terms;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            T r[nf3(L-1)];
            hermite_R<L-1>(r, seeds[j], x, y, z);
#pragma unroll
            for (int i = 0; i < nf3(L-1); ++i) {
                Component a = terms.xyz[i];
                int q = addr<L>(a.x+(j==0), a.y+(j==1), a.z+(j==2));
                sum[q] += (1 + (j == 0 ? a.x : j == 1 ? a.y : a.z)) * r[i];
            }
        }
    }
}

template<int L, class T>
__device__ static inline void contract_d_compact(T *sum, const T seeds[7][L+1],
                                                 T x, T y, T z, bool sph=false)
{
    T xyz[] = {x,y,z};
    T g[3][L+1] = {};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
#pragma unroll
            for (int n = 0; n <= L; ++n)
                g[j][n] += ((1+(j==k)) * xyz[k]) * seeds[d_seed_row(j,k)][n];
        }
    }
    contract_p<L>(sum, g, x, y, z, sph ? nullptr : seeds[0], sph);
    if constexpr (L >= 2) {
        constexpr HermiteComponents<L-2> terms;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
#pragma unroll
            for (int k = j; k < 3; ++k) {
                T r[nf3(L-2)];
                hermite_R<L-2>(r, seeds[d_seed_row(j,k)], x, y, z);
#pragma unroll
                for (int i = 0; i < nf3(L-2); ++i) {
                    Component a = terms.xyz[i];
                    int q = addr<L>(a.x+(j==0)+(k==0), a.y+(j==1)+(k==1), a.z+(j==2)+(k==2));
                    int u = 1 + (j == 0 ? a.x : j == 1 ? a.y : a.z);
                    int v = 1 + (k == 0 ? a.x : k == 1 ? a.y : a.z) + (k==j);
                    sum[q] += (u*v)*r[i];
                }
            }
        }
    }
}

// The projection to solid harmonics annihilates traces between target
// axes. Carry the monomial and its contractions with the linear and
// quadratic density coefficients, omitting only these target traces.
template<int L, int K, class T>
__device__ static inline void spherical_dm(T *sum, const T *d, const T *f,
                                          T x, T y, T z)
{
    constexpr HermiteComponents<K> terms;
    T r[nf3(K)], v[nf3(K)], g[3][nf3(K)];
    T xyz[] = {x,y,z};
    r[0] = T{1};
    v[0] = d[0]*f[K];
    if constexpr (L >= 1) {
        T first = {}, second = {};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            T linear = d[derivative<L>(j)];
            g[j][0] = linear*f[K];
            if constexpr (L == 2) {
                T h = {};
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    h += (1+(k==j))*d[derivative<2>(j,k)]*xyz[k];
                g[j][0] += h*f[K+1];
                first += d[derivative<2>(j,j)];
                second += xyz[j]*h;
            }
            first += xyz[j]*linear;
        }
        v[0] += first*f[K+1];
        if constexpr (L == 2) v[0] += .5f*second*f[K+2];
    }
#pragma unroll
    for (int i = 1; i < nf3(K); ++i) {
        Component a = terms.xyz[i];
        int j = a.x ? 0 : a.y ? 1 : 2;
        int h = addr<K>(a.x-(j==0),a.y-(j==1),a.z-(j==2));
        r[i] = xyz[j]*r[h];
        v[i] = xyz[j]*v[h];
        if constexpr (L == 1) v[i] += g[j][0]*r[h];
        if constexpr (L == 2) {
            v[i] += g[j][h];
#pragma unroll
            for (int k = 0; k < 3; ++k)
                g[k][i] = xyz[j]*g[k][h] + (1+(j==k))*d[derivative<2>(j,k)]*f[K]*r[h];
        }
        if (a.x+a.y+a.z == K) {
            if constexpr (L > 0 && K%2) sum[i] -= v[i];
            else sum[i] += v[i];
        }
    }
}

// Target-trace-omitted polynomial contraction for spherical d, f and g
// The lower-degree rows already contain the traces of each Cartesian
// auxiliary shell. Their radial factors at degree K-2 are F[K-2]+a F[K-1].
// At degree K-4 they are F[0]+2a F[1]+a^2 F[2], with a = 1/(2 alpha).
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

// Solid-harmonic f and g auxiliary sources have zero lower-degree Hermite
// rows and zero repeated-axis traces; only degree K contributes.
template<int L, int K, class T>
__device__ static inline void aux_moments_sph(T *sum, const T *d,
        const T *f, T x, T y, T z)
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
    T v = {}, grad[3] = {};
#pragma unroll
    for (int i = 0; i < nf3(K); ++i) {
        Component b = terms.xyz[i];
        if (b.x+b.y+b.z != K) continue;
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
    constexpr int sign = L == 1 && K%2 ? -1 : 1;
    sum[0] += sign*(v*f[K]);
    if constexpr (L == 1) {
#pragma unroll
        for (int j = 0; j < 3; ++j) sum[3-j] += sign*(p[j]*(v*f[K+1]) + grad[j]*f[K]);
    }
}

// For low orders each thread can keep the entire Hermite recurrence in
// registers. Contract a single auxiliary shell against many pairs (DM), or
// accumulate a batch of auxiliary shells into one output per pair.
template<int L, class T>
__device__ static inline void dm_radial_moments(T *m, const T *d, int s, T x, T y, T z)
{
    if constexpr (L == 0) {
        m[0] = d[0*s];
    }
    else if constexpr (L == 1) {
        m[0] = d[0*s];
        m[1] = (x*(d[3*s]) + (y*(d[2*s]) + z*(d[1*s])));
    }
    else if constexpr (L == 2) {
        m[0] = d[0*s];
        m[1] = (x*(d[6*s]) + (y*(d[3*s]) + (z*(d[1*s]) + d[2*s] + d[5*s] + d[9*s])));
        m[2] = (x*((x*(d[9*s]) + (y*(d[8*s]) + z*(d[7*s])))) + (y*((y*(d[5*s]) + z*(d[4*s]))) + z*(z*(d[2*s]))));
    }
    else if constexpr (L == 3) {
        m[0] = d[0*s];
        m[1] = (x*(d[10*s]) + (y*(d[4*s]) + (z*(d[1*s]) + d[2*s] + d[7*s] + d[16*s])));
        m[2] = (x*((x*(d[16*s]) + (y*(d[13*s]) + (z*(d[11*s]) + (d[12*s] + d[15*s] + 3*d[19*s]))))) + (y*((y*(d[7*s]) + (z*(d[5*s]) + (d[6*s] + d[18*s] + 3*d[9*s])))) + z*((z*(d[2*s]) + (d[8*s] + d[17*s] + 3*d[3*s])))));
        m[3] = (x*((x*((x*(d[19*s]) + (y*(d[18*s]) + z*(d[17*s])))) + (y*((y*(d[15*s]) + z*(d[14*s]))) + z*(z*(d[12*s]))))) + (y*((y*((y*(d[9*s]) + z*(d[8*s]))) + z*(z*(d[6*s])))) + z*(z*(z*(d[3*s])))));
    }
    else if constexpr (L == 4) {
        m[0] = d[0*s];
        m[1] = (x*(d[15*s]) + (y*(d[5*s]) + (z*(d[1*s]) + d[2*s] + d[9*s] + d[25*s])));
        m[2] = (x*((x*(d[25*s]) + (y*(d[19*s]) + (z*(d[16*s]) + (d[17*s] + d[22*s] + 3*d[31*s]))))) + (y*((y*(d[9*s]) + (z*(d[6*s]) + (d[7*s] + d[28*s] + 3*d[12*s])))) + (z*((z*(d[2*s]) + (d[10*s] + d[26*s] + 3*d[3*s]))) + (d[11*s] + d[27*s] + d[30*s] + 3*(d[4*s] + d[14*s] + d[34*s])))));
        m[3] = (x*((x*((x*(d[31*s]) + (y*(d[28*s]) + (z*(d[26*s]) + (d[27*s] + d[30*s] + 6*d[34*s]))))) + (y*((y*(d[22*s]) + (z*(d[20*s]) + (d[21*s] + 3*(d[24*s] + d[33*s]))))) + z*((z*(d[17*s]) + (d[23*s] + 3*(d[18*s] + d[32*s]))))))) + (y*((y*((y*(d[12*s]) + (z*(d[10*s]) + (d[11*s] + d[30*s] + 6*d[14*s])))) + z*((z*(d[7*s]) + (d[29*s] + 3*(d[8*s] + d[13*s])))))) + z*(z*((z*(d[3*s]) + (d[11*s] + d[27*s] + 6*d[4*s]))))));
        m[4] = (x*((x*((x*((x*(d[34*s]) + (y*(d[33*s]) + z*(d[32*s])))) + (y*((y*(d[30*s]) + z*(d[29*s]))) + z*(z*(d[27*s]))))) + (y*((y*((y*(d[24*s]) + z*(d[23*s]))) + z*(z*(d[21*s])))) + z*(z*(z*(d[18*s])))))) + (y*((y*((y*((y*(d[14*s]) + z*(d[13*s]))) + z*(z*(d[11*s])))) + z*(z*(z*(d[8*s]))))) + z*(z*(z*(z*(d[4*s]))))));
    }
}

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

template<int M, int SHIFT>
__device__ static inline double unscale_dm_pair(ffloat v)
{
    if constexpr (M <= 6) return widen_pair<SHIFT>(v);
    else return ffloat_to_double(v) * (1.0 / double(1ULL << SHIFT));
}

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
        int loc = pair_base + (p-p0)*nf3(LIJ);
        double x = center[0] - rk0[0];
        double y = center[1] - rk0[1];
        double z = center[2] - rk0[2];
#if defined(__CUDA_ARCH__)
        if constexpr (MIXED) {
            constexpr int shift = 32;
            constexpr float weight_scale = float(1ULL << shift);
            const ffloat *powers = (const ffloat *)(geom.data + 5*geom.stride);
            ffloat p_inv = powers[2*p];
            ffloat p_pow = {powers[2*p+1].hi * weight_scale, powers[2*p+1].lo * weight_scale};
            if constexpr (LIJ == 0) {
                double d0 = jk.dm[loc];
                ffloat xx = split_double(x), yy = split_double(y), zz = split_double(z);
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
                            ffloat s = paired_fp32_rsqrt(rr, r2);
                            ffloat f0 = paired_fp32_product(p_pow*s, split_double(HALF_SQRT_PI));
                            s_far = d0 * widen_pair<shift>(f0);
                            have_far = true;
                        }
                        sum_s[b] += s_far * rk[4];
                    } else {
                        ffloat ff[1];
                        boys_paired_fp32<0>(jk.boys[0], ff, inv, rr, p_pow * kp[1]);
                        sum_s[b] += d0 * widen_pair<shift>(ff[0]);
                    }
                }
                continue;
            } else {
                int stride = p1 - p0;
                const ffloat *coeff = geom.packed + pair_base + (p - p0);
                bool safe = fabsf(coeff[0].hi) < 4096.f;
                if (__all_sync(__activemask(), safe)) {
                    ffloat xx = split_double(x), yy = split_double(y), zz = split_double(z);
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
                                ffloat s = paired_fp32_rsqrt(rr, r2);
                                ffloat f = paired_fp32_product(p_pow*s, split_double(HALF_SQRT_PI));
                                ffloat v = m[0] * f;
#pragma unroll
                                for (int n = 1; n <= LIJ; ++n) {
                                    f = paired_fp32_product(f, -((2*n-1) * r2));
                                    v += m[n] * f;
                                }
                                s_far = widen_pair<shift>(v);
                                have_far = true;
                            }
                            sum_s[b] += s_far * rk[4];
                        } else {
                            ffloat ff[LIJ+1];
                            boys_paired_fp32<LIJ>(jk.boys[LIJ], ff, inv, rr, p_pow * kp[1]);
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
#endif
        double rr = x*x + y*y + z*z;
        const double *src = jk.dm + loc;
        double m[LIJ+1];
        dm_radial_moments<LIJ>(m, src, 1, x, y, z);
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
        int loc = pair_base + (p-p0)*nf3(LIJ);
        double x = center[0] - rk0[0];
        double y = center[1] - rk0[1];
        double z = center[2] - rk0[2];
#if defined(__CUDA_ARCH__)
        if constexpr (MIXED) {
            constexpr int shift = 32;
            constexpr float weight_scale = float(1ULL << shift);
            const ffloat *powers = (const ffloat *)(geom.data + 5*geom.stride);
            ffloat p_inv = powers[2*p];
            ffloat p_pow = {powers[2*p+1].hi * weight_scale, powers[2*p+1].lo * weight_scale};
            if constexpr (LIJ == 0) {
                double d0 = jk.dm[loc];
                ffloat xx = split_double(x), yy = split_double(y), zz = split_double(z);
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
                            ffloat s = paired_fp32_rsqrt(rr, r2);
                            ffloat f0 = paired_fp32_product(p_pow*s, split_double(HALF_SQRT_PI));
                            double f1 = d0 * widen_pair<shift>(paired_fp32_product(f0, -r2));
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
                        boys_paired_fp32<1>(jk.boys[1], ff, inv, rr, p_pow * kp[1]);
                        double f1 = d0 * widen_pair<shift>(ff[1]);
                        sum_p[b][0] += x * f1;
                        sum_p[b][1] += y * f1;
                        sum_p[b][2] += z * f1;
                    }
                }
                continue;
            } else {
                int stride = p1 - p0;
                const ffloat *coeff = geom.packed + pair_base + (p - p0);
                bool safe = fabsf(coeff[0].hi) < 4096.f;
                if (__all_sync(__activemask(), safe)) {
                    ffloat xx = split_double(x), yy = split_double(y), zz = split_double(z);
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
                                ffloat s = paired_fp32_rsqrt(rr, r2);
                                ffloat f = paired_fp32_product(p_pow*s, split_double(HALF_SQRT_PI));
                                f = paired_fp32_product(f, -r2);
                                ffloat v0 = pm[0][0] * f, v1 = pm[1][0] * f, v2 = pm[2][0] * f;
#pragma unroll
                                for (int n = 1; n <= LIJ; ++n) {
                                    f = paired_fp32_product(f, -((2*n+1) * r2));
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
                            boys_paired_fp32<M>(jk.boys[M], ff, inv, rr, p_pow * kp[1]);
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
#endif
        double rr = x*x + y*y + z*z;
        const double *src = jk.dm + loc;
        double pm[3][LIJ+1];
        {
            double m[LIJ+1];
            dm_radial_moments<LIJ>(m, src, 1, x, y, z);
            if constexpr (LIJ > 0) {
                double g[3][LIJ > 0 ? LIJ : 1];
                dm_p_grad_moments<LIJ>(g, src, 1, x, y, z);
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

// Same-center s, p and d auxiliary contraction in paired FP32.
template<int LIJ, int LK>
__device__ static inline void contract_aux_spd_paired(
        const RysIntEnvVars &envs, const MDMatrix &jk, int p, int loc,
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
    ffloat xx = split_double(x), yy = split_double(y), zz = split_double(z);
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
            ffloat s = paired_fp32_rsqrt(rr, r2);
            ffloat base_f = paired_fp32_product(p_pow * s, split_double(HALF_SQRT_PI));
            if constexpr (LK == 0) {
                fweight[0] = exact_add(fweight[0].hi, fweight[0].lo);
                ffloat f = paired_fp32_product(base_f, fweight[0]);
                fseeds[0][0] = f;
#pragma unroll
                for (int n = 1; n <= M; ++n) {
                    f = paired_fp32_product(f, -((2*n-1) * r2));
                    fseeds[0][n] = f;
                }
            } else if constexpr (LK == 1) {
#pragma unroll
                for (int j = 0; j < 3; ++j)
                    fweight[j] = exact_add(fweight[j].hi, fweight[j].lo);
                ffloat f = paired_fp32_product(base_f, r2);
#pragma unroll
                for (int n = 0; n <= LIJ; ++n) {
#pragma unroll
                    for (int j = 0; j < 3; ++j) fseeds[j][n] = paired_fp32_product(fweight[j], f);
                    if (n < LIJ) f = paired_fp32_product(f, -((2*n+3) * r2));
                }
            } else {
#pragma unroll
                for (int j = 1; j < 7; ++j)
                    fweight[j] = exact_add(fweight[j].hi, fweight[j].lo);
                ffloat uf[M+1];
                uf[0] = base_f;
#pragma unroll
                for (int n = 1; n <= M; ++n)
                    uf[n] = paired_fp32_product(uf[n-1], -((2*n-1) * r2));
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
#if defined(__CUDA_ARCH__)
        if (rr.hi >= threshold * inv.hi) {
            ffloat r2;
            ffloat s = paired_fp32_rsqrt(rr, r2);
            constexpr double HALF_SQRT_PI = 0.88622692545275801365;
            ff[0] = paired_fp32_product(scale*s, split_double(HALF_SQRT_PI));
#pragma unroll
            for (int n = 1; n <= M; ++n) {
                ff[n] = paired_fp32_product(ff[n-1], -((2*n-1) * r2));
            }
        } else
#endif
        {
            boys_paired_fp32<M>(jk.boys[M], ff, inv, rr, scale);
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
        contract_d_compact<LIJ>(v, fseeds, xx, yy, zz, geom.spherical);
    }
#pragma unroll
    for (int i = 0; i < nf3(LIJ); ++i) {
        atomicAdd(jk.vj+loc+i, widen_pair<shift>(v[i]));
    }
}

template<int LIJ, int LK, bool DM, bool MIXED>
__device__ static inline void contract_small(RysIntEnvVars envs, MDMatrix jk,
        int p0, int p1, int k0, int k1, PairGeometry geom, int *pair_loc, int *aux_loc)
{
    setup_context();
#if defined(__CUDA_ARCH__)
    constexpr bool paired_aux_spd = MIXED && !DM && LIJ <= 4 && LK <= 2;
#else
    constexpr bool paired_aux_spd = false;
#endif
    constexpr int M = LIJ + LK;
    // Smallest integer T with Q(M + 1/2, T) < 3.5e-17 for each order.
    // Beyond it the radial integral depends only on distance. Allow
    // half a table interval for rounding in the FP32 warp tests.
    constexpr int cutoff[] = {36, 40, 44, 47, 50, 52, 55, 57, 60};
    constexpr float threshold = cutoff[M] + 1.f/64;
    constexpr HermiteComponents<LIJ> ij;
    constexpr HermiteComponents<LK> aux;
    double sum[DM ? nf3(LK) : nf3(LIJ)] = {};
    // All pairs and all shells in this block have fixed component counts.
    int pair_base = pair_loc[p0];
    int aux_base = DM ? 0 : aux_loc[k0-envs.nbas];
    bool group_safe = false;
    if constexpr (paired_aux_spd) {
        group_safe = true;
        for (int k = k0; k < k1; ++k) {
            group_safe &= fabsf(geom.packed[aux_base + (k - k0)].hi) < 4096.f;
        }
    }
    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        double center[5];
#pragma unroll
        for (int d = 0; d < 5; ++d) center[d] = geom.data[p + d*geom.stride];
        int loc = pair_base + (p-p0)*nf3(LIJ);
        if constexpr (paired_aux_spd) {
            if (group_safe) {
                contract_aux_spd_paired<LIJ, LK>(envs, jk, p, loc, k0, k1, aux_base, center, geom);
                continue;
            }
        }
        double seeds[LK == 2 ? 7 : LK == 1 ? 3 : 1][LIJ+1] = {};
        const double *rk0 = geom.data + 7*(geom.stride + k0 - envs.nbas);
        int first = k0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (!DM && LK <= 2) {
            // The first primitives of a shell group are usually tight.
            // Combine the prefix whose Boys arguments all exceed the cap.
            double x = center[0]-rk0[0], y = center[1]-rk0[1], z = center[2]-rk0[2];
            float a = x, b = y, c = z;
            float cut = (a*a+b*b+c*c) * (1.f/threshold) - (float)center[3];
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
            const double *coord = LK <= 2 ? rk0 : rk;
            double x = center[0] - coord[0];
            double y = center[1] - coord[1];
            double z = center[2] - coord[2];
            // Only Hermite components with the same parity as LK are present.
            constexpr bool polynomial = LIJ >= 1 && LIJ <= 4 && LK >= (DM ? 1 : 2);
            double f[M+1];
            const double *src = jk.dm + (DM ? loc : aux_base + (k-k0)*nf3(LK));
#if defined(__CUDA_ARCH__)
            constexpr bool paired = MIXED;
#else
            constexpr bool paired = false;
#endif
            if constexpr (paired) {
                ffloat ff[M+1];
                ffloat xx = split_double(x), yy = split_double(y), zz = split_double(z);
                // The three-center source may be as small as 2^-96.
                // Protect its low word even for s and p interactions.
                constexpr int shift = M <= 4 ? 32 : paired_fp32_boys_shift(M);
                const ffloat *powers = (const ffloat *)(geom.data + 5*geom.stride);
                const ffloat *kp = (const ffloat *)(rk+5);
                ffloat scale = powers[2*p+1] * kp[1];
                if constexpr (!polynomial && LK % 2) scale = {-scale.hi,-scale.lo};
                constexpr float weight = float(1ULL << shift);
                scale = {scale.hi*weight, scale.lo*weight};
                // The squared terms are nonnegative, allowing an ordered sum.
                ffloat rr = positive_madd(xx, xx, positive_madd(yy, yy, zz*zz));
                ffloat inv = ffloat_add(powers[2*p], kp[0]);
#if defined(__CUDA_ARCH__)
                if (rr.hi >= threshold * inv.hi) {
                    ffloat r2;
                    ffloat s = paired_fp32_rsqrt(rr, r2);
                    constexpr double HALF_SQRT_PI = 0.88622692545275801365;
                    ff[0] = paired_fp32_product(scale*s, split_double(HALF_SQRT_PI));
#pragma unroll
                    for (int n = 1; n <= M; ++n) {
                        ffloat ratio = -((2*n-1) * r2);
                        ff[n] = paired_fp32_product(ff[n-1], ratio);
                    }
                } else
#endif
                {
                    boys_paired_fp32<M>(jk.boys[M], ff, inv, rr, scale);
                }
                constexpr bool scalar_dm = DM && LIJ == 0 && LK >= 1;
                if constexpr (scalar_dm) {
                    ffloat r[nf3(M)] = {};
                    if (LK >= 2 && geom.spherical) {
                        ffloat unit = FFLOAT_ONE;
                        spherical_dm<0,LK>(r, &unit, ff, xx, yy, zz);
                    } else {
                        hermite_R<M>(r, ff, xx, yy, zz);
                    }
#pragma unroll
                    for (int j = 0; j < nf3(LK); ++j) {
                        Component b = aux.xyz[j];
                        if (b.x+b.y+b.z == LK)
                            sum[j] += src[0]*widen_pair<shift>(r[j]);
                    }
                    if constexpr (LK >= 2) {
                        if (!geom.spherical) {
#pragma unroll
                            for (int j = 0; j < nf3(LK); ++j) {
                                Component b = aux.xyz[j];
                                if (b.x+b.y+b.z < LK && (b.x+b.y+b.z+LK) % 2 == 0)
                                    sum[j] += src[0]*widen_pair<shift>(r[j]);
                            }
                        }
                    }
                    continue;
                }
#if defined(__CUDA_ARCH__)
                constexpr bool dm_poly = DM && LIJ >= 1 && LIJ <= 4;
                constexpr bool aux_poly = !DM && LIJ <= 4 && LK >= 3;
                if constexpr (dm_poly || aux_poly) {
                    constexpr int L = DM ? LIJ : LK;
                    constexpr int K = DM ? LK : LIJ;
                    int base = DM ? pair_base + p-p0 : aux_base + k-k0;
                    int stride = DM ? p1-p0 : k1-k0;
                    const ffloat *coeff = geom.packed + base;
                    bool safe = fabsf(coeff[0].hi) < 4096.f;
                    constexpr HermiteComponents<L> source;
                    ffloat d[nf3(L)];
                    if constexpr (!DM) {
#pragma unroll
                        for (int i = 0; i < nf3(L); ++i) {
                            Component a = source.xyz[i];
                            d[i] = (a.x+a.y+a.z == L) ? coeff[i*stride] : FFLOAT_ZERO;
                        }
                        if (!geom.spherical) {
#pragma unroll
                            for (int i = 0; i < nf3(L); ++i) {
                                Component a = source.xyz[i];
                                if (a.x+a.y+a.z < L && (a.x+a.y+a.z+L) % 2 == 0)
                                    d[i] = coeff[i*stride];
                            }
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < nf3(L); ++i) d[i] = coeff[i*stride];
                    }
                    if (__all_sync(__activemask(), safe)) {
                        ffloat v[nf3(K)] = {};
                        if constexpr (DM && LIJ <= 2 && LK >= 2) {
                            if (geom.spherical) spherical_dm<L,K>(v, d, ff, xx, yy, zz);
                            else contract_polynomial<L,K>(v, d, ff, xx, yy, zz);
                        } else if constexpr (DM && LIJ >= 3 && LK >= 2) {
                            if (geom.spherical) contract_polynomial<L,K,ffloat,true,false>(v, d, ff, xx, yy, zz);
                            else contract_polynomial<L,K>(v, d, ff, xx, yy, zz);
                        } else if constexpr (!DM && LIJ <= 1 && LK >= 3) {
                            if (geom.spherical) aux_moments_sph<K,L>(v, d, ff, xx, yy, zz);
                            else aux_moments<K,L>(v, d, ff, xx, yy, zz, .5f*kp[0]);
                        } else if constexpr (DM || LIJ == 0) {
                            contract_polynomial<L,K>(v, d, ff, xx, yy, zz);
                        } else {
                            if (geom.spherical) contract_polynomial<L,K,ffloat,false,true>(v, d, ff, -xx, -yy, -zz);
                            else contract_polynomial<L,K>(v, d, ff, -xx, -yy, -zz);
                        }
                        if constexpr (DM && K >= 2) {
                            constexpr HermiteComponents<K> terms;
#pragma unroll
                            for (int j = 0; j < nf3(K); ++j) {
                                Component a = terms.xyz[j];
                                if (a.x+a.y+a.z != K) continue;
                                if constexpr (M <= 6) sum[j] += widen_pair<shift>(v[j]);
                                else sum[j] += ffloat_to_double(v[j]) / paired_fp32_boys_scale<M>;
                            }
                            if (!geom.spherical) {
#pragma unroll
                                for (int j = 0; j < nf3(K); ++j) {
                                    Component a = terms.xyz[j];
                                    if (a.x+a.y+a.z == K || (a.x+a.y+a.z+K) % 2) continue;
                                    if constexpr (M <= 6) sum[j] += widen_pair<shift>(v[j]);
                                    else sum[j] += ffloat_to_double(v[j]) / paired_fp32_boys_scale<M>;
                                }
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < nf3(K); ++j) {
                                constexpr HermiteComponents<K> terms;
                                Component a = terms.xyz[j];
                                if (DM && (a.x+a.y+a.z+K) % 2) continue;
                                if constexpr (M <= 6) sum[j] += widen_pair<shift>(v[j]);
                                else sum[j] += ffloat_to_double(v[j]) / paired_fp32_boys_scale<M>;
                            }
                        }
                        continue;
                    }
                }
#endif
                if constexpr (!scalar_dm) {
#pragma unroll
                    for (int n = 0; n <= M; ++n) {
                        // The 2^24 normalization in widen_pair can overflow for
                        // uncontracted order-seven and order-eight Boys seeds.
                        if constexpr (M <= 6) f[n] = widen_normalized<shift>(ff[n]);
                        else f[n] = ffloat_to_double(ff[n]) / paired_fp32_boys_scale<M>;
                    }
                }
            } else {
                double rr = x*x+y*y+z*z;
                double theta, fac;
                double arg = 0.;
                if (geom.map) {
                    int idx = geom.map[p] + geom.map[geom.stride + k - envs.nbas];
                    double2 item = ((const double2 *)geom.theta)[idx];
                    theta = D2X(item);
                    fac = D2Y(item);
                    arg = theta * rr;
                }
                if (arg >= threshold) {
                    constexpr double HALF_SQRT_PI = 0.88622692545275801365;
                    double inv = rsqrt(rr);
                    fac = center[4] * rk[4];
                    if constexpr (!polynomial && LK % 2) fac = -fac;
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
                    if constexpr (!polynomial && LK % 2) fac = -fac;
                    boys_taylor(jk.boys[M], f, arg, M, 1);
#pragma unroll
                    for (int n = 0; n <= M; ++n) {
                        f[n] *= fac;
                        fac *= -2. * theta;
                    }
                }
            }
            if constexpr (DM && LIJ <= 2 && LK >= 2) {
                if (geom.spherical) {
                    spherical_dm<LIJ,LK>(sum, src, f, x, y, z);
                    continue;
                }
            } else if constexpr (DM && LIJ >= 3 && LIJ <= 4 && LK >= 2) {
                if (geom.spherical) {
                    contract_polynomial<LIJ,LK,double,true,false>(sum, src, f, x, y, z);
                    continue;
                }
            }
            if constexpr (!DM && LK == 0) {
                // The Hermite recurrence is linear in its seeds at fixed
                // displacement. Apply it once for all s shells on this atom.
#pragma unroll
                for (int n = 0; n <= M; ++n) seeds[0][n] += src[0] * f[n];
            } else if constexpr (!DM && LK == 1) {
#pragma unroll
                for (int j = 0; j < 3; ++j) {
#pragma unroll
                    for (int n = 0; n <= LIJ; ++n) seeds[j][n] += src[3-j] * f[n+1];
                }
            } else if constexpr (!DM && LK == 2) {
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
            } else if constexpr (DM && LK == 0 && LIJ == 1) {
                double linear = x*src[3] + y*src[2] + z*src[1];
                sum[0] += src[0]*f[0] + linear*f[1];
            } else if constexpr (DM && LK == 0 && LIJ == 2) {
                double trace = src[9] + src[5] + src[2];
                double linear = x*src[6] + y*src[3] + z*src[1];
                double quadratic = x*(x*src[9] + y*src[8] + z*src[7])
                                 + y*(y*src[5] + z*src[4]) + z*(z*src[2]);
                sum[0] += src[0]*f[0] + (linear+trace)*f[1] + quadratic*f[2];
            } else if constexpr (!DM && LIJ <= 1 && LK >= 3) {
                if (geom.spherical) aux_moments_sph<LIJ,LK>(sum, src, f, x, y, z);
                else aux_moments<LIJ,LK>(sum, src, f, x, y, z, .5*rk[3]);
            } else if constexpr (polynomial) {
                // Contract before differentiating to avoid materializing R.
                // The target derivatives include the sign.
                if constexpr (DM) {
                    contract_polynomial<LIJ,LK>(sum, src, f, x, y, z);
                } else {
                    double d[nf3(LK)] = {};
#pragma unroll
                    for (int j = 0; j < nf3(LK); ++j) {
                        Component b = aux.xyz[j];
                        if (b.x+b.y+b.z == LK) d[j] = src[j];
                    }
                    if constexpr (LK >= 3) {
                        if (geom.spherical) {
                            contract_polynomial<LK,LIJ,double,false,true>(sum, d, f, -x, -y, -z);
                        } else {
#pragma unroll
                            for (int j = 0; j < nf3(LK); ++j) {
                                Component b = aux.xyz[j];
                                if (b.x+b.y+b.z < LK && (b.x+b.y+b.z+LK) % 2 == 0) d[j] = src[j];
                            }
                            contract_polynomial<LK,LIJ>(sum, d, f, -x, -y, -z);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < nf3(LK); ++j) {
                            Component b = aux.xyz[j];
                            if (b.x+b.y+b.z < LK && (b.x+b.y+b.z+LK) % 2 == 0) d[j] = src[j];
                        }
                        contract_polynomial<LK,LIJ>(sum, d, f, -x, -y, -z);
                    }
                }
            } else {
                double r[nf3(M)];
                hermite_R<M>(r, f, x, y, z);
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) {
                    Component a = ij.xyz[i];
#pragma unroll
                    for (int j = 0; j < nf3(LK); ++j) {
                        Component b = aux.xyz[j];
                        if ((b.x+b.y+b.z+LK) % 2) continue;
                        double s = r[addr<M>(a.x+b.x, a.y+b.y, a.z+b.z)];
                        sum[DM ? j : i] += s * src[DM ? i : j];
                    }
                }
            }
        }
        if constexpr (!DM) {
            if constexpr (LK == 0) {
                hermite_R<LIJ>(sum, seeds[0], center[0]-rk0[0], center[1]-rk0[1], center[2]-rk0[2]);
            } else if constexpr (LK == 1) {
                contract_p<LIJ>(sum, seeds, center[0]-rk0[0], center[1]-rk0[1], center[2]-rk0[2]);
            } else if constexpr (LK == 2) {
                contract_d_compact<LIJ>(sum, seeds, center[0]-rk0[0], center[1]-rk0[1], center[2]-rk0[2], geom.spherical);
            }
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) {
                atomicAdd(jk.vj+loc+i, sum[i]);
                sum[i] = 0.;
            }
        }
    }
    if constexpr (DM) {
        const int *bk = envs.bas + k0*BAS_SLOTS;
        double ck = envs.env[bk[PTR_COEFF]];
        constexpr int ncart = (LK+1)*(LK+2)/2;
        double v[ncart];
        if constexpr (LK >= 2 && LK <= 4) {
            if (geom.spherical) _dot_Et_top<LK>(v, sum, envs.env[bk[PTR_EXP]]);
            else _dot_Et<LK>(v, sum, envs.env[bk[PTR_EXP]]);
        } else {
            _dot_Et<LK>(v, sum, envs.env[bk[PTR_EXP]]);
        }
        int loc = envs.ao_loc[k0] - envs.ao_loc[envs.nbas];
#pragma unroll
        for (int i = 0; i < ncart; ++i) {
            double val = v[i];
            for (int off = WARP_SIZE/2; off > 0; off /= 2) {
                val += __shfl_down_sync(WARP_FULL_MASK, val, off, WARP_SIZE);
            }
            if (threadIdx_x % WARP_SIZE == 0) atomicAdd(jk.vj+loc+i, val * ck);
        }
    }
}

template<bool DM, bool MIXED, bool SHORT = false>
__device__ static inline bool try_small(RysIntEnvVars envs, MDMatrix jk, int lk,
        int *offsets, int k0, int k1, int *pair_loc, int *aux_loc, PairGeometry geom)
{
    if (jk.omega != 0. || envs.bas[k0*BAS_SLOTS+NPRIM_OF] != 1) return false;
    int p0 = offsets[0];
    int p1 = offsets[1];
    if (p0 == p1) return true;
    // A pair at order I has exactly nf3(I) consecutive coefficients.
    // The stride identifies I without decoding the two shell indices.
    int size = pair_loc[p0+1] - pair_loc[p0];
#define SMALL(I,K) case nf3(I)*10+K: \
        if constexpr (!MIXED || (!DM && !SHORT) || SHORT == (I <= 2 && K <= 2)) { \
            if constexpr (DM && I <= 4 && K == 0) { \
                contract_dm_s_batch<I,MIXED>(envs, jk, p0, p1, k0, k1, geom, pair_loc); \
                return true; \
            } else if constexpr (DM && I <= 4 && K == 1) { \
                contract_dm_p_batch<I,MIXED>(envs, jk, p0, p1, k0, k1, geom, pair_loc); \
                return true; \
            } else if constexpr (DM && I >= 5) { \
                return false; \
            } else { \
                contract_small<I,K,DM,MIXED>(envs, jk, p0, p1, k0, k1, geom, pair_loc, aux_loc); \
                return true; \
            } \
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

template<bool MIXED, bool SHORT>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(SHORT ? 80 : 255) static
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
    if (try_small<true,MIXED,SHORT>(envs, jk, lk, shl_pair_offsets + blockIdx_y,
                        ksh0, ksh1, pair_ij_loc, nullptr, geom)) return;
    if constexpr (!SHORT) {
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

// IJ_SIZE bounds the number of (Rt_id-strided) ij Hermite components handled
// by a single thread; picked per LK to match the nsp_per_block/Rt_stride
// combinations produced by the host-side sizing formula in j_engine_3c2e.py.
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
            int ij_loc0 = pair_ij_loc[pair_ij];
#pragma unroll
            for (int n = 0, i = Rt_id; n < IJ_SIZE; ++n, i += Rt_stride) {
                if (i >= nf3ij) break;
                atomicAdd(jk.vj+ij_loc0+i, vj_xyz[n]);
            }
        }
    }
}

template<bool MIXED, bool SHORT>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(SHORT ? 96 : 255) static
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
    if (try_small<false,MIXED,SHORT>(envs, jk, lk, shl_pair_offsets + (gridDim_x - blockIdx_x - 1),
                         ksh, ksh_offsets[ksh_block_id+1], pair_ij_loc, aux_loc, geom)) return;
    if constexpr (SHORT) return;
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
// contract('ijP,ji->P', int3c2e, dm)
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
    if (mixed == 1) {
        auto blocks = make_grid(nbatches_shl_pair, 32);
        auto threads = make_block(THREADS, 1);
        LAUNCH_KERNEL(pack_sources, blocks, threads, 0, stream,
                      pack, dm, shl_pair_offsets, pair_ij_loc, 0, 4, nf3(6));
    }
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

// contract('ijP,P->ij', int3c2e, auxvec)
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
    if (mixed == 1) {
        auto blocks = make_grid(nbatches_ksh, 1);
        auto threads = make_block(32, 1);
        LAUNCH_KERNEL(pack_sources, blocks, threads, 0, stream,
                      pack, auxvec, ksh_offsets, aux_loc, (int)envs->nbas, 1, nf3(4));
    }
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
