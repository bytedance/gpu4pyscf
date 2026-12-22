/*
 * Copyright 2025 The PySCF Developers. All Rights Reserved.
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

#include "warp_size.h"

struct BoysTaylor;
struct MDMatrix {
    double *vj;
    double *dm;
    int n_dm;
    double omega;
    const BoysTaylor *boys;
};

// Lane mask of a group of threadsx lanes for __shfl_down_sync. The group can
// start at lane 32 or above on 64-wide wavefronts, which needs a 64-bit mask.
#if WARP_SIZE == 64
typedef unsigned long long lane_mask_t;
#else
typedef unsigned int lane_mask_t;
#endif

// =====================================================================
// Per-kernel-family constants for the md_j contraction.
//
// MD_J_TILE_THREADS
//   Tile-row width used by the unrolled md_j_*_* kernels. The launch
//   geometry for those kernels is `dim3 threads(16, 16)` and the
//   per-row task batching uses `sq_id = tx + 16*ty`. The qd_offset
//   layered pyramid is therefore indexed at this same width when the
//   tile16 unrolled path is selected.
//
// MD_J_QD_ALIGN
//   Alignment unit (in elements) for the per-power-of-two strata of
//   the qd_*_max pyramid in qd_offset_for_threads(). Set to the warp
//   width assumed by the kernels that consume qd_*_max so the strided
//   accesses are warp-/cache-line-friendly. `warpSize` is a
//   device-only built-in; this host-side constant mirrors it.
//   Centralizing the value here makes a future wider-wavefront port
//   a single-point change.
// =====================================================================
#ifndef MD_J_TILE_THREADS
#define MD_J_TILE_THREADS 16
#endif

#ifndef MD_J_QD_ALIGN
#define MD_J_QD_ALIGN     32
#endif

// One row of _VHFOpt._qd_groups, stored as six int32 values per shell group.
struct MDPairGroup {
    int pair0, qd0, count, tile0, li, lj;
};

typedef struct {
    int li;
    int lj;
    int lk;
    int ll;
    int lij;
    int lkl;
    int order;
    int nf3ij;
    int nf3kl;
    int nf3ijkl;
    int npairs_ij;
    int npairs_kl;
    int *pair_ij_mapping; // the significant ij pairs, mapping to i*nao+j
    int *pair_kl_mapping;
    int *pair_ij_loc; // offsets to the input dm_xyz for each ij pair
    int *pair_kl_loc;
    float *qd_ij_max; // largest dm_cond*q_cond within each block for ij pair
    float *qd_kl_max;
    float *q_cond;
    float cutoff; // cutoff to screening schwarz estimation q_ij+q_kl
    const float *q_tile_ij_max; // optional per-tile max of q_cond (2D binned order)
    const float *q_tile_kl_max;
    const double *pdata_ij;     // optional precomputed SoA [5, npairs_ij] geometry
    const double *pdata_kl;     // optional precomputed SoA [5, npairs_kl] geometry
} MDBoundsInfo;

// CUDA limits grid.y to 65535. Spread longer lists across grid.z.
static inline auto md_j_grid(int nij, int nkl)
{
    int nz = (nkl + 65534) / 65535;
    return make_grid(nij, (nkl + nz - 1) / nz, nz);
}

// Check each coefficient before converting. For out-of-range values
// the original FP64 vector remains available to the general contraction.
__device__ static inline bool ffloat_coeff_in_range(double x)
{
    unsigned hi = __double2hiint(x) & 0x7fffffffU;
    constexpr unsigned low = (1023-96) << 20;
    return hi-low < ((96+12) << 20) || (hi | __double2loint(x)) == 0;
}

// Cache the product center, 1/(ai+aj) and 1/(ai+aj)^(3/2).
__device__ static inline void cache_pair_data(double *cache, int stride, RysIntEnvVars envs,
                                 int *pairs, int task, int npairs)
{
    if (task >= npairs) {
        cache[0] = cache[stride] = cache[2*stride] = 2e5;
        cache[3*stride] = 1.;
        cache[4*stride] = 0.; // zero prefactor for padded lanes
        return;
    }
    int ij = pairs[task];
    int *bi = envs.bas + (ij / envs.nbas) * BAS_SLOTS;
    int *bj = envs.bas + (ij % envs.nbas) * BAS_SLOTS;
    double ai = envs.env[bi[PTR_EXP]];
    double aj = envs.env[bj[PTR_EXP]];
    double *ri = envs.env + bi[PTR_BAS_COORD];
    double *rj = envs.env + bj[PTR_BAS_COORD];
    double p = rsqrt(ai + aj);
    double p2 = p * p;
    double weight = aj * p2;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        cache[d*stride] = ri[d] + weight * (rj[d] - ri[d]);
    }
    cache[3*stride] = p2;
    cache[4*stride] = p2 * p;
}

int offset_for_Rt2_idx(int lij, int lkl);
int qd_offset_for_threads(int npairs, int threads);
int md_use_ffloat();

#ifdef USE_SYCL
#include "md_indices.cu"
#elif defined(__CUDACC_RDC__) || defined(__HIPCC__)
extern DEVICE_CONST int Rt2_idx_offsets[];
extern DEVICE_CONST uint16_t Rt2_ij_kl[];
extern DEVICE_CONST uint16_t Rt2_kl_ij[];
extern __constant__ int8_t c_Rt2_efg_phase[];
extern __constant__ int8_t c_Rt_tuv_fac[];
extern __constant__ uint16_t c_Rt_idx[];
#endif
