/*
 * Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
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

#include "warp_size.h"
#include "gvhf-rys/vhf.cuh"
#include "gvhf-md/boys.cu"
#include "gvhf-md/md_j.cuh"

#define RT2_MAX 9
#define IJ_SIZE 11
#define IJ_SIZE_FOR_MULTIDM 8
#define DM_BLOCK 4
// 48KB ~18, 96KB ~41, 160KB ~61
#define RT_TMP_SIZE 31
#define RT2_IDX_CACHE_SIZE (35*56)

#define ADDR(l, t, u, v) \
        ((l+1)*(l+2)*(l+3)/6 - ((l)-(t)+1)*((l)-(t)+2)*((l)-(t)+3)/6 + \
         ((l)-(t)+1)*((l)-(t)+2)/2 - ((l)-(t)-(u)+1)*((l)-(t)-(u)+2)/2 + (v))

// Advance one Hermite level in place. The gout_stride threads of a quartet
// stage their new components locally until every thread has finished reading
// the old level. This saves a second shared Rt array.
__device__
inline void iter_Rt_n(double *Rt, double rx, double ry, double rz, int l,
                      int nsq_per_block, int gout_id, int gout_stride)
{
    setup_context();
    int nf2 = (l + 1) * (l + 2) / 2;
    int nf3 = nf2 * (l + 3) / 3;
    int offsets = nf3 * l / 4 - l; //l*(l+1)*(l+2)*(l+3)/24 - l;
    const uint16_t *p1 = c_Rt_idx + offsets;
    const int8_t *tuv_fac = c_Rt_tuv_fac + offsets;
    double Rt_tmp[RT_TMP_SIZE];
    nf2 -= 1; // Drop the first element in Rt. It is assigned outside
    nf3 -= 1;
    for (int n = 0; n < RT_TMP_SIZE; ++n) {
        int i = n * gout_stride + gout_id;
        if (i >= nf3) break;
        Rt_tmp[n] = tuv_fac[i] * Rt[p1[i]*nsq_per_block];
        // In storage order, raise z for pure z terms, y for the remaining
        // terms with x degree zero, then x for all other terms.
        if (i < l) {
            Rt_tmp[n] += rz * Rt[i*nsq_per_block];
        } else if (i < nf2) {
            Rt_tmp[n] += ry * Rt[(i-l)*nsq_per_block];
        } else {
            Rt_tmp[n] += rx * Rt[(i-nf2)*nsq_per_block];
        }
    }
    __syncthreads();
    for (int n = 0; n < RT_TMP_SIZE; ++n) {
        int i = n * gout_stride + gout_id;
        if (i >= nf3) break;
        Rt[(i+1)*nsq_per_block] = Rt_tmp[n];
    }
}

// General FP64 path for orders without an unrolled kernel. threadIdx_x
// selects an (ij,kl) quartet and threadIdx_y splits its Hermite components.
// Lane gout_id == 0 seeds the first three levels explicitly. From level
// four onward iter_Rt_n uses precomputed indices for the runtime order.
__global__
void md_j_1dm_kernel(RysIntEnvVars envs, MDMatrix jk, MDBoundsInfo bounds,
                     float *q_cond_ij, float *q_cond_kl,
                     int threadsx, int threadsy, int tilex, int tiley,
                     int rt2_off, int efg_off)
{
    setup_context();
    DYNAMIC_SHARED_PTR(double, vj_kl_cache);
    const uint16_t *pRt2_kl_ij = Rt2_kl_ij + rt2_off;
    const int8_t *efg_phase = c_Rt2_efg_phase + efg_off;
    int *pair_ij_mapping = bounds.pair_ij_mapping;
    int *pair_kl_mapping = bounds.pair_kl_mapping;
    int bsizex = threadsx * tilex;
    int bsizey = threadsy * tiley;
    int task_ij0 = blockIdx_x * bsizex;
    int kl_block = blockIdx_y + gridDim_y * blockIdx_z;
    int task_kl0 = kl_block * bsizey;
    if (task_kl0 >= bounds.npairs_kl) return;
    if (!bounds.q_tile_ij_max && q_cond_ij[task_ij0] + q_cond_kl[task_kl0] < bounds.cutoff) {
        return;
    }
    if (pair_ij_mapping == pair_kl_mapping &&
        // Pair exchange symmetry covers this entire tile when the last
        // ij task is strictly below the first kl task in index order.
        task_ij0+bsizex <= task_kl0) {
        return;
    }

    int sq_id = threadIdx_x;
    int gout_id = threadIdx_y;
    int gout_stride = blockDim_y;
    int nsq_per_block = blockDim_x;
    //assert(nsq_per_block == threadsx * threadsy);
    int t_id = gout_id * nsq_per_block + sq_id;
    int lane_id = t_id % warpSize;
    int group_id = lane_id / threadsx;
    lane_mask_t mask = (((lane_mask_t)1 << threadsx) - 1) << group_id * threadsx;
    int tx = sq_id % threadsx;
    int ty = sq_id / threadsx;
    int threads = nsq_per_block * gout_stride;
    int yslots = gout_stride * threadsy;
    int yslot_id = gout_id * threadsy + ty;
    int order = bounds.order;
    int *pair_ij_loc = bounds.pair_ij_loc;
    int *pair_kl_loc = bounds.pair_kl_loc;
    double *dm = jk.dm;
    double *vj = jk.vj;
    int nf3ij = bounds.nf3ij;
    int nf3kl = bounds.nf3kl;

    int npairs_ij = bounds.npairs_ij;
    int npairs_kl = bounds.npairs_kl;
    // Keep kl data and sums across ij batches. The workspace starting at
    // Rp_cache holds ij data and recurrence scratch, then the ij reduction.
    double *Rq_cache = vj_kl_cache + nf3kl*bsizey;
    double *Rp_cache = Rq_cache + bsizey*5;
    double *dm_ij_cache = Rp_cache + threadsx*5 + tx;
    double *gamma_inc = Rp_cache + threadsx*(5+nf3ij) + sq_id;
    double *Rt = gamma_inc + (order+1) * nsq_per_block;
    // Each (ij,kl) component pair indexes Rt by the sum of its Cartesian
    // orders. Cache small offset tables after Rt for repeated contractions.
    // Larger tables stay in global memory. efg_phase supplies the kl sign.
    uint16_t *Rt2_address = const_cast<uint16_t*>(pRt2_kl_ij);
    if (nf3ij * nf3kl <= RT2_IDX_CACHE_SIZE) {
        int l4 = bounds.lij + bounds.lkl;
        int nf3 = (l4 + 1) * (l4 + 2) * (l4 + 3) / 6;
        Rt2_address = (uint16_t *)(Rt - sq_id + nf3 * nsq_per_block);
        for (int n = t_id; n < nf3ij * nf3kl; n += threads) {
            Rt2_address[n] = pRt2_kl_ij[n];
        }
    }
    float *qd_ij_max = bounds.qd_ij_max;
    float *qd_kl_max = bounds.qd_kl_max;

    // zero out all cache;
    for (int n = t_id; n < nf3kl*bsizey; n += threads) {
        vj_kl_cache[n] = 0;
    }
    __syncthreads();
    for (int n = t_id; n < bsizey; n += threads) {
        int task_kl = kl_block * bsizey + n;
        if (bounds.pdata_kl) {
            if (task_kl < npairs_kl) {
                for (int s = 0; s < 5; ++s) Rq_cache[n + s*bsizey] = bounds.pdata_kl[(size_t)s * npairs_kl + task_kl];
            } else {
                Rq_cache[n] = Rq_cache[n+bsizey] = Rq_cache[n+2*bsizey] = 2e5;
                Rq_cache[n+3*bsizey] = 1.;
                Rq_cache[n+4*bsizey] = 0.;
            }
        } else {
            cache_pair_data(Rq_cache+n, bsizey, envs, pair_kl_mapping, task_kl, npairs_kl);
        }
    }

    for (int batch_ij = 0; batch_ij < tilex; ++batch_ij) {
        int task_ij0 = (blockIdx_x * tilex + batch_ij) * threadsx;
        if (task_ij0 >= npairs_ij) {
            break;
        }
        __syncthreads();
        if (t_id < threadsx) {
            int task_ij = task_ij0 + t_id;
            if (bounds.pdata_ij) {
                if (task_ij < npairs_ij) {
                    for (int s = 0; s < 5; ++s) Rp_cache[t_id + s*threadsx] = bounds.pdata_ij[(size_t)s * npairs_ij + task_ij];
                } else {
                    Rp_cache[t_id] = Rp_cache[t_id+threadsx] = Rp_cache[t_id+2*threadsx] = 2e5;
                    Rp_cache[t_id+3*threadsx] = 1.;
                    Rp_cache[t_id+4*threadsx] = 0.;
                }
            } else {
                cache_pair_data(Rp_cache+t_id, threadsx, envs, pair_ij_mapping, task_ij, npairs_ij);
            }
        }
        int task_ij = task_ij0 + tx;
        if (task_ij >= npairs_ij) {
            task_ij = task_ij0;
        }
        int ij_loc0 = pair_ij_loc[0]+task_ij;
        for (int n = yslot_id; n < nf3ij; n += yslots) {
            dm_ij_cache[n*threadsx] = dm[ij_loc0+n*npairs_ij];
        }
        double vj_ij[IJ_SIZE];
#pragma unroll
        for (int n = 0; n < IJ_SIZE; ++n) {
            vj_ij[n] = 0.;
        }
        for (int batch_kl = 0; batch_kl < tiley; ++batch_kl) {
            int task_kl0 = (kl_block * tiley + batch_kl) * threadsy;
            if (task_kl0 >= npairs_kl) {
                break;
            }
            if (pair_ij_mapping == pair_kl_mapping && task_ij0+threadsx <= task_kl0) {
                break;
            }
            float qij = bounds.q_tile_ij_max ? bounds.q_tile_ij_max[blockIdx_x*tilex+batch_ij] : q_cond_ij[task_ij0];
            float qkl = bounds.q_tile_kl_max ? bounds.q_tile_kl_max[kl_block*tiley+batch_kl] : q_cond_kl[task_kl0];
            if (qd_ij_max[blockIdx_x*tilex+batch_ij] + qkl < bounds.cutoff &&
                qd_kl_max[kl_block*tiley+batch_kl] + qij < bounds.cutoff) {
                continue;
            }

            int sq_kl = ty + batch_kl * threadsy;
            int task_ij = task_ij0 + tx;
            int task_kl = task_kl0 + ty;
            double fac = PI_FAC;
            if (task_ij >= npairs_ij || task_kl >= npairs_kl) {
                fac = 0.;
            }
            if (pair_ij_mapping == pair_kl_mapping) {
                if (task_ij == task_kl) fac *= .5;
                else if (task_ij < task_kl) fac = 0.;
            }
            __syncthreads();
            int bsizey = threadsy * tiley;
            double xij = Rp_cache[tx+0*threadsx];
            double yij = Rp_cache[tx+1*threadsx];
            double zij = Rp_cache[tx+2*threadsx];
            double xkl = Rq_cache[sq_kl+0*bsizey];
            double ykl = Rq_cache[sq_kl+1*bsizey];
            double zkl = Rq_cache[sq_kl+2*bsizey];
            double xpq = xij - xkl;
            double ypq = yij - ykl;
            double zpq = zij - zkl;
            double rr = xpq*xpq + ypq*ypq + zpq*zpq;
            if (gout_id == 0) {
                double p2 = Rp_cache[tx+3*threadsx];
                double q2 = Rq_cache[sq_kl+3*bsizey];
                double p3 = Rp_cache[tx+4*threadsx];
                double q3 = Rq_cache[sq_kl+4*bsizey];
                double sqrt_theta = rsqrt(p2 + q2);
                double theta = sqrt_theta * sqrt_theta;
                fac *= (p3 * q3) * sqrt_theta;
                boys_fn(jk.boys, gamma_inc, theta, rr, jk.omega, fac, order, 0, nsq_per_block);
                Rt[0] = gamma_inc[order*nsq_per_block];
                if (order >= 1) {
                    double _Rt_0 = Rt[0];
                    Rt[1*nsq_per_block] = zpq * _Rt_0;
                    Rt[2*nsq_per_block] = ypq * _Rt_0;
                    Rt[3*nsq_per_block] = xpq * _Rt_0;
                    Rt[0] = gamma_inc[(order-1)*nsq_per_block];
                }
                if (order >= 2) {
                    double _Rt_0 = Rt[0];
                    double _Rt_1 = Rt[1*nsq_per_block];
                    double _Rt_2 = Rt[2*nsq_per_block];
                    double _Rt_3 = Rt[3*nsq_per_block];
                    Rt[1*nsq_per_block] = zpq * _Rt_0;
                    Rt[2*nsq_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3*nsq_per_block] = ypq * _Rt_0;
                    Rt[4*nsq_per_block] = ypq * _Rt_1;
                    Rt[5*nsq_per_block] = ypq * _Rt_2 + _Rt_0;
                    Rt[6*nsq_per_block] = xpq * _Rt_0;
                    Rt[7*nsq_per_block] = xpq * _Rt_1;
                    Rt[8*nsq_per_block] = xpq * _Rt_2;
                    Rt[9*nsq_per_block] = xpq * _Rt_3 + _Rt_0;
                    Rt[0] = gamma_inc[(order-2)*nsq_per_block];
                }
                if (order >= 3) {
                    double _Rt_0 = Rt[0];
                    double _Rt_1 = Rt[1*nsq_per_block];
                    double _Rt_2 = Rt[2*nsq_per_block];
                    double _Rt_3 = Rt[3*nsq_per_block];
                    double _Rt_4 = Rt[4*nsq_per_block];
                    double _Rt_5 = Rt[5*nsq_per_block];
                    double _Rt_6 = Rt[6*nsq_per_block];
                    double _Rt_7 = Rt[7*nsq_per_block];
                    double _Rt_8 = Rt[8*nsq_per_block];
                    double _Rt_9 = Rt[9*nsq_per_block];
                    Rt[1 *nsq_per_block] = zpq * _Rt_0;
                    Rt[2 *nsq_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3 *nsq_per_block] = zpq * _Rt_2 + _Rt_1 * 2;
                    Rt[4 *nsq_per_block] = ypq * _Rt_0;
                    Rt[5 *nsq_per_block] = ypq * _Rt_1;
                    Rt[6 *nsq_per_block] = ypq * _Rt_2;
                    Rt[7 *nsq_per_block] = ypq * _Rt_3 + _Rt_0;
                    Rt[8 *nsq_per_block] = ypq * _Rt_4 + _Rt_1;
                    Rt[9 *nsq_per_block] = ypq * _Rt_5 + _Rt_3 * 2;
                    Rt[10*nsq_per_block] = xpq * _Rt_0;
                    Rt[11*nsq_per_block] = xpq * _Rt_1;
                    Rt[12*nsq_per_block] = xpq * _Rt_2;
                    Rt[13*nsq_per_block] = xpq * _Rt_3;
                    Rt[14*nsq_per_block] = xpq * _Rt_4;
                    Rt[15*nsq_per_block] = xpq * _Rt_5;
                    Rt[16*nsq_per_block] = xpq * _Rt_6 + _Rt_0;
                    Rt[17*nsq_per_block] = xpq * _Rt_7 + _Rt_1;
                    Rt[18*nsq_per_block] = xpq * _Rt_8 + _Rt_3;
                    Rt[19*nsq_per_block] = xpq * _Rt_9 + _Rt_6 * 2;
                    Rt[0] = gamma_inc[(order-3)*nsq_per_block];
                }
            }
            for (int n = 4; n <= order; ++n) {
                __syncthreads();
                iter_Rt_n(Rt, xpq, ypq, zpq, n, nsq_per_block, gout_id, gout_stride);
                if (gout_id == 0) {
                    Rt[0] = gamma_inc[(order-n)*nsq_per_block];
                }
            }
            __syncthreads();

            double *vj_kl = vj_kl_cache + sq_kl;
            for (int k = gout_id; k < nf3kl+gout_id; k += gout_stride) {
                double val = 0.;
                if (k < nf3kl) {
                    int p1_ij = k * nf3ij;
                    for (int i = 0; i < nf3ij; ++i) {
                        double s = Rt[Rt2_address[p1_ij+i]*nsq_per_block];
                        val += s * dm_ij_cache[i*threadsx];
                    }
                    val *= efg_phase[k];
                }
                // reduce ij
                for (int offset = threadsx/2; offset > 0; offset /= 2) {
                    val += __shfl_down_sync(mask, val, offset);
                }
                if (tx == 0 && k < nf3kl && task_kl < npairs_kl) {
                    vj_kl[k*bsizey] += val;
                }
            }

            if (task_kl < npairs_kl) {
                int kl_loc0 = pair_kl_loc[0]+task_kl;
                for (int k = 0; k < nf3kl; ++k) {
                    double dm_kl = efg_phase[k] * dm[kl_loc0+k*npairs_kl];
                    int p1_ij = k * nf3ij;
#pragma unroll
                    for (int n = 0, i = gout_id; n < IJ_SIZE; ++n, i += gout_stride) {
                        if (i >= nf3ij) break;
                        double s = Rt[Rt2_address[p1_ij+i]*nsq_per_block];
                        vj_ij[n] += s * dm_kl;
                    }
                }
            }
        }
        {
            double *vj_cache = Rp_cache + t_id;
            int task_ij = task_ij0 + tx;
            int ij_loc0 = 0;
            if (task_ij < npairs_ij) {
                ij_loc0 = pair_ij_loc[0]+task_ij;
            }
#pragma unroll
            for (int n = 0, i = gout_id; n < IJ_SIZE; ++n, i += gout_stride) {
                if (i >= nf3ij+gout_id) break;
                __syncthreads();
                vj_cache[0] = vj_ij[n];
                for (int stride = threadsy/2; stride > 0; stride /= 2) {
                    __syncthreads();
                    if (ty < stride) {
                        vj_cache[0] += vj_cache[stride*threadsx];
                    }
                }
                __syncthreads();
                if (ty == 0 && i < nf3ij && task_ij < npairs_ij) {
                    atomicAdd(vj+ij_loc0+i*npairs_ij, vj_cache[0]);
                }
            }
        }
    }
    __syncthreads();
    {
        int xslots = threadsx * gout_stride;
        int xslot_id = t_id / threadsy;
        int ty = t_id % threadsy;
        for (int n = xslot_id; n < nf3kl * tiley; n += xslots) {
            int kl = n / tiley;
            int batch_kl = n  - kl * tiley;
            int sq_kl = ty + batch_kl * threadsy;
            int task_kl = kl_block * bsizey + sq_kl;
            if (task_kl < npairs_kl) {
                int kl_loc0 = pair_kl_loc[0]+task_kl;
                atomicAdd(vj+kl_loc0+kl*npairs_kl, vj_kl_cache[sq_kl+kl*bsizey]);
            }
        }
    }
}

__global__
void md_j_4dm_kernel(RysIntEnvVars envs, MDMatrix jk, MDBoundsInfo bounds,
                     float *q_cond_ij, float *q_cond_kl,
                     int threadsx, int threadsy, int tilex, int tiley, int dm_size,
                     int rt2_off, int efg_off)
{
    setup_context();
    DYNAMIC_SHARED_PTR(double, vj_kl_cache);
    const uint16_t *pRt2_kl_ij = Rt2_kl_ij + rt2_off;
    const int8_t *efg_phase = c_Rt2_efg_phase + efg_off;
    int *pair_ij_mapping = bounds.pair_ij_mapping;
    int *pair_kl_mapping = bounds.pair_kl_mapping;
    int bsizex = threadsx * tilex;
    int bsizey = threadsy * tiley;
    int task_ij0 = blockIdx_x * bsizex;
    int task_kl0 = blockIdx_y * bsizey;
    if (q_cond_ij[task_ij0] + q_cond_kl[task_kl0] < bounds.cutoff) {
        return;
    }
    if (pair_ij_mapping == pair_kl_mapping &&
        // Pair exchange symmetry covers this entire tile when the last
        // ij task is strictly below the first kl task in index order.
        task_ij0+bsizex <= task_kl0) {
        return;
    }

    int sq_id = threadIdx_x;
    int gout_id = threadIdx_y;
    int gout_stride = blockDim_y;
    int nsq_per_block = blockDim_x;
    //assert(nsq_per_block == threadsx * threadsy);
    int t_id = gout_id * nsq_per_block + sq_id;
    int lane_id = t_id % warpSize;
    int group_id = lane_id / threadsx;
    lane_mask_t mask = (((lane_mask_t)1 << threadsx) - 1) << group_id * threadsx;
    int tx = sq_id % threadsx;
    int ty = sq_id / threadsx;
    int threads = nsq_per_block * gout_stride;
    int yslots = gout_stride * threadsy;
    int yslot_id = gout_id * threadsy + ty;
    int li = bounds.li;
    int lj = bounds.lj;
    int lk = bounds.lk;
    int ll = bounds.ll;
    int lij = li + lj;
    int lkl = lk + ll;
    int order = lij + lkl;
    int *bas = envs.bas;
    int *pair_ij_loc = bounds.pair_ij_loc;
    int *pair_kl_loc = bounds.pair_kl_loc;
    int nbas = envs.nbas;
    double *env = envs.env;
    int nf3ij = bounds.nf3ij;
    int nf3kl = bounds.nf3kl;

    int npairs_ij = bounds.npairs_ij;
    int npairs_kl = bounds.npairs_kl;
    double *Rq_cache = vj_kl_cache + nf3kl*bsizey * DM_BLOCK;
    double *Rp_cache = Rq_cache + bsizey*4;
    double *dm_ij_cache = Rp_cache + threadsx*4 + tx;
    double *gamma_inc = Rp_cache + threadsx*4 + nf3ij * threadsx * DM_BLOCK + sq_id;
    double *Rt = gamma_inc + (order+1) * nsq_per_block;
    uint16_t *Rt2_address = const_cast<uint16_t*>(pRt2_kl_ij);
    // Skip caching at orders 0 and 1 to keep the offsets clear of the
    // multi-density reduction workspace (nthreads*n_dm doubles).
    if (order > 1 && nf3ij * nf3kl <= RT2_IDX_CACHE_SIZE) {
        int l4 = bounds.lij + bounds.lkl;
        int nf3 = (l4 + 1) * (l4 + 2) * (l4 + 3) / 6;
        Rt2_address = (uint16_t *)(Rt - sq_id + nf3 * nsq_per_block);
        for (int n = t_id; n < nf3ij * nf3kl; n += threads) {
            Rt2_address[n] = pRt2_kl_ij[n];
        }
    }
    float *qd_ij_max = bounds.qd_ij_max;
    float *qd_kl_max = bounds.qd_kl_max;

    __syncthreads();
    for (int n = t_id; n < bsizey; n += threads) {
        int task_kl = blockIdx_y * bsizey + n;
        if (task_kl < npairs_kl) {
            int pair_kl = pair_kl_mapping[task_kl];
            int ksh = pair_kl / nbas;
            int lsh = pair_kl % nbas;
            double ak = env[bas[ksh*BAS_SLOTS+PTR_EXP]];
            double al = env[bas[lsh*BAS_SLOTS+PTR_EXP]];
            double *rk = env + bas[ksh*BAS_SLOTS+PTR_BAS_COORD];
            double *rl = env + bas[lsh*BAS_SLOTS+PTR_BAS_COORD];
            double akl = ak + al;
            double xkl = (ak * rk[0] + al * rl[0]) / akl;
            double ykl = (ak * rk[1] + al * rl[1]) / akl;
            double zkl = (ak * rk[2] + al * rl[2]) / akl;
            Rq_cache[n+0*bsizey] = xkl;
            Rq_cache[n+1*bsizey] = ykl;
            Rq_cache[n+2*bsizey] = zkl;
            Rq_cache[n+3*bsizey] = akl;
        } else {
            Rq_cache[n+0*bsizey] = 1e5;
            Rq_cache[n+1*bsizey] = 1e5;
            Rq_cache[n+2*bsizey] = 1e5;
            Rq_cache[n+3*bsizey] = 1.;
        }
    }

    for (int n = t_id; n < nf3kl*bsizey*DM_BLOCK; n += threads) {
        vj_kl_cache[n] = 0;
    }

    for (int batch_ij = 0; batch_ij < tilex; ++batch_ij) {
        int task_ij0 = (blockIdx_x * tilex + batch_ij) * threadsx;
        if (task_ij0 >= npairs_ij) {
            break;
        }
        __syncthreads();
        for (int n = t_id; n < threadsx; n += threads) {
            int task_ij = task_ij0 + n;
            if (task_ij < npairs_ij) {
                int pair_ij = pair_ij_mapping[task_ij];
                int ish = pair_ij / nbas;
                int jsh = pair_ij % nbas;
                double ai = env[bas[ish*BAS_SLOTS+PTR_EXP]];
                double aj = env[bas[jsh*BAS_SLOTS+PTR_EXP]];
                double *ri = env + bas[ish*BAS_SLOTS+PTR_BAS_COORD];
                double *rj = env + bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
                double aij = ai + aj;
                double xij = (ai * ri[0] + aj * rj[0]) / aij;
                double yij = (ai * ri[1] + aj * rj[1]) / aij;
                double zij = (ai * ri[2] + aj * rj[2]) / aij;
                Rp_cache[n+0*threadsx] = xij;
                Rp_cache[n+1*threadsx] = yij;
                Rp_cache[n+2*threadsx] = zij;
                Rp_cache[n+3*threadsx] = aij;
            } else {
                Rp_cache[n+0*threadsx] = 2e5;
                Rp_cache[n+1*threadsx] = 2e5;
                Rp_cache[n+2*threadsx] = 2e5;
                Rp_cache[n+3*threadsx] = 1.;
            }
        }
        int task_ij = task_ij0 + tx;
        if (task_ij >= npairs_ij) {
            task_ij = task_ij0;
        }
        double *dm = jk.dm;
        int ij_loc0 = pair_ij_loc[0] + task_ij;
        int nf3ij_dm = nf3ij * min(jk.n_dm, DM_BLOCK);
        for (int n = yslot_id; n < nf3ij_dm; n += yslots) {
            int i_dm = n / nf3ij;
            int i = n - i_dm * nf3ij;
            dm_ij_cache[n*threadsx] = dm[i_dm*dm_size+ij_loc0+i*npairs_ij];
        }
        double vj_ij[IJ_SIZE_FOR_MULTIDM*DM_BLOCK];
#pragma unroll
        for (int n = 0; n < IJ_SIZE_FOR_MULTIDM*DM_BLOCK; ++n) {
            vj_ij[n] = 0.;
        }
        for (int batch_kl = 0; batch_kl < tiley; ++batch_kl) {
            int task_kl0 = (blockIdx_y * tiley + batch_kl) * threadsy;
            if (task_kl0 >= npairs_kl) {
                break;
            }
            int task_ij0 = (blockIdx_x * tilex + batch_ij) * threadsx;
            if (pair_ij_mapping == pair_kl_mapping && task_ij0+threadsx <= task_kl0) {
                break;
            }
            if (qd_ij_max[blockIdx_x*tilex+batch_ij] + q_cond_kl[task_kl0] < bounds.cutoff &&
                qd_kl_max[blockIdx_y*tiley+batch_kl] + q_cond_ij[task_ij0] < bounds.cutoff) {
                continue;
            }

            int sq_kl = ty + batch_kl * threadsy;
            int task_ij = task_ij0 + tx;
            int task_kl = task_kl0 + ty;
            double fac = PI_FAC;
            if (task_ij >= npairs_ij || task_kl >= npairs_kl) {
                fac = 0.;
            }
            if (pair_ij_mapping == pair_kl_mapping) {
                if (task_ij == task_kl) fac *= .5;
                else if (task_ij < task_kl) fac = 0.;
            }
            __syncthreads();
            int bsizey = threadsy * tiley;
            double xij = Rp_cache[tx+0*threadsx];
            double yij = Rp_cache[tx+1*threadsx];
            double zij = Rp_cache[tx+2*threadsx];
            double aij = Rp_cache[tx+3*threadsx];
            double xkl = Rq_cache[sq_kl+0*bsizey];
            double ykl = Rq_cache[sq_kl+1*bsizey];
            double zkl = Rq_cache[sq_kl+2*bsizey];
            double akl = Rq_cache[sq_kl+3*bsizey];
            double xpq = xij - xkl;
            double ypq = yij - ykl;
            double zpq = zij - zkl;
            double rr = xpq*xpq + ypq*ypq + zpq*zpq;
            double theta = aij * akl / (aij + akl);
            if (gout_id == 0) {
                boys_fn(jk.boys, gamma_inc, theta, rr, jk.omega, fac/(aij*akl*sqrt(aij+akl)),
                        order, 0, nsq_per_block);
                Rt[0] = gamma_inc[order*nsq_per_block];
                if (order >= 1) {
                    double _Rt_0 = Rt[0];
                    Rt[1*nsq_per_block] = zpq * _Rt_0;
                    Rt[2*nsq_per_block] = ypq * _Rt_0;
                    Rt[3*nsq_per_block] = xpq * _Rt_0;
                    Rt[0] = gamma_inc[(order-1)*nsq_per_block];
                }
                if (order >= 2) {
                    double _Rt_0 = Rt[0];
                    double _Rt_1 = Rt[1*nsq_per_block];
                    double _Rt_2 = Rt[2*nsq_per_block];
                    double _Rt_3 = Rt[3*nsq_per_block];
                    Rt[1*nsq_per_block] = zpq * _Rt_0;
                    Rt[2*nsq_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3*nsq_per_block] = ypq * _Rt_0;
                    Rt[4*nsq_per_block] = ypq * _Rt_1;
                    Rt[5*nsq_per_block] = ypq * _Rt_2 + _Rt_0;
                    Rt[6*nsq_per_block] = xpq * _Rt_0;
                    Rt[7*nsq_per_block] = xpq * _Rt_1;
                    Rt[8*nsq_per_block] = xpq * _Rt_2;
                    Rt[9*nsq_per_block] = xpq * _Rt_3 + _Rt_0;
                    Rt[0] = gamma_inc[(order-2)*nsq_per_block];
                }
                if (order >= 3) {
                    double _Rt_0 = Rt[0];
                    double _Rt_1 = Rt[1*nsq_per_block];
                    double _Rt_2 = Rt[2*nsq_per_block];
                    double _Rt_3 = Rt[3*nsq_per_block];
                    double _Rt_4 = Rt[4*nsq_per_block];
                    double _Rt_5 = Rt[5*nsq_per_block];
                    double _Rt_6 = Rt[6*nsq_per_block];
                    double _Rt_7 = Rt[7*nsq_per_block];
                    double _Rt_8 = Rt[8*nsq_per_block];
                    double _Rt_9 = Rt[9*nsq_per_block];
                    Rt[1 *nsq_per_block] = zpq * _Rt_0;
                    Rt[2 *nsq_per_block] = zpq * _Rt_1 + _Rt_0;
                    Rt[3 *nsq_per_block] = zpq * _Rt_2 + _Rt_1 * 2;
                    Rt[4 *nsq_per_block] = ypq * _Rt_0;
                    Rt[5 *nsq_per_block] = ypq * _Rt_1;
                    Rt[6 *nsq_per_block] = ypq * _Rt_2;
                    Rt[7 *nsq_per_block] = ypq * _Rt_3 + _Rt_0;
                    Rt[8 *nsq_per_block] = ypq * _Rt_4 + _Rt_1;
                    Rt[9 *nsq_per_block] = ypq * _Rt_5 + _Rt_3 * 2;
                    Rt[10*nsq_per_block] = xpq * _Rt_0;
                    Rt[11*nsq_per_block] = xpq * _Rt_1;
                    Rt[12*nsq_per_block] = xpq * _Rt_2;
                    Rt[13*nsq_per_block] = xpq * _Rt_3;
                    Rt[14*nsq_per_block] = xpq * _Rt_4;
                    Rt[15*nsq_per_block] = xpq * _Rt_5;
                    Rt[16*nsq_per_block] = xpq * _Rt_6 + _Rt_0;
                    Rt[17*nsq_per_block] = xpq * _Rt_7 + _Rt_1;
                    Rt[18*nsq_per_block] = xpq * _Rt_8 + _Rt_3;
                    Rt[19*nsq_per_block] = xpq * _Rt_9 + _Rt_6 * 2;
                    Rt[0] = gamma_inc[(order-3)*nsq_per_block];
                }
            }
            for (int n = 4; n <= order; ++n) {
                __syncthreads();
                iter_Rt_n(Rt, xpq, ypq, zpq, n, nsq_per_block, gout_id, gout_stride);
                if (gout_id == 0) {
                    Rt[0] = gamma_inc[(order-n)*nsq_per_block];
                }
            }
            __syncthreads();

            if (jk.n_dm == 1) {
                double *vj_kl = vj_kl_cache + sq_kl;
                double *dm = jk.dm;
                for (int k = gout_id; k < nf3kl+gout_id; k += gout_stride) {
                    double val = 0.;
                    if (k < nf3kl) {
                        int p1_ij = k * nf3ij;
                        for (int i = 0; i < nf3ij; ++i) {
                            double s = Rt[Rt2_address[p1_ij+i]*nsq_per_block];
                            val += s * dm_ij_cache[i*threadsx];
                        }
                        val *= efg_phase[k];
                    }
                    for (int offset = threadsx/2; offset > 0; offset /= 2) {
                        val += __shfl_down_sync(mask, val, offset);
                    }
                    if (tx == 0 && k < nf3kl && task_kl < npairs_kl) {
                        vj_kl[k*bsizey] += val;
                    }
                }
                if (task_kl < npairs_kl) {
                    int kl_loc0 = pair_kl_loc[0] + task_kl;
                    for (int k = 0; k < nf3kl; ++k) {
                        double dm_kl = efg_phase[k] * dm[kl_loc0+k*npairs_kl];
                        int p1_ij = k * nf3ij;
#pragma unroll
                        for (int n = 0, i = gout_id; n < IJ_SIZE_FOR_MULTIDM; ++n, i += gout_stride) {
                            if (i >= nf3ij) break;
                            double s = Rt[Rt2_address[p1_ij+i]*nsq_per_block];
                            vj_ij[n] += s * dm_kl;
                        }
                    }
                }
            } else if (jk.n_dm == 2) {
                double *vj_kl  = vj_kl_cache + sq_kl;
                double *vj_kl1 = vj_kl_cache + sq_kl + nf3kl * bsizey;
                double *dm = jk.dm;
                double *dm1 = dm + dm_size;
                double *dm_ij_cache1 = dm_ij_cache + nf3ij * threadsx;
                for (int k = gout_id; k < nf3kl+gout_id; k += gout_stride) {
                    double val0 = 0.;
                    double val1 = 0.;
                    if (k < nf3kl) {
                        int p1_ij = k * nf3ij;
                        for (int i = 0; i < nf3ij; ++i) {
                            double s = Rt[Rt2_address[p1_ij+i]*nsq_per_block];
                            val0 += s * dm_ij_cache [i*threadsx];
                            val1 += s * dm_ij_cache1[i*threadsx];
                        }
                        double phase = efg_phase[k];
                        val0 *= phase;
                        val1 *= phase;
                    }
                    for (int offset = threadsx/2; offset > 0; offset /= 2) {
                        val0 += __shfl_down_sync(mask, val0, offset);
                        val1 += __shfl_down_sync(mask, val1, offset);
                    }
                    if (tx == 0 && k < nf3kl && task_kl < npairs_kl) {
                        vj_kl [k*bsizey] += val0;
                        vj_kl1[k*bsizey] += val1;
                    }
                }
                if (task_kl < npairs_kl) {
                    int kl_loc0 = pair_kl_loc[0] + task_kl;
                    for (int k = 0; k < nf3kl; ++k) {
                        double phase = efg_phase[k];
                        double dm_kl  = phase * dm [kl_loc0+k*npairs_kl];
                        double dm_kl1 = phase * dm1[kl_loc0+k*npairs_kl];
                        int p1_ij = k * nf3ij;
#pragma unroll
                        for (int n = 0, i = gout_id; n < IJ_SIZE_FOR_MULTIDM; ++n, i += gout_stride) {
                            if (i >= nf3ij) break;
                            double s = Rt[Rt2_address[p1_ij+i]*nsq_per_block];
                            vj_ij[n                    ] += s * dm_kl ;
                            vj_ij[n+IJ_SIZE_FOR_MULTIDM] += s * dm_kl1;
                        }
                    }
                }
            } else {
                double *vj_kl  = vj_kl_cache + sq_kl;
                double *vj_kl1 = vj_kl_cache + sq_kl + nf3kl * bsizey;
                double *vj_kl2 = vj_kl_cache + sq_kl + nf3kl * bsizey*2;
                double *vj_kl3 = vj_kl_cache + sq_kl + nf3kl * bsizey*3;
                double *dm = jk.dm;
                double *dm1 = dm + dm_size;
                double *dm2 = dm + dm_size*2;
                double *dm3 = dm + dm_size*3;
                double *dm_ij_cache1 = dm_ij_cache + nf3ij * threadsx;
                double *dm_ij_cache2 = dm_ij_cache + nf3ij * threadsx*2;
                double *dm_ij_cache3 = dm_ij_cache + nf3ij * threadsx*3;
                if (jk.n_dm == 3) dm3 = dm2;
                for (int k = gout_id; k < nf3kl+gout_id; k += gout_stride) {
                    double val0 = 0.;
                    double val1 = 0.;
                    double val2 = 0.;
                    double val3 = 0.;
                    if (k < nf3kl) {
                        int p1_ij = k * nf3ij;
                        for (int i = 0; i < nf3ij; ++i) {
                            double s = Rt[Rt2_address[p1_ij+i]*nsq_per_block];
                            val0 += s * dm_ij_cache [i*threadsx];
                            val1 += s * dm_ij_cache1[i*threadsx];
                            val2 += s * dm_ij_cache2[i*threadsx];
                            val3 += s * dm_ij_cache3[i*threadsx];
                        }
                        double phase = efg_phase[k];
                        val0 *= phase;
                        val1 *= phase;
                        val2 *= phase;
                        val3 *= phase;
                    }
                    // reduce along ij
                    for (int offset = threadsx/2; offset > 0; offset /= 2) {
                        val0 += __shfl_down_sync(mask, val0, offset);
                        val1 += __shfl_down_sync(mask, val1, offset);
                        val2 += __shfl_down_sync(mask, val2, offset);
                        val3 += __shfl_down_sync(mask, val3, offset);
                    }
                    if (tx == 0 && k < nf3kl && task_kl < npairs_kl) {
                        vj_kl [k*bsizey] += val0;
                        vj_kl1[k*bsizey] += val1;
                        vj_kl2[k*bsizey] += val2;
                        vj_kl3[k*bsizey] += val3;
                    }
                }
                if (task_kl < npairs_kl) {
                    int kl_loc0 = pair_kl_loc[0] + task_kl;
                    for (int k = 0; k < nf3kl; ++k) {
                        double phase = efg_phase[k];
                        double dm_kl0 = phase * dm [kl_loc0+k*npairs_kl];
                        double dm_kl1 = phase * dm1[kl_loc0+k*npairs_kl];
                        double dm_kl2 = phase * dm2[kl_loc0+k*npairs_kl];
                        double dm_kl3 = phase * dm3[kl_loc0+k*npairs_kl];
                        int p1_ij = k * nf3ij;
#pragma unroll
                        for (int n = 0, i = gout_id; n < IJ_SIZE_FOR_MULTIDM; ++n, i += gout_stride) {
                            if (i >= nf3ij) break;
                            double s = Rt[Rt2_address[p1_ij+i]*nsq_per_block];
                            vj_ij[n+IJ_SIZE_FOR_MULTIDM*0] += s * dm_kl0;
                            vj_ij[n+IJ_SIZE_FOR_MULTIDM*1] += s * dm_kl1;
                            vj_ij[n+IJ_SIZE_FOR_MULTIDM*2] += s * dm_kl2;
                            vj_ij[n+IJ_SIZE_FOR_MULTIDM*3] += s * dm_kl3;
                        }
                    }
                }
            }
        }

        double *vj_cache = Rp_cache + t_id;
        double *vj = jk.vj;
        if (jk.n_dm == 1) {
            int task_ij = task_ij0 + tx;
#pragma unroll
            for (int n = 0, i = gout_id; n < IJ_SIZE_FOR_MULTIDM; ++n, i += gout_stride) {
                if (i >= nf3ij+gout_id) break;
                __syncthreads();
                vj_cache[0] = vj_ij[n];
                for (int stride = threadsy/2; stride > 0; stride /= 2) {
                    __syncthreads();
                    if (ty < stride) {
                        vj_cache[0] += vj_cache[stride*threadsx];
                    }
                }
                __syncthreads();
                if (ty == 0 && i < nf3ij && task_ij < npairs_ij) {
                    atomicAdd(vj+ij_loc0+i*npairs_ij, vj_cache[0]);
                }
            }
        } else if (jk.n_dm == 2) {
            int task_ij = task_ij0 + tx;
            double *vj_cache1 = vj_cache + threads;
#pragma unroll
            for (int n = 0, i = gout_id; n < IJ_SIZE_FOR_MULTIDM; ++n, i += gout_stride) {
                if (i >= nf3ij+gout_id) break;
                __syncthreads();
                vj_cache [0] = vj_ij[n];
                vj_cache1[0] = vj_ij[n+IJ_SIZE_FOR_MULTIDM];
                for (int stride = threadsy/2; stride > 0; stride /= 2) {
                    __syncthreads();
                    if (ty < stride) {
                        vj_cache [0] += vj_cache [stride*threadsx];
                        vj_cache1[0] += vj_cache1[stride*threadsx];
                    }
                }
                __syncthreads();
                if (ty == 0 && i < nf3ij && task_ij < npairs_ij) {
                    atomicAdd(vj        +ij_loc0+i*npairs_ij, vj_cache [0]);
                    atomicAdd(vj+dm_size+ij_loc0+i*npairs_ij, vj_cache1[0]);
                }
            }
        } else {
            int task_ij = task_ij0 + tx;
#pragma unroll
            for (int n = 0, i = gout_id; n < IJ_SIZE_FOR_MULTIDM; ++n, i += gout_stride) {
                if (i >= nf3ij+gout_id) break;
                __syncthreads();
                for (int m = 0; m < DM_BLOCK; ++m) {
                    vj_cache[threads*m] = vj_ij[n+IJ_SIZE_FOR_MULTIDM*m];
                }
                for (int stride = threadsy/2; stride > 0; stride /= 2) {
                    __syncthreads();
                    if (ty < stride) {
                        for (int m = 0; m < DM_BLOCK; ++m) {
                            vj_cache[threads*m] += vj_cache[threads*m + stride*threadsx];
                        }
                    }
                }
                __syncthreads();
                if (ty == 0 && i < nf3ij && task_ij < npairs_ij) {
                    for (int m = 0; m < min(jk.n_dm, DM_BLOCK); ++m) {
                        atomicAdd(vj+dm_size*m+ij_loc0+i*npairs_ij, vj_cache[threads*m]);
                    }
                }
            }
        }
    }
    __syncthreads();
    {
        double *vj = jk.vj;
        double *vj1 = vj + dm_size;
        double *vj2 = vj + dm_size*2;
        double *vj3 = vj + dm_size*3;
        double *vj_kl_cache1 = vj_kl_cache + nf3kl * bsizey;
        double *vj_kl_cache2 = vj_kl_cache + nf3kl * bsizey*2;
        double *vj_kl_cache3 = vj_kl_cache + nf3kl * bsizey*3;
        int xslots = threadsx * gout_stride;
        int xslot_id = t_id / threadsy;
        int ty = t_id % threadsy;
        for (int n = xslot_id; n < nf3kl * tiley; n += xslots) {
            int kl = n / tiley;
            int batch_kl = n - kl * tiley;
            int sq_kl = ty + batch_kl * threadsy;
            int task_kl = blockIdx_y * bsizey + sq_kl;
            if (task_kl < npairs_kl) {
                int kl_loc0 = pair_kl_loc[0] + task_kl;
                switch (jk.n_dm) {
                case 1:
                    atomicAdd(vj+kl_loc0+kl*npairs_kl, vj_kl_cache[sq_kl+kl*bsizey]);
                    break;
                case 2:
                    atomicAdd(vj +kl_loc0+kl*npairs_kl, vj_kl_cache [sq_kl+kl*bsizey]);
                    atomicAdd(vj1+kl_loc0+kl*npairs_kl, vj_kl_cache1[sq_kl+kl*bsizey]);
                    break;
                case 3:
                    atomicAdd(vj +kl_loc0+kl*npairs_kl, vj_kl_cache [sq_kl+kl*bsizey]);
                    atomicAdd(vj1+kl_loc0+kl*npairs_kl, vj_kl_cache1[sq_kl+kl*bsizey]);
                    atomicAdd(vj2+kl_loc0+kl*npairs_kl, vj_kl_cache2[sq_kl+kl*bsizey]);
                    break;
                default:
                    atomicAdd(vj +kl_loc0+kl*npairs_kl, vj_kl_cache [sq_kl+kl*bsizey]);
                    atomicAdd(vj1+kl_loc0+kl*npairs_kl, vj_kl_cache1[sq_kl+kl*bsizey]);
                    atomicAdd(vj2+kl_loc0+kl*npairs_kl, vj_kl_cache2[sq_kl+kl*bsizey]);
                    atomicAdd(vj3+kl_loc0+kl*npairs_kl, vj_kl_cache3[sq_kl+kl*bsizey]);
                }
            }
        }
    }
}

int md_j_unrolled(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                  const float *wi = nullptr, const float *wk = nullptr,
                  const double *gi = nullptr, const double *gk = nullptr);
int md_j_mixed_unrolled(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                  const float *dm32, const float *wi, const float *wk,
                  const double *gi, const double *gk);
int md_j_mixed_unrolled_ex(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl,
                  cudaStream_t stream_f64, cudaStream_t stream_f32,
                  const float *dm32, const float *wi, const float *wk,
                  const double *gi, const double *gk);
int md_j_4dm_unrolled(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, double omega, int dm_size, cudaStream_t stream);

// Match _make_tile_max_hierarchy in scf/j_engine.py, including -700 padding.
// Compute maxima of the density-weighted Schwarz bounds in log space for
// tiles of 1, 2, 4, 8, 16 and 32 shell pairs. J kernels combine each maximum
// with the opposite tile's Schwarz bound to screen both contraction directions.
//
// pair_groups[blockIdx_y] describes one (li, lj) shell-pair group.
// Its count pairs start at pair0 in the flattened pair list, and qd0 is
// the start of its hierarchy in out. Gather pairs using the sort index
// and apply opposite log shifts to q_cond and dm_cond in the same pass.
__global__ static
void qd_tile_max_hierarchy_kernel(float *out, const uint32_t *pairs, const float *q_cond,
                                  const float *dm_cond, int total, const MDPairGroup *pair_groups,
                                  const int64_t *index, uint32_t *sorted, float *scaled, const float *max_dm)
{
    setup_context();
    int i = global_x;
    const MDPairGroup &group = pair_groups[blockIdx_y];
    int npairs = group.count;
    out += group.qd0;
    int aligned = (npairs + 31) & ~31;
    if (i >= aligned) return;
    float v = -700.f;
    if (i < npairs) {
        int p = group.pair0+i;
        float shift = .5f * *max_dm;
        // Reverse the stable sort, including the original tie order.
        uint32_t pair = pairs[index[total-1-p]];
        sorted[p] = pair;
        scaled[p] = q_cond[p] + shift;
        v = q_cond[p] + (dm_cond[pair] - shift);
    }
    out[i] = v;
    // Each 32-pair group may be the final half of a wider wavefront.
    lane_mask_t mask = (lane_mask_t)0xffffffffU << (threadIdx_x % WARP_SIZE / 32 * 32);
#pragma unroll
    for (int width = 1; width < 32; width *= 2) {
        v = fmaxf(v, __shfl_down_sync(mask, v, width, 32));
        out += aligned / width;
        if (i % (2*width) == 0) {
            out[i / (2*width)] = v;
        }
    }
}

extern "C" {

int MD_j_make_and_sort_qd_max_hierarchy(
        float *out, const uint32_t *pairs, const float *q_cond, const float *dm_cond,
        const MDPairGroup *pair_groups, int n_pair_groups, int max_pairs, int total,
        cudaStream_t stream, const int64_t *index, uint32_t *sorted, float *scaled,
        const float *max_dm)
{
    auto blocks = make_grid((max_pairs + 255)/256, n_pair_groups);
    auto threads = make_block(256);
    LAUNCH_KERNEL(qd_tile_max_hierarchy_kernel, blocks, threads, 0, stream,
                  out, pairs, q_cond, dm_cond, total, pair_groups, index, sorted, scaled, max_dm);
    return cudaGetLastError() != cudaSuccess;
}

int MD_build_j_mixed(double *vj, double *dm, int n_dm, int dm_size,
                RysIntEnvVars *envs, int *scheme, int *shls_slice,
                int npairs_ij, int npairs_kl,
                int *pair_ij_mapping, int *pair_kl_mapping,
                int *pair_ij_loc, int *pair_kl_loc,
                float *qd_ij_max, float *qd_kl_max,
                float *q_cond_ij, float *q_cond_kl, float cutoff,
                int *atm, int natm, int *bas, int nbas, double *env,
                const BoysTaylor *boys, cudaStream_t stream,
                const float *dm32, const float *wi, const float *wk,
                const double *gi, const double *gk)
{
    int ish0 = shls_slice[0];
    int jsh0 = shls_slice[2];
    int ksh0 = shls_slice[4];
    int lsh0 = shls_slice[6];
    int li = bas[ANG_OF + ish0*BAS_SLOTS];
    int lj = bas[ANG_OF + jsh0*BAS_SLOTS];
    int lk = bas[ANG_OF + ksh0*BAS_SLOTS];
    int ll = bas[ANG_OF + lsh0*BAS_SLOTS];
    int lij = li + lj;
    int lkl = lk + ll;
    int order = lij + lkl;
    int nf3ij = (lij+1)*(lij+2)*(lij+3)/6;
    int nf3kl = (lkl+1)*(lkl+2)*(lkl+3)/6;
    int nf3ijkl = (order+1)*(order+2)*(order+3)/6;
    // MD_J_TILE_THREADS x MD_J_TILE_THREADS threads are applied to all
    // unrolled code. The tile width matches the `dim3 threads(16,16)`
    // launch geometry in unrolled_md_j*.cu and is defined in md_j.cuh.
    float *tile16_qd_ij_max = qd_ij_max + qd_offset_for_threads(npairs_ij, MD_J_TILE_THREADS);
    float *tile16_qd_kl_max = qd_kl_max + qd_offset_for_threads(npairs_kl, MD_J_TILE_THREADS);
    MDBoundsInfo bounds = {li, lj, lk, ll, lij, lkl, order, nf3ij, nf3kl, nf3ijkl,
        npairs_ij, npairs_kl, pair_ij_mapping, pair_kl_mapping,
        pair_ij_loc, pair_kl_loc, tile16_qd_ij_max, tile16_qd_kl_max,
        NULL, cutoff, NULL, NULL, NULL, NULL};

    double omega = env[PTR_RANGE_OMEGA];
    MDMatrix jk = {vj, dm, n_dm, omega, boys};

    int threads_ij = scheme[0];
    int threads_kl = scheme[1];
    int gout_stride = scheme[2];
    int tilex = scheme[3];
    int tiley = scheme[4];
    int buflen = scheme[5];
    int bsizex = threads_ij * tilex;
    int bsizey = threads_kl * tiley;
    int nsq_per_block = threads_ij * threads_kl;
    int blocks_ij = (npairs_ij + bsizex - 1) / bsizex;
    int blocks_kl = (npairs_kl + bsizey - 1) / bsizey;
    auto threads = make_block(nsq_per_block, gout_stride);
    auto blocks = n_dm == 1 ? md_j_grid(blocks_ij, blocks_kl)
                            : make_grid(blocks_ij, blocks_kl);
    // Table pointers cannot be formed on the host (device-only addresses),
    // so the host passes offsets and each kernel derives its own pointers.
    const int rt2_off = offset_for_Rt2_idx(lij, lkl);
    const int efg_off = offset_for_Rt2_idx(0, lkl);
    // Try the unrolled kernel first. A single density with precision bounds
    // (wi) and full Coulomb interaction selects mixed precision. Unlisted
    // orders fall back to general FP64 with screening maxima at the kernel's
    // tile width. Multiple densities share each quartet in groups of up to four.
    if (n_dm == 1) {
        int launched;
        if (wi && omega == 0) {
            launched = md_j_mixed_unrolled(envs, &jk, &bounds, q_cond_ij, q_cond_kl,
                                           stream, dm32, wi, wk, gi, gk);
        } else {
            launched = md_j_unrolled(envs, &jk, &bounds, q_cond_ij, q_cond_kl, stream);
        }
        if (!launched) {
            cudaFuncSetAttribute(md_j_1dm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, buflen);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "Failed to set CUDA shm size %d: %s\n", buflen,
                        cudaGetErrorString(err));
                return 1;
            }
            bounds.qd_ij_max = qd_ij_max + qd_offset_for_threads(npairs_ij, threads_ij);
            bounds.qd_kl_max = qd_kl_max + qd_offset_for_threads(npairs_kl, threads_kl);
            LAUNCH_KERNEL( md_j_1dm_kernel, blocks, threads, buflen, stream,
                                *envs, jk, bounds, q_cond_ij, q_cond_kl,
                                threads_ij, threads_kl, tilex, tiley,
                                rt2_off, efg_off);
        }
    } else {
        if (!md_j_4dm_unrolled(envs, &jk, &bounds, q_cond_ij, q_cond_kl, omega, dm_size, stream)) {
            cudaFuncSetAttribute(md_j_4dm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, buflen);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "Failed to set CUDA shm size %d: %s\n", buflen,
                        cudaGetErrorString(err));
                return 1;
            }
            bounds.qd_ij_max = qd_ij_max + qd_offset_for_threads(npairs_ij, threads_ij);
            bounds.qd_kl_max = qd_kl_max + qd_offset_for_threads(npairs_kl, threads_kl);
            for (int dm_offset = 0; dm_offset < n_dm; dm_offset+=4) {
                jk.vj = vj + dm_offset * dm_size;
                jk.dm = dm + dm_offset * dm_size;
                jk.n_dm = n_dm - dm_offset;
                LAUNCH_KERNEL( md_j_4dm_kernel, blocks, threads, buflen, stream,
                                    *envs, jk, bounds, q_cond_ij, q_cond_kl,
                                    threads_ij, threads_kl, tilex, tiley, dm_size,
                                    rt2_off, efg_off);
            }
        }
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in MD_build_j: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int MD_build_j(double *vj, double *dm, int n_dm, int dm_size,
                RysIntEnvVars *envs, int *scheme, int *shls_slice,
                int npairs_ij, int npairs_kl,
                int *pair_ij_mapping, int *pair_kl_mapping,
                int *pair_ij_loc, int *pair_kl_loc,
                float *qd_ij_max, float *qd_kl_max,
                float *q_cond_ij, float *q_cond_kl, float cutoff,
                int *atm, int natm, int *bas, int nbas, double *env, const BoysTaylor *boys, cudaStream_t stream)
{
    return MD_build_j_mixed(vj, dm, n_dm, dm_size, envs, scheme, shls_slice,
                            npairs_ij, npairs_kl, pair_ij_mapping, pair_kl_mapping,
                            pair_ij_loc, pair_kl_loc, qd_ij_max, qd_kl_max, q_cond_ij,
                            q_cond_kl, cutoff, atm, natm, bas, nbas, env, boys, stream,
                            NULL, NULL, NULL, NULL, NULL);
}

static int md_build_j_compact_impl(double *vj, double *dm, int dm_size,
                RysIntEnvVars *envs, int *scheme, int lij, int lkl,
                int npairs_ij, int npairs_kl,
                int *pair_ij_mapping, int *pair_kl_mapping,
                int *pair_ij_loc, int *pair_kl_loc,
                float *qd_ij_hier, float *qd_kl_hier,
                float *q_ij_hier, float *q_kl_hier,
                const double *pdata_ij, const double *pdata_kl,
                float cutoff, const BoysTaylor *boys,
                cudaStream_t stream_f64, cudaStream_t stream_f32,
                const float *dm32, const float *wi, const float *wk)
{
    int order = lij + lkl;
    int nf3ij = (lij+1)*(lij+2)*(lij+3)/6;
    int nf3kl = (lkl+1)*(lkl+2)*(lkl+3)/6;
    int nf3ijkl = (order+1)*(order+2)*(order+3)/6;
    int off16_ij = qd_offset_for_threads(npairs_ij, MD_J_TILE_THREADS);
    int off16_kl = qd_offset_for_threads(npairs_kl, MD_J_TILE_THREADS);
    MDBoundsInfo bounds = {lij, 0, lkl, 0, lij, lkl, order, nf3ij, nf3kl, nf3ijkl,
        npairs_ij, npairs_kl, pair_ij_mapping, pair_kl_mapping,
        pair_ij_loc, pair_kl_loc, qd_ij_hier + off16_ij, qd_kl_hier + off16_kl,
        NULL, cutoff, q_ij_hier + off16_ij, q_kl_hier + off16_kl, pdata_ij, pdata_kl};

    cudaStream_t stream = stream_f64;
    MDMatrix jk = {vj, dm, 1, 0.0, boys};
    int launched;
    if (wi) {
        launched = md_j_mixed_unrolled_ex(envs, &jk, &bounds, q_ij_hier, q_kl_hier,
                                          stream_f64, stream_f32, dm32, wi, wk, NULL, NULL);
    } else {
        launched = md_j_unrolled(envs, &jk, &bounds, q_ij_hier, q_kl_hier, stream_f64);
    }
    if (!launched) {
        int threads_ij = scheme[0];
        int threads_kl = scheme[1];
        int gout_stride = scheme[2];
        int tilex = scheme[3];
        int tiley = scheme[4];
        int buflen = scheme[5];
        int bsizex = threads_ij * tilex;
        int bsizey = threads_kl * tiley;
        int nsq_per_block = threads_ij * threads_kl;
        int blocks_ij = (npairs_ij + bsizex - 1) / bsizex;
        int blocks_kl = (npairs_kl + bsizey - 1) / bsizey;
        auto threads = make_block(nsq_per_block, gout_stride);
        auto blocks = md_j_grid(blocks_ij, blocks_kl);
        const int rt2_off = offset_for_Rt2_idx(lij, lkl);
        const int efg_off = offset_for_Rt2_idx(0, lkl);
        cudaFuncSetAttribute(md_j_1dm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, buflen);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "Failed to set CUDA shm size %d: %s\n", buflen, cudaGetErrorString(err));
            return 1;
        }
        int off_ij = qd_offset_for_threads(npairs_ij, threads_ij);
        int off_kl = qd_offset_for_threads(npairs_kl, threads_kl);
        bounds.qd_ij_max = qd_ij_hier + off_ij;
        bounds.qd_kl_max = qd_kl_hier + off_kl;
        bounds.q_tile_ij_max = q_ij_hier + off_ij;
        bounds.q_tile_kl_max = q_kl_hier + off_kl;
        LAUNCH_KERNEL(md_j_1dm_kernel, blocks, threads, buflen, stream,
                      *envs, jk, bounds, q_ij_hier, q_kl_hier,
                      threads_ij, threads_kl, tilex, tiley,
                      rt2_off, efg_off);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in MD_build_j_compact: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int MD_build_j_compact(double *vj, double *dm, int dm_size,
                RysIntEnvVars *envs, int *scheme, int lij, int lkl,
                int npairs_ij, int npairs_kl,
                int *pair_ij_mapping, int *pair_kl_mapping,
                int *pair_ij_loc, int *pair_kl_loc,
                float *qd_ij_hier, float *qd_kl_hier,
                float *q_ij_hier, float *q_kl_hier,
                const double *pdata_ij, const double *pdata_kl,
                float cutoff, const BoysTaylor *boys, cudaStream_t stream,
                const float *dm32, const float *wi, const float *wk)
{
    return md_build_j_compact_impl(vj, dm, dm_size, envs, scheme, lij, lkl,
        npairs_ij, npairs_kl, pair_ij_mapping, pair_kl_mapping,
        pair_ij_loc, pair_kl_loc, qd_ij_hier, qd_kl_hier, q_ij_hier, q_kl_hier,
        pdata_ij, pdata_kl, cutoff, boys, stream, stream, dm32, wi, wk);
}

namespace {
struct MD1DMStreamPool {
    static constexpr int NSTREAMS = 4;
    cudaStream_t streams[NSTREAMS] = {};
    cudaEvent_t start_ev = nullptr;
    cudaEvent_t done_ev[NSTREAMS] = {};
    int dev = -1;

    bool ensure() {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
        if (dev == cur_dev && streams[0] != nullptr) return true;
        if (streams[0] != nullptr) {
            for (int i = 0; i < NSTREAMS; ++i) {
                if (streams[i]) cudaStreamDestroy(streams[i]);
                if (done_ev[i]) cudaEventDestroy(done_ev[i]);
                streams[i] = nullptr;
                done_ev[i] = nullptr;
            }
            if (start_ev) { cudaEventDestroy(start_ev); start_ev = nullptr; }
        }
        dev = cur_dev;
        if (cudaEventCreateWithFlags(&start_ev, cudaEventDisableTiming) != cudaSuccess) return false;
        for (int i = 0; i < NSTREAMS; ++i) {
            if (cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&done_ev[i], cudaEventDisableTiming) != cudaSuccess) return false;
        }
        return true;
    }
};

static MD1DMStreamPool g_md_1dm_pools[16];
} // namespace

// Batch launcher for compacted 1-DM J tasks with 4-stream concurrent dispatch
// (caller sorts tasks in LPT descending-work order).
int MD_build_j_compact_batch(
    double *vj, double *dm, int dm_size,
    RysIntEnvVars *envs,
    int ntasks,
    const int *task_lij, const int *task_lkl,
    const int *task_m_ij, const int *task_m_kl,
    const int *task_p_ij, const int *task_p_kl,
    const int *task_h_ij, const int *task_h_kl,
    const int *task_t_ij, const int *task_t_kl,
    const int *task_schemes, // 6 ints per task
    const int *task_use_mixed,
    int *out_pairs, int *out_loc,
    float *out_qd_hier, float *out_q_hier,
    const double *out_pdata,
    float cutoff, const BoysTaylor *boys, cudaStream_t stream,
    const float *dm32, const float *precision_bounds)
{
    if (ntasks <= 0) return 0;
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    bool any_mixed = false;
    for (int t = 0; t < ntasks; ++t) if (task_use_mixed[t]) { any_mixed = true; break; }
    bool use_pool = (any_mixed && ntasks > 1 && cur_dev >= 0 && cur_dev < 16 && g_md_1dm_pools[cur_dev].ensure());
    MD1DMStreamPool *pool = use_pool ? &g_md_1dm_pools[cur_dev] : nullptr;
    int active_streams = 0;
    if (pool) {
        active_streams = ntasks < MD1DMStreamPool::NSTREAMS ? ntasks : MD1DMStreamPool::NSTREAMS;
        cudaEventRecord(pool->start_ev, stream);
        for (int s = 0; s < active_streams; ++s) {
            cudaStreamWaitEvent(pool->streams[s], pool->start_ev, 0);
        }
    }

    int err = 0;
    int rr = 0;
    if (pool) active_streams = MD1DMStreamPool::NSTREAMS;
    if (pool) {
        for (int s = 0; s < active_streams; ++s) {
            cudaStreamWaitEvent(pool->streams[s], pool->start_ev, 0);
        }
    }
    for (int t = 0; t < ntasks; ++t) {
        int lij = task_lij[t];
        int lkl = task_lkl[t];
        int m_ij = task_m_ij[t];
        int m_kl = task_m_kl[t];
        int p_ij = task_p_ij[t];
        int p_kl = task_p_kl[t];
        int h_ij = task_h_ij[t];
        int h_kl = task_h_kl[t];
        int use_m = task_use_mixed[t];
        cudaStream_t st64 = pool ? pool->streams[(rr++) % active_streams] : stream;
        cudaStream_t st32 = (pool && use_m) ? pool->streams[(rr++) % active_streams] : st64;
        const float *wi = (use_m && precision_bounds) ? (precision_bounds + (size_t)task_t_ij[t] * 3) : NULL;
        const float *wk = (use_m && precision_bounds) ? (precision_bounds + (size_t)task_t_kl[t] * 3) : NULL;
        const float *d32 = (use_m && dm32) ? dm32 : NULL;
        int scheme[6];
        for (int k = 0; k < 6; ++k) scheme[k] = task_schemes[t * 6 + k];
        err = md_build_j_compact_impl(
            vj, dm, dm_size, envs, scheme, lij, lkl, m_ij, m_kl,
            out_pairs + p_ij, out_pairs + p_kl,
            out_loc + p_ij, out_loc + p_kl,
            out_qd_hier + h_ij, out_qd_hier + h_kl,
            out_q_hier + h_ij, out_q_hier + h_kl,
            out_pdata + (size_t)p_ij * 5, out_pdata + (size_t)p_kl * 5,
            cutoff, boys, st64, st32, d32, wi, wk);
        if (err) break;
    }

    if (pool) {
        for (int s = 0; s < active_streams; ++s) {
            cudaEventRecord(pool->done_ev[s], pool->streams[s]);
            cudaStreamWaitEvent(stream, pool->done_ev[s], 0);
        }
    }
    if (!err && cudaGetLastError() != cudaSuccess) err = 1;
    return err;
}

}
