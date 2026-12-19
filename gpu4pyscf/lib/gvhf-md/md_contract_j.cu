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
    if (q_cond_ij[task_ij0] + q_cond_kl[task_kl0] < bounds.cutoff) {
        return;
    }
    if (pair_ij_mapping == pair_kl_mapping &&
        // when ij pattern and kl pattern are identical, the 8-fold permutation
        // symmetry can be utilized. Tiles on in the upper triangular part can
        // be skipped. If the last ij task (task_ij0+bsizex-1) is greater than
        // the first kl task (task_kl0), tile is completely inside the triu part.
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
    double *Rq_cache = vj_kl_cache + nf3kl*bsizey;
    double *Rp_cache = Rq_cache + bsizey*5;
    double *dm_ij_cache = Rp_cache + threadsx*5 + tx;
    double *gamma_inc = Rp_cache + threadsx*(5+nf3ij) + sq_id;
    double *Rt = gamma_inc + (order+1) * nsq_per_block;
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
        cache_pair_data(Rq_cache+n, bsizey, envs, pair_kl_mapping, task_kl, npairs_kl);
    }

    for (int batch_ij = 0; batch_ij < tilex; ++batch_ij) {
        int task_ij0 = (blockIdx_x * tilex + batch_ij) * threadsx;
        if (task_ij0 >= npairs_ij) {
            break;
        }
        __syncthreads();
        if (t_id < threadsx) {
            int task_ij = task_ij0 + t_id;
            cache_pair_data(Rp_cache+t_id, threadsx, envs, pair_ij_mapping, task_ij, npairs_ij);
        }
        int task_ij = task_ij0 + tx;
        if (task_ij >= npairs_ij) {
            task_ij = task_ij0;
        }
        int ij_loc0 = pair_ij_loc[task_ij];
        for (int n = yslot_id; n < nf3ij; n += yslots) {
            dm_ij_cache[n*threadsx] = dm[ij_loc0+n];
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
            if (qd_ij_max[blockIdx_x*tilex+batch_ij] + q_cond_kl[task_kl0] < bounds.cutoff &&
                qd_kl_max[kl_block*tiley+batch_kl] + q_cond_ij[task_ij0] < bounds.cutoff) {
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
                int kl_loc0 = pair_kl_loc[task_kl];
                for (int k = 0; k < nf3kl; ++k) {
                    double dm_kl = efg_phase[k] * dm[kl_loc0+k];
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
                ij_loc0 = pair_ij_loc[task_ij];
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
                    atomicAdd(vj+ij_loc0+i, vj_cache[0]);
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
                int kl_loc0 = pair_kl_loc[task_kl];
                atomicAdd(vj+kl_loc0+kl, vj_kl_cache[sq_kl+kl*bsizey]);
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
        // when ij pattern and kl pattern are identical, the 8-fold permutation
        // symmetry can be utilized. Tiles on in the upper triangular part can
        // be skipped. If the last ij task (task_ij0+bsizex-1) is greater than
        // the first kl task (task_kl0), tile is completely inside the triu part.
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
    // vj_cache requires a size of nthreads*n_dm. order=0 (corresponding to
    // (ss|ss)) is skipped because the addresses of vj_cache and Rt2_address
    // overlap.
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
        int ij_loc0 = pair_ij_loc[task_ij];
        int nf3ij_dm = nf3ij * min(jk.n_dm, DM_BLOCK);
        for (int n = yslot_id; n < nf3ij_dm; n += yslots) {
            int i_dm = n / nf3ij;
            int i = n - i_dm * nf3ij;
            dm_ij_cache[n*threadsx] = dm[i_dm*dm_size+ij_loc0+i];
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
                    int kl_loc0 = pair_kl_loc[task_kl];
                    for (int k = 0; k < nf3kl; ++k) {
                        double dm_kl = efg_phase[k] * dm[kl_loc0+k];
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
                    int kl_loc0 = pair_kl_loc[task_kl];
                    for (int k = 0; k < nf3kl; ++k) {
                        double phase = efg_phase[k];
                        double dm_kl  = phase * dm [kl_loc0+k];
                        double dm_kl1 = phase * dm1[kl_loc0+k];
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
                    int kl_loc0 = pair_kl_loc[task_kl];
                    for (int k = 0; k < nf3kl; ++k) {
                        double phase = efg_phase[k];
                        double dm_kl0 = phase * dm [kl_loc0+k];
                        double dm_kl1 = phase * dm1[kl_loc0+k];
                        double dm_kl2 = phase * dm2[kl_loc0+k];
                        double dm_kl3 = phase * dm3[kl_loc0+k];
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
                    atomicAdd(vj+ij_loc0+i, vj_cache[0]);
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
                    atomicAdd(vj        +ij_loc0+i, vj_cache [0]);
                    atomicAdd(vj+dm_size+ij_loc0+i, vj_cache1[0]);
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
                        atomicAdd(vj+dm_size*m+ij_loc0+i, vj_cache[threads*m]);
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
                int kl_loc0 = pair_kl_loc[task_kl];
                switch (jk.n_dm) {
                case 1:
                    atomicAdd(vj+kl_loc0+kl, vj_kl_cache[sq_kl+kl*bsizey]);
                    break;
                case 2:
                    atomicAdd(vj +kl_loc0+kl, vj_kl_cache [sq_kl+kl*bsizey]);
                    atomicAdd(vj1+kl_loc0+kl, vj_kl_cache1[sq_kl+kl*bsizey]);
                    break;
                case 3:
                    atomicAdd(vj +kl_loc0+kl, vj_kl_cache [sq_kl+kl*bsizey]);
                    atomicAdd(vj1+kl_loc0+kl, vj_kl_cache1[sq_kl+kl*bsizey]);
                    atomicAdd(vj2+kl_loc0+kl, vj_kl_cache2[sq_kl+kl*bsizey]);
                    break;
                default:
                    atomicAdd(vj +kl_loc0+kl, vj_kl_cache [sq_kl+kl*bsizey]);
                    atomicAdd(vj1+kl_loc0+kl, vj_kl_cache1[sq_kl+kl*bsizey]);
                    atomicAdd(vj2+kl_loc0+kl, vj_kl_cache2[sq_kl+kl*bsizey]);
                    atomicAdd(vj3+kl_loc0+kl, vj_kl_cache3[sq_kl+kl*bsizey]);
                }
            }
        }
    }
}

int md_j_unrolled(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, double omega, cudaStream_t stream,
                  const float *dm32, const float *wi, const float *wk,
                  const double *gi, const double *gk);
int md_j_4dm_unrolled(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, double omega, int dm_size, cudaStream_t stream);

// Build the same hierarchy as qd_offset_for_threads in one warp per 32 pairs.
__global__ static
void md_qd_max_kernel(float *out, const uint32_t *pairs, const float *q_cond,
                      const float *dm_cond, int npairs, const MDPairGroup *groups,
                      const int64_t *index, uint32_t *sorted, float *scaled, const float *max_dm)
{
    setup_context();
    int i = global_x;
    int total = npairs;
    int base = 0;
    if (groups) {
        const MDPairGroup &group = groups[blockIdx_y];
        base = group.pair0;
        out += group.qd0;
        npairs = group.count;
    }
    int aligned = (npairs + 31) & ~31;
    if (i >= aligned) return;
    float v = -700.f;
    if (i < npairs) {
        if (groups) {
            int p = base+i;
            float shift = .5f * *max_dm;
            // Reverse the stable sort, including the original tie order.
            uint32_t pair = pairs[index[total-1-p]];
            sorted[p] = pair;
            scaled[p] = q_cond[p] + shift;
            v = q_cond[p] + (dm_cond[pair] - shift);
        } else {
            v = q_cond[i] + dm_cond[pairs[i]];
        }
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

#if defined(__CUDACC__) && !defined(__HIPCC__)
template<int N>
__device__ static inline double warp_prefix(double x, int lane)
{
#pragma unroll
    for (int offset = 1; offset < N; offset *= 2) {
        double prev = __shfl_up_sync(0xffffffffu, x, offset);
        if (lane >= offset) x += prev;
    }
    return x;
}

// Use one ordering for both paths. Block zero accumulates the FP32
// charge and block one the paired charge. Round only the final estimates.
__global__ static void md_j_prefix(float *out, const double *weights,
                                   const int64_t *rank, int count)
{
    setup_context();
    // Shares are in units of 0.4*j_tol after AO reconstruction.
    // Allocate 70% of j_tol to two words and 10% to one
    // before transferring any unused two-word allowance.
    constexpr double paired = 1.75;
    constexpr int nwarps = 256 / WARP_SIZE;
    __shared__ double totals[nwarps];
    int lane = threadIdx_x % WARP_SIZE;
    int warp = threadIdx_x / WARP_SIZE;
    int channel = blockIdx_x + 1;
    double base = 0.;
    for (int start = 0; start < count; start += 256) {
        int i = start + threadIdx_x;
        int k = i < count ? 3*rank[i] : 0;
        double x = i < count ? weights[k+channel] : 0.;
        x = warp_prefix<WARP_SIZE>(x, lane);
        if (lane == WARP_SIZE-1) totals[warp] = x;
        __syncthreads();
        // Each warp scans the eight totals to avoid another block barrier.
        double sums = warp_prefix<nwarps>(lane < nwarps ? totals[lane] : 0., lane);
        if (warp > 0) x += __shfl_sync(0xffffffffu, sums, warp-1);
        double total = __shfl_sync(0xffffffffu, sums, nwarps-1);
        if (i < count) {
            double prefix = base + x;
            out[k+channel] = channel == 1 ? prefix : prefix * ((2. - paired) / paired);
        }
        base += total;
        __syncthreads();
    }
    if (channel == 2) {
        // 1.4375 is the largest paired target factor in md_j_unrolled_kernel.
        // Limit the paired allowance by the cost of all sources.
        // Where this reduces it, every paired test already passes.
        // Otherwise the paired prefix scale cancels the target
        // scale, leaving exactly the chosen share for each band.
        for (int i = threadIdx_x; i < count; i += 256) {
            double target = weights[3*i];
            double used = fmin(paired, target * base * (1.4375 / 0x1p20));
            out[3*i] = target / (2. - used);
        }
    }
}

#endif

extern "C" {
#if defined(__CUDACC__) && !defined(__HIPCC__)
int MD_j_prefix(float *out, const double *weights, const int64_t *rank,
                int count, cudaStream_t stream)
{
    auto blocks = make_grid(2);
    auto threads = make_block(256);
    LAUNCH_KERNEL(md_j_prefix, blocks, threads, 0, stream, out, weights, rank, count);
    return cudaGetLastError() != cudaSuccess;
}
#endif

int MD_qd_max(float *out, const uint32_t *pairs, const float *q_cond,
              const float *dm_cond, int npairs, cudaStream_t stream)
{
    auto blocks = make_grid((npairs + 255)/256);
    auto threads = make_block(256);
    LAUNCH_KERNEL(md_qd_max_kernel, blocks, threads, 0, stream,
                  out, pairs, q_cond, dm_cond, npairs, nullptr, nullptr, nullptr, nullptr, nullptr);
    return cudaGetLastError() != cudaSuccess;
}

int MD_batch_qd_max(float *out, const uint32_t *pairs, const float *q_cond,
                    const float *dm_cond, const MDPairGroup *groups, int n_groups,
                    int max_pairs, int total, cudaStream_t stream, const int64_t *index,
                    uint32_t *sorted, float *scaled, const float *max_dm)
{
    auto blocks = make_grid((max_pairs + 255)/256, n_groups);
    auto threads = make_block(256);
    LAUNCH_KERNEL(md_qd_max_kernel, blocks, threads, 0, stream,
                  out, pairs, q_cond, dm_cond, total, groups, index, sorted, scaled, max_dm);
    return cudaGetLastError() != cudaSuccess;
}

int MD_build_j_mixed(double *vj, double *dm, int n_dm, int dm_size,
                RysIntEnvVars *envs, int *scheme, int *shls_slice,
                int npairs_ij, int npairs_kl,
                int *pair_ij_mapping, int *pair_kl_mapping,
                int *pair_ij_loc, int *pair_kl_loc,
                float *qd_ij_max, float *qd_kl_max,
                float *q_cond_ij, float *q_cond_kl, float cutoff,
                int *atm, int natm, int *bas, int nbas, double *env, const BoysTaylor *boys, cudaStream_t stream,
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
        NULL, cutoff};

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
    if (n_dm == 1) {
        if (!md_j_unrolled(envs, &jk, &bounds, q_cond_ij, q_cond_kl, omega, stream,
                           dm32, wi, wk, gi, gk)) {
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

}
