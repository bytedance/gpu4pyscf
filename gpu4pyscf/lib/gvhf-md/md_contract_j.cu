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
void md_j_1dm_kernel(MDMatrix jk, MDBoundsInfo bounds,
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
        cache_pair_data(Rq_cache + n, bsizey, bounds.pdata_kl, npairs_kl, task_kl);
    }

    for (int batch_ij = 0; batch_ij < tilex; ++batch_ij) {
        int task_ij0 = (blockIdx_x * tilex + batch_ij) * threadsx;
        if (task_ij0 >= npairs_ij) {
            break;
        }
        __syncthreads();
        if (t_id < threadsx) {
            int task_ij = task_ij0 + t_id;
            cache_pair_data(Rp_cache + t_id, threadsx, bounds.pdata_ij, npairs_ij, task_ij);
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
            float qij = bounds.q_tile_ij_max[blockIdx_x*tilex+batch_ij];
            float qkl = bounds.q_tile_kl_max[kl_block*tiley+batch_kl];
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

int md_j_unrolled(MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, cudaStream_t stream);
int md_j_mixed_unrolled(MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                  const float *dm32, const float *bounds_ij, const float *bounds_kl, bool use_ffloat);

extern "C" {

// Each host row describes one (lij, lkl) task from _get_j_1dm_compact.
int MD_build_j(double *vj, double *dm,
               int ntasks, const int (*tasks)[17],
               int *pairs, int *pair_loc, float *qd_hier, float *q_hier,
               const double *pdata, float cutoff, const BoysTaylor *boys,
               cudaStream_t stream, const float *dm32, const float *precision_bounds,
               int use_ffloat)
{
    MDMatrix jk = {vj, dm, 1, 0.0, boys};
    for (int t = 0; t < ntasks; ++t) {
        const auto &[lij, lkl, npairs_ij, npairs_kl, p_ij, p_kl, h_ij, h_kl,
                     t_ij, t_kl, use_mixed, threads_ij, threads_kl, gout_stride,
                     tilex, tiley, buflen] = tasks[t];
        float *qd_ij_hier = qd_hier + h_ij;
        float *qd_kl_hier = qd_hier + h_kl;
        float *q_ij_hier = q_hier + h_ij;
        float *q_kl_hier = q_hier + h_kl;
        int order = lij + lkl;
        int nf3ij = (lij+1)*(lij+2)*(lij+3)/6;
        int nf3kl = (lkl+1)*(lkl+2)*(lkl+3)/6;
        int nf3ijkl = (order+1)*(order+2)*(order+3)/6;
        int off16_ij = tile_maxima_offset(npairs_ij, MD_J_TILE_THREADS);
        int off16_kl = tile_maxima_offset(npairs_kl, MD_J_TILE_THREADS);
        MDBoundsInfo bounds = {lij, 0, lkl, 0, lij, lkl, order, nf3ij, nf3kl, nf3ijkl,
            npairs_ij, npairs_kl, pairs + p_ij, pairs + p_kl,
            pair_loc + p_ij, pair_loc + p_kl, qd_ij_hier + off16_ij, qd_kl_hier + off16_kl,
            NULL, cutoff, q_ij_hier + off16_ij, q_kl_hier + off16_kl,
            pdata + (size_t)p_ij * 5, pdata + (size_t)p_kl * 5};

        int launched;
        if (use_mixed) {
            const float *bounds_ij = precision_bounds + (size_t)t_ij * 3;
            const float *bounds_kl = precision_bounds + (size_t)t_kl * 3;
            launched = md_j_mixed_unrolled(&jk, &bounds, q_ij_hier, q_kl_hier,
                                           stream, dm32, bounds_ij, bounds_kl, use_ffloat);
        } else {
            launched = md_j_unrolled(&jk, &bounds, q_ij_hier, q_kl_hier, stream);
        }
        if (!launched) {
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
            int off_ij = tile_maxima_offset(npairs_ij, threads_ij);
            int off_kl = tile_maxima_offset(npairs_kl, threads_kl);
            bounds.qd_ij_max = qd_ij_hier + off_ij;
            bounds.qd_kl_max = qd_kl_hier + off_kl;
            bounds.q_tile_ij_max = q_ij_hier + off_ij;
            bounds.q_tile_kl_max = q_kl_hier + off_kl;
            LAUNCH_KERNEL(md_j_1dm_kernel, blocks, threads, buflen, stream,
                          jk, bounds, threads_ij, threads_kl, tilex, tiley,
                          rt2_off, efg_off);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA Error in MD_build_j: %s\n", cudaGetErrorString(err));
            return 1;
        }
    }
    return 0;
}

}
