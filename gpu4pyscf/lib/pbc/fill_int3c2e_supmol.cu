/*
 * Copyright 2024-2026 The PySCF Developers. All Rights Reserved.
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
#include "gvhf-rys/rys_roots.cu"
#include "gvhf-rys/rys_contract_k.cuh"
#include "gvhf-rys/build_rys_gxyz.cuh"
#include "int3c2e_create_tasks.cuh"
#include "unrolled_int3c2e.cu"

#define REMOTE_THRESHOLD 50
#define GOUT_WIDTH      54
#define QUEUE_DEPTH     4096


// Each block fills a survivor queue from multiple translated-pair/aux tiles,
// then consumes complete integral rounds before refilling (as in rys_k_kernel).
// The original BvK shells remain at the start of envs.bas for the estimator.
template <int TYPE>
__global__ static
void int3c2e_supmol_kernel(double *out, double omega, PBCIntEnvVars envs,
        const int *pairs, const size_t *pair_offsets, int npairs,
        const int *aux_shells, const size_t *aux_offsets, int naux_shells,
        float *exps, float *coefs, float log_cutoff, int naux,
        int li, int lj, int lk, int iprim, int jprim, int kprim,
        int gout_stride, int shm_size,
        int *head, int *shell_pool, size_t *offset_pool)
{
    setup_context();
    int thread_id = threadIdx_x;
    int worker_id = blockIdx_x;
    int *shells = shell_pool + (size_t)worker_id * QUEUE_DEPTH * 3;
    size_t *offsets = offset_pool + (size_t)worker_id * QUEUE_DEPTH;
    DECLARE_SHARED(int, batch);
    DECLARE_SHARED(int, num_sub_tasks);
    DYNAMIC_SHARED_PTR(double, shared_memory);
    int *bas = envs.bas;
    double *env = envs.env;
    int ncells = envs.bvk_ncells;
    int nroots = ((li+lj+lk)/2+1)*2;
    int stride_j = li+1;
    int stride_k = stride_j*(lj+1);
    int g_size = stride_k*(lk+1);
    int nst_per_block = THREADS / gout_stride;
    int nfi = c_nf[li], nfj = c_nf[lj], nfk = c_nf[lk];
    int nf = nfi*nfj*nfk;
    int *idx_i = (int*)shared_memory + shm_size/4 - (nfi+nfj+nfk)*3;
    int *idx_j = idx_i + nfi*3;
    int *idx_k = idx_j + nfj*3;
    int gx_len = g_size * nst_per_block;
    if (thread_id < nfi*3) {
        idx_i[thread_id] = lex_xyz_address(li, thread_id)*nst_per_block
                        + (thread_id%3)*gx_len;
    }
    if (thread_id < nfj*3) {
        idx_j[thread_id] = lex_xyz_address(lj, thread_id)*(li+1)*nst_per_block;
    }
    if (thread_id < nfk*3) {
        idx_k[thread_id] = lex_xyz_address(lk, thread_id)*(li+1)*(lj+1)*nst_per_block;
    }
    int nktiles = (naux_shells-1)/THREADS + 1;
    int queued = 0;
    bool exhausted = false;
    while (1) {
        // Reserve space for an entirely surviving screening tile. The queue
        // spans different orbital pairs, but a launch has one (l,nprim) pattern.
        while (queued <= QUEUE_DEPTH - THREADS) {
            __syncthreads();
            if (thread_id == 0) batch = atomicAdd(head, 1);
            __syncthreads();
            int pair = batch / nktiles;
            if (pair >= npairs) {
                exhausted = true;
                break;
            }
            int kidx = (batch % nktiles)*THREADS + thread_id;
            int ish = pairs[pair*3];
            int jsh = pairs[pair*3+1];
            int jref = pairs[pair*3+2];
            int ksh = 0;
            int keep = 0;
            if (kidx < naux_shells) {
                ksh = aux_shells[kidx*2];
                int kref = aux_shells[kidx*2+1];
                float ai = exps[ish], aj = exps[jref], ak = exps[kref];
                float aij = ai+aj;
                float aj_aij = aj/aij;
                float omega2 = omega == 0 ? .01f : omega*omega;
                float theta = aij*ak*omega2/(aij*ak+(aij+ak)*omega2);
                float log_fac = logf(fabsf(coefs[ish]*coefs[jref]*coefs[kref]))
                              + 1.717f*2 - 1.5f*logf(aij*ak)
                              + .5f - logf(omega2)/4 + .25f*logf(.6366f*aij);
                float cutoff = log_cutoff-log_fac;
                float r_estimate = sqrtf(fabsf(cutoff)/theta);
                int ri = bas[ish*BAS_SLOTS+PTR_BAS_COORD];
                int rj = bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
                int rjr = bas[jref*BAS_SLOTS+PTR_BAS_COORD];
                int rk = bas[ksh*BAS_SLOTS+PTR_BAS_COORD];
                // Preserve the reference-cell distance in the existing threshold.
                float dx = float(env[rjr])-float(env[ri]);
                float dy = float(env[rjr+1])-float(env[ri+1]);
                float dz = float(env[rjr+2])-float(env[ri+2]);
                float dri = sqrtf(dx*dx+dy*dy+dz*dz)/2
                          + omega2/(omega2+aij)*r_estimate;
                float drk = omega2/(omega2+ak)*r_estimate;
                float threshold = .5f*(li+lj)*max(0.f,logf(dri*dri+(li+lj)*.5f/aij))
                                + .5f*lk*max(0.f,logf(drk*drk+lk/(2*ak))) - cutoff;
                dx = env[rj]-env[ri];
                dy = env[rj+1]-env[ri+1];
                dz = env[rj+2]-env[ri+2];
                float rr_ij = dx*dx+dy*dy+dz*dz;
                float xpq = dx*aj_aij + env[ri]-env[rk];
                float ypq = dy*aj_aij + env[ri+1]-env[rk+1];
                float zpq = dz*aj_aij + env[ri+2]-env[rk+2];
                keep = theta*(xpq*xpq+ypq*ypq+zpq*zpq) + ai*aj_aij*rr_ij < threshold;
            }
            int slot = queued + mask_to_index(keep, (int*)shared_memory, THREADS, thread_id);
            if (keep) {
                shells[slot*3] = ish;
                shells[slot*3+1] = jsh;
                shells[slot*3+2] = ksh;
                offsets[slot] = pair_offsets[pair]*ncells*naux + aux_offsets[kidx];
            }
            queued += ((int*)shared_memory)[THREADS-1];
            __syncthreads();
        }
        // All integral task widths divide THREADS. Carry an incomplete round
        // into the next fill; only the final drain may pad a generic round.
        if (thread_id == 0) {
            num_sub_tasks = exhausted ? queued : queued / THREADS * THREADS;
        }
        __syncthreads();
        if (num_sub_tasks == 0) return;
        if constexpr (TYPE >= 0) {
            int3c2e_unrolled<true>(out, omega, envs, nullptr, nullptr, num_sub_tasks,
                    1, nullptr, shm_size, iprim, jprim, kprim,
                    TYPE/5%5, TYPE%5, TYPE/25, nullptr, nullptr, 0, 0, 0, naux,
                    thread_id, worker_id, shared_memory, shells, offsets);
        } else {
            int gout_id = thread_id / nst_per_block;
            int st_id = thread_id - gout_id * nst_per_block;
            double *rjri = shared_memory + st_id;
            double *Rpq = shared_memory + nst_per_block * 3 + st_id;
            double *gx = shared_memory + nst_per_block * 6 + st_id;
            double *rw = shared_memory + nst_per_block * (g_size*3+6) + st_id;
            for (int task_id = st_id; task_id < num_sub_tasks + st_id; task_id += nst_per_block) {
                int t = task_id < num_sub_tasks ? task_id : 0;
                int ish = shells[t*3];
                int jsh = shells[t*3+1];
                int ksh = shells[t*3+2];
                int expi = bas[ish*BAS_SLOTS+PTR_EXP];
                int expj = bas[jsh*BAS_SLOTS+PTR_EXP];
                int expk = bas[ksh*BAS_SLOTS+PTR_EXP];
                int ci = bas[ish*BAS_SLOTS+PTR_COEFF];
                int cj = bas[jsh*BAS_SLOTS+PTR_COEFF];
                int ck = bas[ksh*BAS_SLOTS+PTR_COEFF];
                int ri = bas[ish*BAS_SLOTS+PTR_BAS_COORD];
                int rj = bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
                int rk = bas[ksh*BAS_SLOTS+PTR_BAS_COORD];
                double gout[GOUT_WIDTH];
#pragma unroll
                for (int n = 0; n < GOUT_WIDTH; ++n) { gout[n] = 0; }

                for (int ijp = 0; ijp < iprim*jprim; ++ijp) {
                    int ip = ijp / jprim;
                    int jp = ijp - jprim * ip;
                    double ai = env[expi+ip];
                    double aj = env[expj+jp];
                    double aij = ai + aj;
                    double aj_aij = aj / aij;
                    {
                        __syncthreads();
                        if (gout_id == 0) {
                            double xi = env[ri+0];
                            double yi = env[ri+1];
                            double zi = env[ri+2];
                            double xjxi = env[rj+0] - xi;
                            double yjyi = env[rj+1] - yi;
                            double zjzi = env[rj+2] - zi;
                            double xjLxi = xjxi;
                            double yjLyi = yjyi;
                            double zjLzi = zjzi;
                            double fac_ij = 0;
                            if (task_id < num_sub_tasks) {
                                double rr_ij = xjLxi * xjLxi + yjLyi * yjLyi + zjLzi * zjLzi;
                                double theta_ij = ai * aj_aij;
                                double Kab = theta_ij * rr_ij;
                                double cicj = PI_FAC * env[ci+ip] * env[cj+jp];
                                fac_ij = exp(-Kab) * cicj;
                            }
                            double xij = xjLxi * aj_aij + xi;
                            double yij = yjLyi * aj_aij + yi;
                            double zij = zjLzi * aj_aij + zi;
                            double xpq = xij - env[rk+0];
                            double ypq = yij - env[rk+1];
                            double zpq = zij - env[rk+2];
                            rjri[0*nst_per_block] = xjLxi;
                            rjri[1*nst_per_block] = yjLyi;
                            rjri[2*nst_per_block] = zjLzi;
                            Rpq[0*nst_per_block] = xpq;
                            Rpq[1*nst_per_block] = ypq;
                            Rpq[2*nst_per_block] = zpq;
                            int gx_len = g_size * nst_per_block;
                            gx[gx_len] = fac_ij;
                        }
                        for (int kp = 0; kp < kprim; ++kp) {
                            double ak = env[expk+kp];
                            double theta = aij * ak / (aij + ak);
                            __syncthreads();
                            if (gout_id == 0) {
                                gx[0] = env[ck+kp] / (aij*ak*sqrt(aij+ak));
                            }
                            double xpq = Rpq[0*nst_per_block];
                            double ypq = Rpq[1*nst_per_block];
                            double zpq = Rpq[2*nst_per_block];
                            double rr = xpq*xpq + ypq*ypq + zpq*zpq;
                            rys_roots_rs(nroots, theta, rr, omega,
                                         rw, nst_per_block, gout_id, gout_stride);
                            for (int irys = 0; irys < nroots; ++irys) {
                                int lij = li + lj;
                                BUILD_3C_GXYZ(lj, lk, nst_per_block, task_id < num_sub_tasks);
                                if (task_id < num_sub_tasks) {
                                    int nfi = c_nf[li];
                                    int nfj = c_nf[lj];
                                    int nfk = c_nf[lk];
                                    int *idx_j = idx_i + nfi * 3;
                                    int *idx_k = idx_j + nfj * 3;
                                    float div_nfi = c_div_nf[li];
                                    float div_nfk = c_div_nf[lk];
#pragma unroll
                                    for (int n = 0; n < GOUT_WIDTH; ++n) {
                                        uint32_t ijk = n*gout_stride+gout_id;
                                        if (ijk >= nf) break;
                                        uint32_t ij = ijk * div_nfk;
                                        uint32_t k = ijk - nfk * ij;
                                        uint32_t j = ij * div_nfi;
                                        uint32_t i = ij - nfi * j;
                                        int addrx = idx_i[i*3+0] + idx_j[j*3+0] + idx_k[k*3+0];
                                        int addry = idx_i[i*3+1] + idx_j[j*3+1] + idx_k[k*3+1];
                                        int addrz = idx_i[i*3+2] + idx_j[j*3+2] + idx_k[k*3+2];
                                        gout[n] += gx[addrx] * gx[addry] * gx[addrz];
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                int bvk_naux = naux * ncells;
                double *j3c = out + offsets[t];
                if (task_id < num_sub_tasks) {
                    int nfk = c_nf[lk];
#pragma unroll
                    for (int n = 0; n < GOUT_WIDTH; ++n) {
                        int ijk = n*gout_stride+gout_id;
                        if (ijk >= nf) break;
                        int ij = ijk / nfk;
                        int k  = ijk - nfk * ij;
                        atomicAdd(j3c + ij*bvk_naux + k, gout[n]);
                    }
                }
            }
        }
        __syncthreads();
        if (exhausted) return;
        int remaining = queued - num_sub_tasks;
        if (thread_id < remaining) {
            int src = num_sub_tasks + thread_id;
            shells[thread_id*3  ] = shells[src*3  ];
            shells[thread_id*3+1] = shells[src*3+1];
            shells[thread_id*3+2] = shells[src*3+2];
            offsets[thread_id] = offsets[src];
        }
        queued = remaining;
    }
}

extern "C"
int PBCsr_int3c2e_supmol(double *out, double omega, PBCIntEnvVars *envs,
        int *pairs, size_t *pair_offsets, int npairs,
        int *aux_shells, size_t *aux_offsets, int naux_shells,
        float *exps, float *coefs, float log_cutoff, int naux,
        int *scheme, int shm_size, int workers,
        int *head, int *shell_pool, size_t *offset_pool, cudaStream_t stream)
{
    if (npairs == 0 || naux_shells == 0) return 0;
    auto blocks = make_grid(workers);
    auto threads = make_block(THREADS);
    int type = scheme[2]*25 + scheme[0]*5 + scheme[1];
#define LAUNCH_SUPMOL(TYPE) \
    cudaFuncSetAttribute(int3c2e_supmol_kernel<TYPE>, \
                        cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size); \
    cudaMemsetAsync(head, 0, sizeof(int), stream); \
    LAUNCH_KERNEL(int3c2e_supmol_kernel<TYPE>, blocks, threads, shm_size, stream, \
        out, omega, *envs, pairs, pair_offsets, npairs, aux_shells, aux_offsets, \
        naux_shells, exps, coefs, log_cutoff, naux, \
        scheme[0], scheme[1], scheme[2], scheme[3], scheme[4], scheme[5], scheme[6], \
        shm_size, head, shell_pool, offset_pool)
    switch (type) {
    case 0: LAUNCH_SUPMOL(0); break;
    case 5: LAUNCH_SUPMOL(5); break;
    case 6: LAUNCH_SUPMOL(6); break;
    case 25: LAUNCH_SUPMOL(25); break;
    case 30: LAUNCH_SUPMOL(30); break;
    default: LAUNCH_SUPMOL(-1);
    }
#undef LAUNCH_SUPMOL
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in int3c2e_supmol: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
