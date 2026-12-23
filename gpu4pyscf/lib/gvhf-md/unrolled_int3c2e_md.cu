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


// FP64 single-primitive batches specialize LIJ <= 4 for s through g and
// LIJ = 5,6 for s and p. Higher orders use the general shared-memory kernels.
// Both directions use the same pair and shell offsets as the Et transforms.
#include "gvhf-md/contract_int3c2e.cuh"

// One block per pair batch and auxiliary batch. Visit auxiliary batches in reverse.
__global__ static
void contract_dm_kernel(RysIntEnvVars envs, MDMatrix jk,
                        int *shl_pair_offsets, int *ksh_offsets, uint32_t *bas_ij_idx,
                        int *pair_ij_loc, int *nsp_lookup, PairGeometry geom)
{
    setup_context();
    int kb = gridDim_x - blockIdx_x - 1;
    int ksh0 = ksh_offsets[kb];
    int ksh1 = ksh_offsets[kb+1];
    int lk = envs.bas[ANG_OF + ksh0*BAS_SLOTS];
    contract_dm_general(envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc,
                        nsp_lookup, geom, lk, ksh0, ksh1);
}

// The reverse contraction assigns the pair batches to the x dimension.
__global__ static
void contract_auxvec_kernel(RysIntEnvVars envs, MDMatrix jk,
                            int *shl_pair_offsets, int *ksh_offsets,
                            uint32_t *bas_ij_idx, int *pair_ij_loc,
                            int *aux_loc, int *nsp_lookup, PairGeometry geom)
{
    setup_context();
    int ksh_block_id = gridDim_y - blockIdx_y - 1;
    int ksh = ksh_offsets[ksh_block_id];
    int lk = envs.bas[ANG_OF + ksh*BAS_SLOTS];
    contract_auxvec_general(envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx,
                             pair_ij_loc, aux_loc, nsp_lookup, geom, lk);
}


namespace md_3c2e {

constexpr double HALF_SQRT_PI = 0.88622692545275801365;
/**
 * Refine the CUDA reciprocal square-root estimate for FP64 radial factors.
 *
 * @param[in] x  Positive squared distance or inverse exponent combination.
 * @return Reciprocal square root of x.
 */
__device__ __forceinline__ static double rsqrt_f64_nr(double x)
{
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
    double inv;
    asm("rsqrt.approx.ftz.f64 %0, %1;" : "=d"(inv) : "d"(x));
    double err = fma(-x, inv * inv, 1.0);
    return fma(inv, err * fma(0.375, err, 0.5), inv);
#else
    return rsqrt(x);
#endif
}

/**
 * Use the large-argument limit so shells at the same center can share one radial sequence.
 *
 * @param[out] f      M+1 asymptotic seeds starting at sqrt(pi)/(2r).
 * @param[in]  inv_r  Reciprocal distance between the pair and auxiliary centers.
 */
template<int M>
__device__ __forceinline__ static void boys_far_from_invr(double (&f)[M + 1], double inv_r)
{
    double inv_rr = inv_r * inv_r;
    double val = HALF_SQRT_PI * inv_r;
    f[0] = val;
#pragma unroll
    for (int n = 1; n <= M; ++n) {
        val *= -(double)(2 * n - 1) * inv_rr;
        f[n] = val;
    }
}

// The pair and auxiliary weights are applied outside the radial recurrence.
template<int M>
__device__ static inline void boys_near_3c_f64(const BoysTaylor *boys, double *f,
                                              double inv_theta, double rr)
{
    double scale = rsqrt_f64_nr(inv_theta);
    double theta = scale * scale;
    boys_taylor(boys[M], f, theta * rr, M, 1);
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        f[n] *= scale;
        scale *= -2. * theta;
    }
}

// Stage one weighted auxiliary row. The p and d recurrences use compact
// Cartesian order. For f/g retain the original Hermite component indices.
template<int LK>
__device__ static inline void load_shell_row(double *dst, const double *rt, double ws, bool sph)
{
    constexpr int NROWS = LK == 0 ? 1 : LK == 1 ? 3 : LK == 2 ? 7 : nf3(LK);
    if constexpr (LK == 0) {
        dst[0] = rt[0];
    } else if constexpr (LK == 1) {
        ws = -ws;
#pragma unroll
        for (int j = 0; j < 3; ++j) dst[j] = rt[3-j];
    } else if constexpr (LK == 2) {
        dst[0] = sph ? 0. : rt[0];
        constexpr int index[] = {9, 8, 7, 5, 4, 2};
#pragma unroll
        for (int j = 0; j < 6; ++j) dst[j+1] = rt[index[j]];
    } else {
        constexpr HermiteComponents<LK> aux;
#pragma unroll
        for (int j = 0; j < NROWS; ++j) {
            Component b = aux.xyz[j];
            int degree = b.x + b.y + b.z;
            dst[j] = degree == LK || (!sph && (degree+LK)%2 == 0) ? rt[j] : 0.;
        }
    }
#pragma unroll
    for (int j = 0; j < NROWS; ++j) dst[j] *= ws;
}

// Each thread accumulates one orbital pair. Stage consecutive auxiliary
// shells in shared memory so all pairs reuse the same weighted rows.
// For s/p/d combine radial seeds within each same-center batch. Each shell
// contributes its own Boys sequence, including in the far field.
template<int LIJ, int LK>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(((LIJ <= 2 && LK <= 2) || (LIJ <= 3 && LK <= 1)) ? 128 : 255) static
#else
__global__ static
#endif
void md_3c2e_auxvec_f64_kernel(MDMatrix jk, PairGeometry geom, int nbas,
        int *pair_offsets, int *pair_loc, int *ksh_offsets, int *aux_loc, int nbatches)
{
    setup_context();
    constexpr int M = LIJ + LK;
    constexpr int NROWS = LK == 0 ? 1 : LK == 1 ? 3 : LK == 2 ? 7 : nf3(LK);
    constexpr int STAGE = LK <= 2 ? THREADS : 32;
    constexpr double threshold = boys_asymptotic_cutoff_3c(M);
    int tx = threadIdx_x;
    int p0 = pair_offsets[blockIdx_x];
    int p1 = pair_offsets[blockIdx_x+1];
    int p = p0 + tx;
    int b0 = nbatches * blockIdx_y / gridDim_y;
    int b1 = nbatches * (blockIdx_y+1) / gridDim_y;
    int k_end = ksh_offsets[b1] - nbas;
    bool sph = geom.spherical;
    double sum[nf3(LIJ)] = {};
    __shared__ double sh_row[STAGE][NROWS];
    __shared__ double4 sh_geom[STAGE];

    for (int start = ksh_offsets[b0] - nbas; start < k_end; start += STAGE) {
        int end = min(start + STAGE, k_end);
        __syncthreads();
        int k = start + tx;
        if (k < end) {
            const double *rk = geom.data + 7*(geom.stride + k);
            sh_geom[tx] = make_double4(rk[0], rk[1], rk[2], rk[3]);
            load_shell_row<LK>(sh_row[tx], jk.dm + aux_loc[k], rk[4], sph);
        }
        __syncthreads();
        if (p >= p1) continue;
        // A long same-center batch can span several stages.
        for (int k0 = start; k0 < end;) {
            int next = LK <= 2 ? ksh_offsets[b0+1] - nbas : k0+1;
            int k1 = min(next, end);
            double4 q = sh_geom[k0-start];
            double x = geom.data[p] - q.x;
            double y = geom.data[p + geom.stride] - q.y;
            double z = geom.data[p + 2*geom.stride] - q.z;
            double rr = x*x + y*y + z*z;
            double seeds[LK <= 2 ? NROWS : 1][LIJ+1] = {};
#pragma unroll 1
            for (int s = k0-start; s < k1-start; ++s) {
                const double *c = sh_row[s];
                double inv_theta = geom.data[p + 3*geom.stride] + sh_geom[s].w;
                double f[M+1];
                if (rr >= threshold * inv_theta)
                    boys_far_from_invr<M>(f, rsqrt_f64_nr(rr));
                else
                    boys_near_3c_f64<M>(jk.boys, f, inv_theta, rr);
                if constexpr (LK <= 2) {
                    if constexpr (LK == 2) {
                        if (!sph) {
                            double trace = c[1] + c[4] + c[6];
#pragma unroll
                            for (int n = 0; n <= LIJ; ++n)
                                seeds[0][n] += c[0]*f[n] + trace*f[n+1];
                        }
                    }
#pragma unroll
                    for (int j = LK == 2 ? 1 : 0; j < NROWS; ++j) {
#pragma unroll
                        for (int n = 0; n <= LIJ; ++n) seeds[j][n] += c[j]*f[n+LK];
                    }
                } else {
                    if constexpr (LIJ <= 1) {
                        if (sph) {
                            if constexpr (LIJ == 0 && LK % 2) f[LK] = -f[LK];
                            contract_aux_spherical<LIJ,LK>(sum, c, f, x, y, z);
                            continue;
                        }
                    }
                    contract_polynomial<LK,LIJ>(sum, c, f, -x, -y, -z);
                }
            }
            if constexpr (LK <= 2) {
                double tmp[nf3(LIJ)];
                if constexpr (LK == 0) hermite_R<LIJ>(tmp, seeds[0], x, y, z);
                else if constexpr (LK == 1) contract_p<LIJ>(tmp, seeds, x, y, z);
                else contract_d<LIJ>(tmp, seeds, x, y, z, sph);
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) sum[i] += tmp[i];
                if (k1 == next) ++b0;
            }
            k0 = k1;
        }
    }
    if (p < p1) {
        int loc = pair_loc[p0] + tx;
        double w_p = geom.data[p + 4*geom.stride];
#pragma unroll
        for (int i = 0; i < nf3(LIJ); ++i)
            atomicAdd(jk.vj + loc + i*(p1-p0), sum[i]*w_p);
    }
}

// Reduce one output component across the block. Only thread zero uses the result.
__device__ static inline double reduce_dm(double value, double *partial)
{
    setup_context();
    int tx = threadIdx_x;
    for (int off = WARP_SIZE/2; off > 0; off >>= 1)
        value += __shfl_down_sync(WARP_FULL_MASK, value, off, WARP_SIZE);
    if (tx % WARP_SIZE == 0) partial[tx/WARP_SIZE] = value;
    __syncthreads();
    double total = 0.;
    if (tx == 0) {
#pragma unroll
        for (int w = 0; w < THREADS/WARP_SIZE; ++w) total += partial[w];
    }
    __syncthreads();
    return total;
}

// Each block owns up to eight s shells, six p shells or one higher shell.
// Split large pair groups across blocks. Reduce only after the pair loop.
template<int LIJ, int LK>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(((LIJ <= 2 && LK <= 2) || (LIJ <= 3 && LK <= 1)) ? 128 : 255) static
#else
__global__ static
#endif
void md_3c2e_dm_f64_kernel(RysIntEnvVars envs, MDMatrix jk, PairGeometry geom,
                          int *pair_offsets, int *pair_loc, int *ksh_offsets)
{
    setup_context();
    constexpr int M = LIJ + LK;
    constexpr int MAX_BATCH = LK == 0 ? 8 : LK == 1 ? 6 : 1;
    constexpr int NCOMP = LK == 1 ? 3 : nf3(LK);
    constexpr double threshold = boys_asymptotic_cutoff_3c(M);
    int p0 = pair_offsets[0];
    int stride = pair_offsets[1] - p0;
    int step = (stride + gridDim_y - 1) / gridDim_y;
    int begin = p0 + blockIdx_y * step;
    int end = min(begin + step, p0 + stride);
    int k0 = ksh_offsets[blockIdx_x];
    int nb = ksh_offsets[blockIdx_x+1] - k0;
    const double *rk = geom.data + 7*(geom.stride + k0 - envs.nbas);
    const double *src = jk.dm + pair_loc[p0];
    double sum[MAX_BATCH][NCOMP] = {};
    double sum_far[LK == 1 ? 3 : 1] = {};
    __shared__ double partial[THREADS/WARP_SIZE];

    for (int p = begin + threadIdx_x; p < end; p += THREADS) {
        double x = geom.data[p] - rk[0];
        double y = geom.data[p + geom.stride] - rk[1];
        double z = geom.data[p + 2*geom.stride] - rk[2];
        double rr = x*x + y*y + z*z;
        double u = geom.data[p + 3*geom.stride];
        double w_p = geom.data[p + 4*geom.stride];
        double d[nf3(LIJ)];
#pragma unroll
        for (int i = 0; i < nf3(LIJ); ++i) d[i] = src[p-p0 + i*stride] * w_p;

        if constexpr (LK <= 1) {
            double moments[NCOMP][LIJ+1];
            dm_sp_moments<LIJ,LK>(moments, d, 1, x, y, z);
            // Tightest first. The last inverse exponent bounds the entire batch.
            bool all_far = rr >= threshold * (u + rk[7*(nb-1)+3]);
            double far_value[NCOMP] = {};
            bool have_far = false;
#pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                double inv_theta = u + rk[7*b+3];
                bool far = rr >= threshold * inv_theta;
                if (far && have_far) {
#pragma unroll
                    for (int j = 0; j < NCOMP; ++j) sum[b][j] += far_value[j];
                    continue;
                }
                double f[M+1];
                if (far) boys_far_from_invr<M>(f, rsqrt_f64_nr(rr));
                else boys_near_3c_f64<M>(jk.boys, f, inv_theta, rr);
#pragma unroll
                for (int j = 0; j < NCOMP; ++j) {
                    double v = 0.;
#pragma unroll
                    for (int n = 0; n <= LIJ; ++n) v += moments[j][n]*f[n+LK];
                    if (far) far_value[j] = v;
                    if (all_far) sum_far[j] += v;
                    else sum[b][j] += v;
                }
                if (all_far) break;
                if (far) have_far = true;
            }
        } else {
            double f[M+1];
            if (rr >= threshold * (u + rk[3])) boys_far_from_invr<M>(f, rsqrt_f64_nr(rr));
            else boys_near_3c_f64<M>(jk.boys, f, u + rk[3], rr);
            if constexpr (LIJ == 0) {
                double r[NCOMP];
                hermite_R<LK>(r, f, x, y, z);
                double d0 = LK % 2 ? -d[0] : d[0];
#pragma unroll
                for (int j = 0; j < NCOMP; ++j) sum[0][j] += d0 * r[j];
            } else if (!geom.spherical) {
                contract_polynomial<LIJ,LK>(sum[0], d, f, x, y, z);
            } else if constexpr (LIJ <= 2) {
                contract_dm_spherical<LIJ,LK>(sum[0], d, f, x, y, z);
            } else {
                contract_polynomial<LIJ,LK,double,true,false>(sum[0], d, f, x, y, z);
            }
        }
    }

    int out_base = envs.ao_loc[envs.nbas];
    if constexpr (LK <= 1) {
#pragma unroll
        for (int j = 0; j < NCOMP; ++j) sum_far[j] = reduce_dm(sum_far[j], partial);
        for (int b = 0; b < nb; ++b) {
            const int *bk = envs.bas + (k0+b)*BAS_SLOTS;
            double scale = rk[7*b+4] * envs.env[bk[PTR_COEFF]];
            if constexpr (LK == 1) scale *= -0.5 / envs.env[bk[PTR_EXP]];
            int loc = envs.ao_loc[k0+b] - out_base;
#pragma unroll
            for (int j = 0; j < NCOMP; ++j) {
                double v = reduce_dm(sum[b][j], partial) + sum_far[j];
                if (threadIdx_x == 0) atomicAdd(jk.vj + loc + j, v * scale);
            }
        }
    } else {
        constexpr HermiteComponents<LK> aux;
        double rt[NCOMP] = {};
        for (int j = 0; j < NCOMP; ++j) {
            Component a = aux.xyz[j];
            int degree = a.x + a.y + a.z;
            if (degree == LK || (!geom.spherical && (degree+LK)%2 == 0))
                rt[j] = reduce_dm(sum[0][j], partial) * rk[4];
        }
        if (threadIdx_x == 0) {
            const int *bk = envs.bas + k0*BAS_SLOTS;
            double ak = envs.env[bk[PTR_EXP]];
            double ck = envs.env[bk[PTR_COEFF]];
            int loc = envs.ao_loc[k0] - out_base;
            constexpr int ncart = (LK+1)*(LK+2)/2;
            double v[ncart];
            if (geom.spherical) hermite_to_aux_cart_for_spherical<LK>(v, rt, ak);
            else hermite_to_aux_cart<LK>(v, rt, ak);
#pragma unroll
            for (int i = 0; i < ncart; ++i) atomicAdd(jk.vj + loc + i, v[i]*ck);
        }
    }
}

} // namespace md_3c2e

// Each task covers one orbital angular group and one auxiliary angular group.
// DM splits the pair range, auxvec splits the auxiliary range. Unsupported
// combinations use the same batch offsets in the general recurrence.
void launch_fp64(RysIntEnvVars *envs, MDMatrix jk, PairGeometry geom, bool dm,
                 int ntasks, const Fp64Task *tasks, int *pair_offsets, int *ksh_offsets,
                 uint32_t *bas_ij_idx, int *pair_loc, int *aux_loc, int *nsp_lookup,
                 int shm_size, cudaStream_t stream)
{
    auto threads = make_block(THREADS, 1);
    if (dm)
        cudaFuncSetAttribute(contract_dm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
    else
        cudaFuncSetAttribute(contract_auxvec_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
    for (int i = 0; i < ntasks; ++i) {
        const Fp64Task &t = tasks[i];
        int *pairs = pair_offsets + t.pair_start;
        int *shells = ksh_offsets + t.aux_start;
        auto grid = make_grid(dm ? t.aux_count : t.pair_count, t.splits);
#define CASE(I,K) case (I)*10+(K): \
        if (dm) { \
            LAUNCH_KERNEL((md_3c2e::md_3c2e_dm_f64_kernel<I,K>), grid, threads, 0, stream, \
                          *envs, jk, geom, pairs, pair_loc, shells); \
        } else { \
            LAUNCH_KERNEL((md_3c2e::md_3c2e_auxvec_f64_kernel<I,K>), grid, threads, 0, stream, \
                          jk, geom, envs->nbas, pairs, pair_loc, shells, aux_loc, t.aux_count); \
        } \
        break
        switch (t.lij*10 + t.lk) {
        CASE(0,0); CASE(0,1); CASE(0,2); CASE(0,3); CASE(0,4);
        CASE(1,0); CASE(1,1); CASE(1,2); CASE(1,3); CASE(1,4);
        CASE(2,0); CASE(2,1); CASE(2,2); CASE(2,3); CASE(2,4);
        CASE(3,0); CASE(3,1); CASE(3,2); CASE(3,3); CASE(3,4);
        CASE(4,0); CASE(4,1); CASE(4,2); CASE(4,3); CASE(4,4);
        CASE(5,0); CASE(5,1);
        CASE(6,0); CASE(6,1);
        default:
            if (dm) {
                auto blocks = make_grid(t.aux_count, t.pair_count);
                LAUNCH_KERNEL(contract_dm_kernel, blocks, threads, shm_size, stream,
                              *envs, jk, pairs, shells, bas_ij_idx, pair_loc, nsp_lookup, geom);
            } else {
                auto blocks = make_grid(t.pair_count, t.aux_count);
                LAUNCH_KERNEL(contract_auxvec_kernel, blocks, threads, shm_size, stream,
                              *envs, jk, pairs, shells, bas_ij_idx, pair_loc, aux_loc, nsp_lookup, geom);
            }
        }
#undef CASE
    }
}
