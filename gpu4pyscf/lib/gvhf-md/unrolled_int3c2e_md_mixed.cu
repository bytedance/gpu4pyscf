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

#include "gvhf-md/contract_int3c2e.cuh"

// Mixed-precision (ij|P) contractions. See try_contract_dm and try_contract_auxvec
// for the supported orders. Specialized kernels accumulate results in FP64.
// Higher orders use the same shared-memory recurrence as FP64.

// Allow half a Boys table interval for FP32 rounding of the argument.
__device__ static constexpr float boys_asymptotic_cutoff_3c_ffloat(int order)
{
    return boys_asymptotic_cutoff_3c(order) + 1.f/64;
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
 * Reuse density moments across up to eight s shells or six p shells on one center.
 * Distant shells also share the contracted value before shell weighting.
 *
 * @tparam LIJ  Orbital pair order.
 * @tparam LK   Auxiliary order, 0 for s or 1 for p.
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        Read orbital Hermite density from jk.dm and add to Cartesian auxiliary
 *                          jk.vj.
 * @param[in]     p0        First orbital pair of the batch.
 * @param[in]     p1        Exclusive end of the orbital pair batch.
 * @param[in]     k0        First auxiliary shell in the combined basis.
 * @param[in]     k1        Exclusive end of the auxiliary shell batch.
 * @param[in]     geom      Pair and shell geometry and split coefficients.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 */
template<int LIJ, int LK>
__device__ static inline void contract_dm_sp_batch(RysIntEnvVars envs, MDMatrix jk,
        int p0, int p1, int k0, int k1, PairGeometry geom, int *pair_loc)
{
    setup_context();
    constexpr int M = LIJ + LK;
    constexpr int NCOMP = LK == 0 ? 1 : 3;
    constexpr int MAX_BATCH = LK == 0 ? 8 : 6;
    constexpr float threshold = boys_asymptotic_cutoff_3c_ffloat(M);
    constexpr double HALF_SQRT_PI = 0.88622692545275801365;
    constexpr int shift = 32;
    constexpr float weight_scale = float(1ULL << shift);
    double sum[MAX_BATCH][NCOMP] = {};
    int nb = k1 - k0;
    int pair_base = pair_loc[p0];
    const double *rk0 = geom.data + 7*(geom.stride + k0 - envs.nbas);
    const ffloat *powers = (const ffloat *)(geom.data + 5*geom.stride);

    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        double center[3];
#pragma unroll
        for (int d = 0; d < 3; ++d) center[d] = geom.data[p + d*geom.stride];
        int loc = pair_base + (p-p0);
        double x = center[0] - rk0[0];
        double y = center[1] - rk0[1];
        double z = center[2] - rk0[2];
        bool have_far = false;
        double far_value[NCOMP] = {};
        // Scalar pairs keep the density in FP64 and multiply after widening.
        const ffloat *coeff = geom.packed + loc;
        ffloat p_inv = powers[2*p];
        ffloat p_pow = {powers[2*p+1].hi * weight_scale, powers[2*p+1].lo * weight_scale};
        ffloat xx = double_to_ffloat_fast(x), yy = double_to_ffloat_fast(y), zz = double_to_ffloat_fast(z);
        ffloat rr = positive_madd(xx, xx, positive_madd(yy, yy, zz*zz));
        ffloat moments[NCOMP][LIJ+1];
        if constexpr (LIJ > 0)
            dm_sp_moments<LIJ,LK>(moments, coeff, p1-p0, xx, yy, zz);
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const double *rk = rk0 + 7*b;
            const ffloat *kp = (const ffloat *)(rk+5);
            ffloat inv = ffloat_add(p_inv, kp[0]);
            bool far = rr.hi >= threshold * inv.hi;
            if (far && have_far) {
#pragma unroll
                for (int ax = 0; ax < NCOMP; ++ax) sum[b][ax] += far_value[ax] * rk[4];
                continue;
            }
            ffloat f[M+1];
            if (far) {
                ffloat r2;
                ffloat s = ffloat_rsqrt(rr, r2);
                f[0] = ffloat_mul_normalized(p_pow*s, double_to_ffloat_fast(HALF_SQRT_PI));
#pragma unroll
                for (int n = 1; n <= M; ++n)
                    f[n] = ffloat_mul_normalized(f[n-1], -((2*n-1) * r2));
            } else {
                boys_ffloat<M>(jk.boys[M], f, inv, rr, p_pow * kp[1]);
            }
            double value[NCOMP];
            if constexpr (LIJ == 0) {
                double v = jk.dm[loc] * widen_pair<shift>(f[LK]);
                if constexpr (LK == 0) {
                    value[0] = v;
                } else {
                    value[0] = x * v;
                    value[1] = y * v;
                    value[2] = z * v;
                }
            } else {
#pragma unroll
                for (int ax = 0; ax < NCOMP; ++ax) {
                    ffloat v = moments[ax][0] * f[LK];
#pragma unroll
                    for (int n = 1; n <= LIJ; ++n) v += moments[ax][n] * f[n+LK];
                    value[ax] = unscale_dm_pair<M, shift>(v);
                }
            }
#pragma unroll
            for (int ax = 0; ax < NCOMP; ++ax) {
                if (far) far_value[ax] = value[ax];
                sum[b][ax] += far ? value[ax] * rk[4] : value[ax];
            }
            if (far) have_far = true;
        }
    }

#pragma unroll
    for (int b = 0; b < MAX_BATCH; ++b) {
        if (b >= nb) break;
        const int *bk = envs.bas + (k0 + b)*BAS_SLOTS;
        double scale_k = envs.env[bk[PTR_COEFF]];
        if constexpr (LK == 1) scale_k *= -0.5 / envs.env[bk[PTR_EXP]];
        int out_loc = envs.ao_loc[k0 + b] - envs.ao_loc[envs.nbas];
#pragma unroll
        for (int ax = 0; ax < NCOMP; ++ax) {
            double val = sum[b][ax];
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
 * @param[in]     center       [3] Orbital product center.
 * @param[in]     geom         Pair and shell geometry and split coefficients.
 */
template<int LIJ, int LK>
__device__ static inline void contract_aux_spd_batch_ffloat(
        const RysIntEnvVars &envs, const MDMatrix &jk, int p, int loc, int pair_stride,
        int k0, int k1, int aux_base, const double center[3], const PairGeometry &geom)
{
    constexpr int M = LIJ + LK;
    constexpr int shift = 32;
    constexpr float weight_scale = float(1ULL << shift);
    constexpr float threshold = boys_asymptotic_cutoff_3c_ffloat(M);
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
    // Only s and p shells combine a common far-field prefix across the warp.
    if constexpr (LK <= 1) {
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
            } else {
#pragma unroll
                for (int j = 0; j < 3; ++j) fweight[j] += kp[1] * coeff[(3-j)*stride];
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
            } else {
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

// Protect the low word of coefficients as small as 2^-96, even at low orders.
template<int M>
static constexpr int seed_shift_3c = M <= 4 ? 32 : ffloat_boys_shift(M);

/**
 * Build scaled ffloat seeds using the split powers stored in PairGeometry.
 * NEGATE supplies the odd auxiliary phase when the contraction omits it.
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
    constexpr float threshold = boys_asymptotic_cutoff_3c_ffloat(M);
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
 * Contract one d, f or g auxiliary shell with the orbital density. Each lane sums its
 * orbital pairs before the Cartesian transform and warp reduction.
 *
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        Read orbital Hermite density from jk.dm and add to Cartesian jk.vj.
 * @param[in]     p0        First orbital pair of the batch.
 * @param[in]     p1        Exclusive end of the orbital pair batch.
 * @param[in]     k         Auxiliary shell in the combined basis.
 * @param[in]     geom      Pair and shell geometry and split coefficients.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 */
template<int LIJ, int LK>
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
        double center[3];
#pragma unroll
        for (int d = 0; d < 3; ++d) center[d] = geom.data[p + d*geom.stride];
        int loc = pair_base + (p-p0);
        double x = center[0] - rk[0], y = center[1] - rk[1], z = center[2] - rk[2];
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
        }
    }
    const int *bk = envs.bas + k*BAS_SLOTS;
    double ck = envs.env[bk[PTR_COEFF]];
    constexpr int ncart = (LK+1)*(LK+2)/2;
    double v[ncart];
    if (geom.spherical) hermite_to_aux_cart_for_spherical<LK>(v, sum, envs.env[bk[PTR_EXP]]);
    else hermite_to_aux_cart<LK>(v, sum, envs.env[bk[PTR_EXP]]);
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
 *
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        Read auxiliary coefficients from jk.dm and add to orbital Hermite jk.vj.
 * @param[in]     p0        First orbital pair of the batch.
 * @param[in]     p1        Exclusive end of the orbital pair batch.
 * @param[in]     k0        First auxiliary shell in the combined basis.
 * @param[in]     k1        Exclusive end of the auxiliary shell batch.
 * @param[in]     geom      Pair and shell geometry and split coefficients.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 * @param[in]     aux_loc   Auxiliary Hermite offsets relative to envs.nbas.
 */
template<int LIJ, int LK>
__device__ static inline void contract_aux_spd_batch(RysIntEnvVars envs, MDMatrix jk,
        int p0, int p1, int k0, int k1, PairGeometry geom, int *pair_loc, int *aux_loc)
{
    setup_context();
    int pair_base = pair_loc[p0];
    int aux_base = aux_loc[k0-envs.nbas];
    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        double center[3];
#pragma unroll
        for (int d = 0; d < 3; ++d) center[d] = geom.data[p + d*geom.stride];
        int loc = pair_base + (p-p0);
        contract_aux_spd_batch_ffloat<LIJ, LK>(envs, jk, p, loc, p1-p0, k0, k1, aux_base, center, geom);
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
 * @param[in]     geom      Pair and shell geometry and split coefficients.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 * @param[in]     aux_loc   Auxiliary Hermite offsets relative to envs.nbas.
 */
template<int LIJ, int LK>
__device__ static inline void contract_aux_fg(RysIntEnvVars envs, MDMatrix jk,
        int p0, int p1, int k0, int k1, PairGeometry geom, int *pair_loc, int *aux_loc)
{
    setup_context();
    constexpr int M = LIJ + LK;
    constexpr HermiteComponents<LK> aux;
    int pair_base = pair_loc[p0];
    int aux_base = aux_loc[k0-envs.nbas];
    for (int p = p0 + threadIdx_x; p < p1; p += blockDim_x) {
        double center[3];
#pragma unroll
        for (int d = 0; d < 3; ++d) center[d] = geom.data[p + d*geom.stride];
        double sum[nf3(LIJ)] = {};
#pragma unroll 1
        for (int k = k0; k < k1; ++k) {
            const double *rk = geom.data + 7*(geom.stride + k - envs.nbas);
            double x = center[0] - rk[0], y = center[1] - rk[1], z = center[2] - rk[2];
            ffloat ff[M+1];
            ffloat xx = double_to_ffloat_fast(x);
            ffloat yy = double_to_ffloat_fast(y);
            ffloat zz = double_to_ffloat_fast(z);
            radial_seeds_3c<M,false>(ff, jk.boys[M], geom, p, rk, xx, yy, zz);
            const ffloat *coeff = geom.packed + aux_base + (k-k0);
            ffloat d[nf3(LK)] = {};
#pragma unroll
            for (int i = 0; i < nf3(LK); ++i) {
                Component a = aux.xyz[i];
                int degree = a.x+a.y+a.z;
                if (degree == LK || (!geom.spherical && (degree+LK)%2 == 0))
                    d[i] = coeff[i*(k1-k0)];
            }
            // The polynomial recurrence takes the displacement from target to source.
            ffloat v[nf3(LIJ)] = {};
            if (geom.spherical)
                contract_polynomial<LK,LIJ,ffloat,false,true>(v, d, ff, -xx, -yy, -zz);
            else
                contract_polynomial<LK,LIJ>(v, d, ff, -xx, -yy, -zz);
#pragma unroll
            for (int j = 0; j < nf3(LIJ); ++j)
                sum[j] += unscale_dm_pair<M,seed_shift_3c<M>>(v[j]);
        }
        int loc = pair_base + (p-p0);
#pragma unroll
        for (int i = 0; i < nf3(LIJ); ++i)
            atomicAdd(jk.vj+loc+i*(p1-p0), sum[i]);
    }
}

/**
 * Dispatch a full-range density contraction. LIJ = li + lj is the orbital
 * pair order and LK is the auxiliary shell order.
 *
 * @verbatim
 * LIJ    LK     Density kernel
 * 0-6    0-1    contract_dm_sp_batch (reuse density moments on one center)
 * 0-4    2-4    contract_dm_dfg (one auxiliary shell)
 * all other     general
 * @endverbatim
 *
 * @tparam LOW_ORDER_ONLY  The low-order grid handles LIJ <= 2 and LK <= 2.
 *                         The general grid excludes those specializations.
 *
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        Input coefficients in jk.dm and accumulated output in jk.vj.
 * @param[in]     lk        Auxiliary angular momentum.
 * @param[in]     offsets   Two adjacent offsets delimiting the current orbital pair batch.
 * @param[in]     k0        First auxiliary shell in the combined basis.
 * @param[in]     k1        Exclusive end of the auxiliary shell batch.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 * @param[in]     geom      Pair and shell geometry and split coefficients.
 * @return True for a handled or empty batch. False requests the general shared-memory recurrence.
 */
template<bool LOW_ORDER_ONLY>
__device__ static inline bool try_contract_dm(RysIntEnvVars envs, MDMatrix jk, int lk,
        int *offsets, int k0, int k1, int *pair_loc, PairGeometry geom)
{
    if (jk.omega != 0. || envs.bas[k0*BAS_SLOTS+NPRIM_OF] != 1) return false;
    int p0 = offsets[0];
    int p1 = offsets[1];
    if (p0 == p1) return true;
    // Prefix sums give the component count even with component-major storage.
    int size = pair_loc[p0+1] - pair_loc[p0];
#define CASE(I,K) case nf3(I)*10+K: \
        if constexpr (LOW_ORDER_ONLY == (I <= 2 && K <= 2)) { \
            if constexpr (K <= 1) \
                contract_dm_sp_batch<I,K>(envs, jk, p0, p1, k0, k1, geom, pair_loc); \
            else \
                contract_dm_dfg<I,K>(envs, jk, p0, p1, k0, geom, pair_loc); \
            return true; \
        } else return false
    switch (size*10+lk) {
    CASE(0,0); CASE(0,1); CASE(0,2); CASE(0,3); CASE(0,4);
    CASE(1,0); CASE(1,1); CASE(1,2); CASE(1,3); CASE(1,4);
    CASE(2,0); CASE(2,1); CASE(2,2); CASE(2,3); CASE(2,4);
    CASE(3,0); CASE(3,1); CASE(3,2); CASE(3,3); CASE(3,4);
    CASE(4,0); CASE(4,1); CASE(4,2); CASE(4,3); CASE(4,4);
    CASE(5,0); CASE(5,1);
    CASE(6,0); CASE(6,1);
    default: return false;
    }
#undef CASE
}

/**
 * Dispatch a full-range auxiliary vector contraction. The s/p/d batches
 * combine weighted radial seeds on one center before the Hermite recurrence.
 *
 * @verbatim
 * LIJ    LK     Auxiliary vector kernel
 * 0-4    0-2    contract_aux_spd_batch
 * 0-4    3-4    contract_aux_fg
 * 5      0-1    contract_aux_spd_batch
 * 6      0      contract_aux_spd_batch
 * all other     general
 * @endverbatim
 *
 * Both specializations use ffloat for the recurrence and accumulate in FP64.
 *
 * @tparam LOW_ORDER_ONLY  Restrict the low-order grid to LIJ <= 2 and LK <= 2.
 *                         The general grid also handles these when the grid is unsplit.
 *
 * @param[in]     envs      Sorted shell data and device pointers to basis parameters.
 * @param[in,out] jk        Input coefficients in jk.dm and accumulated output in jk.vj.
 * @param[in]     lk        Auxiliary angular momentum.
 * @param[in]     offsets   Two adjacent offsets delimiting the current orbital pair batch.
 * @param[in]     k0        First auxiliary shell in the combined basis.
 * @param[in]     k1        Exclusive end of the auxiliary shell batch.
 * @param[in]     pair_loc  Cumulative Hermite counts for the orbital pairs.
 * @param[in]     aux_loc   Auxiliary Hermite offsets relative to envs.nbas.
 * @param[in]     geom      Pair and shell geometry and split coefficients.
 * @return True for a handled or empty batch. False requests the general shared-memory recurrence.
 */
template<bool LOW_ORDER_ONLY>
__device__ static inline bool try_contract_auxvec(RysIntEnvVars envs, MDMatrix jk, int lk,
        int *offsets, int k0, int k1, int *pair_loc, int *aux_loc, PairGeometry geom)
{
    if (jk.omega != 0. || envs.bas[k0*BAS_SLOTS+NPRIM_OF] != 1) return false;
    int p0 = offsets[0];
    int p1 = offsets[1];
    if (p0 == p1) return true;
    // Prefix sums give the component count even with component-major storage.
    int size = pair_loc[p0+1] - pair_loc[p0];
#define CASE(I,K) case nf3(I)*10+K: \
        if constexpr (!LOW_ORDER_ONLY || (I <= 2 && K <= 2)) { \
            if constexpr (K <= 2) \
                contract_aux_spd_batch<I,K>(envs, jk, p0, p1, k0, k1, geom, pair_loc, aux_loc); \
            else \
                contract_aux_fg<I,K>(envs, jk, p0, p1, k0, k1, geom, pair_loc, aux_loc); \
            return true; \
        } else return false
    switch (size*10+lk) {
    CASE(0,0); CASE(0,1); CASE(0,2); CASE(0,3); CASE(0,4);
    CASE(1,0); CASE(1,1); CASE(1,2); CASE(1,3); CASE(1,4);
    CASE(2,0); CASE(2,1); CASE(2,2); CASE(2,3); CASE(2,4);
    CASE(3,0); CASE(3,1); CASE(3,2); CASE(3,3); CASE(3,4);
    CASE(4,0); CASE(4,1); CASE(4,2); CASE(4,3); CASE(4,4);
    CASE(5,0); CASE(5,1);
    CASE(6,0);
    default: return false;
    }
#undef CASE
}

/**
 * Assign one block to a pair batch and an auxiliary batch. The general grid uses the
 * shared-memory recurrence for cases try_contract_dm leaves unhandled.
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
 * @param[in]     geom              Pair and shell geometry and split coefficients.
 * @param[in]     kb0               First auxiliary batch in this grid, before reversing traversal.
 */
template<bool LOW_ORDER_ONLY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(LOW_ORDER_ONLY ? 80 : 255) static
#else
__global__ static
#endif
void contract_dm_mixed_kernel(RysIntEnvVars envs, MDMatrix jk,
                             int *shl_pair_offsets, int *ksh_offsets, uint32_t *bas_ij_idx,
                             int *pair_ij_loc, int *nsp_lookup, PairGeometry geom, int kb0)
{
    setup_context();
    int kb = gridDim_x - blockIdx_x - 1 + kb0;
    int ksh0 = ksh_offsets[kb];
    int ksh1 = ksh_offsets[kb+1];
    int lk = envs.bas[ANG_OF + ksh0*BAS_SLOTS];
    if (try_contract_dm<LOW_ORDER_ONLY>(
            envs, jk, lk, shl_pair_offsets + blockIdx_y, ksh0, ksh1,
            pair_ij_loc, geom)) return;
    if constexpr (!LOW_ORDER_ONLY) {
        contract_dm_general(envs, jk, shl_pair_offsets, bas_ij_idx, pair_ij_loc,
                            nsp_lookup, geom, lk, ksh0, ksh1);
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
 * @param[in]     geom              Pair and shell geometry and split coefficients.
 */
template<bool LOW_ORDER_ONLY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(LOW_ORDER_ONLY ? 96 : 255) static
#else
__global__ static
#endif
void contract_auxvec_mixed_kernel(RysIntEnvVars envs, MDMatrix jk,
                            int *shl_pair_offsets, int *ksh_offsets,
                            uint32_t *bas_ij_idx, int *pair_ij_loc,
                            int *aux_loc, int *nsp_lookup, PairGeometry geom)
{
    setup_context();
    int ksh_block_id = gridDim_y - blockIdx_y - 1;
    int ksh = ksh_offsets[ksh_block_id];
    int lk = envs.bas[ANG_OF + ksh*BAS_SLOTS];
    if (try_contract_auxvec<LOW_ORDER_ONLY>(
            envs, jk, lk, shl_pair_offsets + (gridDim_x - blockIdx_x - 1),
            ksh, ksh_offsets[ksh_block_id+1], pair_ij_loc, aux_loc, geom)) return;
    if constexpr (LOW_ORDER_ONLY) return;
    contract_auxvec_general(envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx,
                             pair_ij_loc, aux_loc, nsp_lookup, geom, lk);
}

// Split off the low orders to run without dynamic shared memory.
void launch_mixed_dm(RysIntEnvVars *envs, MDMatrix jk, PairGeometry geom,
                     int nbatches_shl_pair, int nbatches_ksh, int *shl_pair_offsets,
                     int *ksh_offsets, uint32_t *bas_ij_idx, int *pair_ij_loc,
                     int *nsp_lookup, int shm_size, int nij_low, int nk_low, cudaStream_t stream)
{
    auto threads = make_block(THREADS, 1);
    if (nij_low && nk_low) {
        auto blocks = make_grid(nk_low, nij_low);
        LAUNCH_KERNEL((contract_dm_mixed_kernel<true>), blocks, threads, 0, stream,
                    *envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, geom, 0);
    }
    if (nij_low && nk_low < nbatches_ksh) {
        auto blocks = make_grid(nbatches_ksh-nk_low, nij_low);
        LAUNCH_KERNEL((contract_dm_mixed_kernel<false>), blocks, threads, 0, stream,
                    *envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, geom, nk_low);
    }
    if (nbatches_shl_pair > nij_low) {
        cudaFuncSetAttribute((contract_dm_mixed_kernel<false>), cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
        auto blocks = make_grid(nbatches_ksh, nbatches_shl_pair-nij_low);
        LAUNCH_KERNEL((contract_dm_mixed_kernel<false>), blocks, threads, shm_size, stream,
                    *envs, jk, shl_pair_offsets+nij_low, ksh_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, geom, 0);
    }
}

void launch_mixed_auxvec(RysIntEnvVars *envs, MDMatrix jk, PairGeometry geom,
                         int nbatches_shl_pair, int nbatches_ksh, int *shl_pair_offsets,
                         int *ksh_offsets, uint32_t *bas_ij_idx, int *pair_ij_loc, int *aux_loc,
                         int *nsp_lookup, int shm_size, int nij_low, int nk_low, cudaStream_t stream)
{
    auto threads = make_block(THREADS, 1);
    if (nbatches_shl_pair > nij_low) {
        cudaFuncSetAttribute((contract_auxvec_mixed_kernel<false>), cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
        auto blocks = make_grid(nbatches_shl_pair-nij_low, nbatches_ksh);
        LAUNCH_KERNEL((contract_auxvec_mixed_kernel<false>), blocks, threads, shm_size, stream,
                        *envs, jk, shl_pair_offsets+nij_low, ksh_offsets, bas_ij_idx, pair_ij_loc,
                        aux_loc, nsp_lookup, geom);
    }
    if (nij_low && nbatches_ksh > nk_low) {
        auto blocks = make_grid(nij_low, nbatches_ksh-nk_low);
        LAUNCH_KERNEL((contract_auxvec_mixed_kernel<false>), blocks, threads, 0, stream,
                        *envs, jk, shl_pair_offsets, ksh_offsets+nk_low, bas_ij_idx, pair_ij_loc,
                        aux_loc, nsp_lookup, geom);
    }
    if (nij_low && nk_low) {
        auto blocks = make_grid(nij_low, nk_low);
        LAUNCH_KERNEL((contract_auxvec_mixed_kernel<true>), blocks, threads, 0, stream,
                        *envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc,
                        aux_loc, nsp_lookup, geom);
    }
}
