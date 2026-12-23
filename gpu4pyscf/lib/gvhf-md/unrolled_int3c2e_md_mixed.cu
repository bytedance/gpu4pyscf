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

// Mixed-precision (ij|P) contractions. See try_contract_low_order for the
// supported orders. Unsafe split coefficients still require FP64 arithmetic.
// Higher orders use the same shared-memory recurrence as the FP64 fallback.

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
template<int LIJ>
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
template<int LIJ>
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
        double center[5];
#pragma unroll
        for (int d = 0; d < 5; ++d) center[d] = geom.data[p + d*geom.stride];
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
            double f[M+1];
            widen_seeds_3c<M>(f, ff);
            double dm[nf3(LIJ)];
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) dm[i] = jk.dm[loc+i*(p1-p0)];
            if (geom.spherical) {
                if constexpr (LIJ <= 2) contract_dm_spherical<LIJ,LK>(sum, dm, f, x, y, z);
                else contract_polynomial<LIJ,LK,double,true,false>(sum, dm, f, x, y, z);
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
template<int LIJ, int LK>
__device__ static inline void contract_aux_spd(RysIntEnvVars envs, MDMatrix jk,
        int p0, int p1, int k0, int k1, PairGeometry geom, int *pair_loc, int *aux_loc)
{
    setup_context();
    constexpr bool ffloat_aux_spd = LIJ <= 4;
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
            ffloat ff[M+1];
            radial_seeds_3c<M,LK == 1>(ff, jk.boys[M], geom, p, rk,
                    double_to_ffloat_fast(x), double_to_ffloat_fast(y),
                    double_to_ffloat_fast(z));
            widen_seeds_3c<M>(f, ff);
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
template<int LIJ, int LK>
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
template<bool DM, bool LOW_ORDER_ONLY>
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
        if constexpr ((!DM && !LOW_ORDER_ONLY) || LOW_ORDER_ONLY == (I <= 2 && K <= 2)) { \
            if constexpr (DM) { \
                if constexpr (I >= 5) return false; \
                else if constexpr (K == 0) \
                    contract_dm_s_batch<I>(envs, jk, p0, p1, k0, k1, geom, pair_loc); \
                else if constexpr (K == 1) \
                    contract_dm_p_batch<I>(envs, jk, p0, p1, k0, k1, geom, pair_loc); \
                else \
                    contract_dm_dfg<I,K>(envs, jk, p0, p1, k0, geom, pair_loc); \
            } else if constexpr (K <= 2) { \
                contract_aux_spd<I,K>(envs, jk, p0, p1, k0, k1, geom, pair_loc, aux_loc); \
            } else { \
                contract_aux_fg<I,K>(envs, jk, p0, p1, k0, k1, geom, pair_loc, aux_loc); \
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
    if (try_contract_low_order<true,LOW_ORDER_ONLY>(
            envs, jk, lk, shl_pair_offsets + blockIdx_y, ksh0, ksh1,
            pair_ij_loc, nullptr, geom)) return;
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
 * @param[in]     geom              Pair and shell geometry, optional exponent cache and split
 *                                  coefficients.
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
    if (try_contract_low_order<false,LOW_ORDER_ONLY>(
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
                     int *nsp_lookup, int shm_size, int nshort, int nk_low, cudaStream_t stream)
{
    auto threads = make_block(THREADS, 1);
    if (nshort && nk_low) {
        auto blocks = make_grid(nk_low, nshort);
        LAUNCH_KERNEL((contract_dm_mixed_kernel<true>), blocks, threads, 0, stream,
                    *envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, geom, 0);
    }
    if (nshort && nk_low < nbatches_ksh) {
        auto blocks = make_grid(nbatches_ksh-nk_low, nshort);
        LAUNCH_KERNEL((contract_dm_mixed_kernel<false>), blocks, threads, 0, stream,
                    *envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, geom, nk_low);
    }
    if (nbatches_shl_pair > nshort) {
        if (shm_size > 0) {
            cudaFuncSetAttribute((contract_dm_mixed_kernel<false>), cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
        }
        auto blocks = make_grid(nbatches_ksh, nbatches_shl_pair-nshort);
        LAUNCH_KERNEL((contract_dm_mixed_kernel<false>), blocks, threads, shm_size, stream,
                    *envs, jk, shl_pair_offsets+nshort, ksh_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, geom, 0);
    }
}

void launch_mixed_auxvec(RysIntEnvVars *envs, MDMatrix jk, PairGeometry geom,
                         int nbatches_shl_pair, int nbatches_ksh, int *shl_pair_offsets,
                         int *ksh_offsets, uint32_t *bas_ij_idx, int *pair_ij_loc, int *aux_loc,
                         int *nsp_lookup, int shm_size, int nshort, int nk_low, cudaStream_t stream)
{
    auto threads = make_block(THREADS, 1);
    if (nbatches_shl_pair > nshort) {
        if (shm_size > 0) {
            cudaFuncSetAttribute((contract_auxvec_mixed_kernel<false>), cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
        }
        auto blocks = make_grid(nbatches_shl_pair-nshort, nbatches_ksh);
        LAUNCH_KERNEL((contract_auxvec_mixed_kernel<false>), blocks, threads, shm_size, stream,
                        *envs, jk, shl_pair_offsets+nshort, ksh_offsets, bas_ij_idx, pair_ij_loc,
                        aux_loc, nsp_lookup, geom);
    }
    if (nshort && nbatches_ksh > nk_low) {
        auto blocks = make_grid(nshort, nbatches_ksh-nk_low);
        LAUNCH_KERNEL((contract_auxvec_mixed_kernel<false>), blocks, threads, 0, stream,
                        *envs, jk, shl_pair_offsets, ksh_offsets+nk_low, bas_ij_idx, pair_ij_loc,
                        aux_loc, nsp_lookup, geom);
    }
    if (nshort && nk_low) {
        auto blocks = make_grid(nshort, nk_low);
        LAUNCH_KERNEL((contract_auxvec_mixed_kernel<true>), blocks, threads, 0, stream,
                        *envs, jk, shl_pair_offsets, ksh_offsets, bas_ij_idx, pair_ij_loc,
                        aux_loc, nsp_lookup, geom);
    }
}
