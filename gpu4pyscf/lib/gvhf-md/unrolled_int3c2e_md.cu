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

// Non-RDC specialized 3c2e McMurchie-Davidson J-engine contractions (omega == 0, ctr == 1, M < 10):
// - Per-(LIJ, LK) specialized kernels compiled with CUDA_SEPARABLE_COMPILATION OFF (zero RDC stack frames)
// - H28: Register-resident geometry & accumulators (zero inner-loop barriers/shuffles/atomics!)
// - H30: Pair weights w_ij = 2*pi^(5/2)*u_ij^(3/2) and aux weights w_k = v_k^(3/2) factored out of inner loops
// - H3 + H20/H33 + H24: Fast PTX rsqrt.approx.ftz.f64 + __ldg Boys Taylor loads + zero _theta_cache L2 thrashing
// - Exact Far-Field Atom-Multipole Collapse: all aux shells on atom A collapse to O(1) when rr >= T_cut*(u_p + vmax_A)
// - Factorized O(M^3) 1D-Hermite separable contractions covering LIJ = 5, 6 up to M < 10 with zero spills
// - H39: 4-stream LPT concurrent task dispatch across independent (LIJ, LK) groups

#include <stdint.h>
#include <stdio.h>
#include "warp_size.h"
#include "gvhf-md/boys_mixed.cuh"
#include "gvhf-md/md_j_1dm_sep.cuh"

#if WARP_SIZE == 64
#define MD3C_WARP_MASK 0xffffffffffffffffULL
#else
#define MD3C_WARP_MASK 0xffffffffU
#endif

namespace md_3c2e {

constexpr int THREADS_3C = 128;
constexpr int NWARPS_3C = THREADS_3C / WARP_SIZE;
constexpr double HALF_SQRT_PI = 0.88622692545275801365;

__device__ __forceinline__ static constexpr double boys_asymp_cut_f64(int m)
{
    constexpr double cuts[10] = {36., 40., 44., 47., 50., 52., 55., 57., 60., 62.};
    return cuts[m];
}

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

template<int M>
__device__ __forceinline__ static void boys_near_3c_f64(
    const BoysTaylor *tables, double (&out)[M + 1], double inv_theta, double rr)
{
    static_assert(M >= 0 && M < 10, "boys_near_3c_f64 supports M < 10");
    double arg_inv = fmax(inv_theta, rr * (1.0 / MD_J_BOYS_T_CAP));
    double sqrt_theta = rsqrt_f64_nr(arg_inv);
    double theta = sqrt_theta * sqrt_theta;
    double t = theta * rr;
    {
        const BoysTaylor &table = tables[M];
        int bi = (int)(32.0 * t);
        double h = (bi * 0.03125f + 0.015625f) - t;
        constexpr double coeff[7] = {
            1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0
        };
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
        float4 tail4 = __ldg(reinterpret_cast<const float4 *>(&table.tail[bi]));
        float fh = tail4.y + (float)h * (tail4.z + (float)h * tail4.w);
        float eh = (float)coeff[4] + (float)h * ((float)coeff[5] + (float)h * (float)coeff[6]);
        double fv = fh;
        double ev = eh;
#pragma unroll
        for (int n = 3; n >= 0; --n) {
            fv = __ldg(&table.c[n][bi]) + h * fv;
            ev = coeff[n] + h * ev;
        }
        ev *= __ldg(&table.exp_half[bi]);
#else
        auto tail = table.tail[bi];
        float fh = tail.c[1] + (float)h * (tail.c[2] + (float)h * tail.c[3]);
        float eh = (float)coeff[4] + (float)h * ((float)coeff[5] + (float)h * (float)coeff[6]);
        double fv = fh;
        double ev = eh;
#pragma unroll
        for (int n = 3; n >= 0; --n) {
            fv = table.c[n][bi] + h * fv;
            ev = coeff[n] + h * ev;
        }
        ev *= table.exp_half[bi];
#endif
        out[M] = fv;
#pragma unroll
        for (int n = M - 1; n >= 0; --n) {
            fv = fma(t, fv, ev) * (1.0 / (n + 0.5));
            out[n] = fv;
        }
    }
    double fac = sqrt_theta;
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        out[n] *= fac;
        fac *= -2.0 * theta;
    }
}

__device__ static constexpr int d_seed_row(int j, int k)
{
    int lo = j < k ? j : k;
    int hi = j < k ? k : j;
    return lo == 0 ? 1 + hi : lo == 1 ? 3 + hi : 6;
}

template<int L, class T>
__device__ __forceinline__ static void contract_p_3c(
    T *sum, const T seeds[3][L + 1], T x, T y, T z,
    const T *trace = nullptr, bool half_without_trace = false)
{
    T v[L + 1];
#pragma unroll
    for (int n = 0; n <= L; ++n) {
        v[n] = x * seeds[0][n] + y * seeds[1][n] + z * seeds[2][n];
        if (trace) v[n] = T(0.5) * v[n] + trace[n];
        else if (half_without_trace) v[n] = T(0.5) * v[n];
    }
    hermite_R<L>(sum, v, x, y, z);
    if constexpr (L > 0) {
        constexpr HermiteComponents<L - 1> terms;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            T r[nf3(L - 1)];
            hermite_R<L - 1>(r, seeds[j], x, y, z);
#pragma unroll
            for (int i = 0; i < nf3(L - 1); ++i) {
                Component a = terms.xyz[i];
                int q = addr<L>(a.x + (j == 0), a.y + (j == 1), a.z + (j == 2));
                sum[q] += T(1 + (j == 0 ? a.x : j == 1 ? a.y : a.z)) * r[i];
            }
        }
    }
}

template<int L, class T>
__device__ __forceinline__ static void contract_d_compact_3c(
    T *sum, const T seeds[7][L + 1], T x, T y, T z, bool sph = false)
{
    T xyz[3] = {x, y, z};
    T g[3][L + 1] = {};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
#pragma unroll
            for (int n = 0; n <= L; ++n)
                g[j][n] += T(1 + (j == k)) * xyz[k] * seeds[d_seed_row(j, k)][n];
        }
    }
    contract_p_3c<L>(sum, g, x, y, z, sph ? nullptr : seeds[0], sph);
    if constexpr (L >= 2) {
        constexpr HermiteComponents<L - 2> terms;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
#pragma unroll
            for (int k = j; k < 3; ++k) {
                T r[nf3(L - 2)];
                hermite_R<L - 2>(r, seeds[d_seed_row(j, k)], x, y, z);
#pragma unroll
                for (int i = 0; i < nf3(L - 2); ++i) {
                    Component a = terms.xyz[i];
                    int q = addr<L>(a.x + (j == 0) + (k == 0), a.y + (j == 1) + (k == 1), a.z + (j == 2) + (k == 2));
                    int u = 1 + (j == 0 ? a.x : j == 1 ? a.y : a.z);
                    int v = 1 + (k == 0 ? a.x : k == 1 ? a.y : a.z) + (k == j);
                    sum[q] += T(u * v) * r[i];
                }
            }
        }
    }
}

template<int L, int LK, int I_START, int I_LEN, int NROWS>
__device__ __forceinline__ static void flush_spd_seeds_slice(
    double (&vj_slice)[I_LEN], const double seeds[NROWS][L + 1],
    double x, double y, double z, bool sph)
{
    double tmp[nf3(L)] = {};
    if constexpr (LK == 0) {
        hermite_R<L>(tmp, seeds[0], x, y, z);
    } else if constexpr (LK == 1) {
        contract_p_3c<L>(tmp, seeds, x, y, z);
    } else {
        contract_d_compact_3c<L>(tmp, seeds, x, y, z, sph);
    }
#pragma unroll
    for (int i = 0; i < I_LEN; ++i) {
        vj_slice[i] += tmp[I_START + i];
    }
}

template<int L, int K, class T>
__device__ __forceinline__ static void aux_moments_sph_3c(
    T *sum, const T *d, const T *f, T x, T y, T z)
{
    constexpr HermiteComponents<K> terms;
    T p[3] = {x, y, z};
    T mon[nf3(K)];
    mon[0] = T(1);
#pragma unroll
    for (int i = 1; i < nf3(K); ++i) {
        Component b = terms.xyz[i];
        int j = b.x ? 0 : b.y ? 1 : 2;
        int h = addr<K>(b.x - (j == 0), b.y - (j == 1), b.z - (j == 2));
        mon[i] = p[j] * mon[h];
    }
    T v = T(0), grad[3] = {};
#pragma unroll
    for (int i = 0; i < nf3(K); ++i) {
        Component b = terms.xyz[i];
        if (b.x + b.y + b.z != K) continue;
        v += d[i] * mon[i];
        if constexpr (L == 1) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                int k = j == 0 ? b.x : j == 1 ? b.y : b.z;
                if (!k) continue;
                int h = addr<K>(b.x - (j == 0), b.y - (j == 1), b.z - (j == 2));
                grad[j] += T(k) * d[i] * mon[h];
            }
        }
    }
    constexpr int sign = (K % 2) ? -1 : 1;
    sum[0] += T(sign) * (v * f[K]);
    if constexpr (L == 1) {
#pragma unroll
        for (int j = 0; j < 3; ++j) sum[3 - j] += T(sign) * (p[j] * (v * f[K + 1]) + grad[j] * f[K]);
    }
}

template<int L, int K, class T>
__device__ __forceinline__ static void spherical_dm_3c(
    T *sum, const T *d, const T *f, T x, T y, T z)
{
    constexpr HermiteComponents<K> terms;
    T r[nf3(K)], v[nf3(K)], g[3][nf3(K)];
    T xyz[3] = {x, y, z};
    r[0] = T(1);
    v[0] = d[0] * f[K];
    if constexpr (L >= 1) {
        T first = T(0), second = T(0);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            T linear = d[derivative<L>(j)];
            g[j][0] = linear * f[K];
            if constexpr (L == 2) {
                T h = T(0);
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    h += T(1 + (k == j)) * d[derivative<2>(j, k)] * xyz[k];
                g[j][0] += h * f[K + 1];
                first += d[derivative<2>(j, j)];
                second += xyz[j] * h;
            }
            first += xyz[j] * linear;
        }
        v[0] += first * f[K + 1];
        if constexpr (L == 2) v[0] += T(0.5) * second * f[K + 2];
    }
#pragma unroll
    for (int i = 1; i < nf3(K); ++i) {
        Component a = terms.xyz[i];
        int j = a.x ? 0 : a.y ? 1 : 2;
        int h = addr<K>(a.x - (j == 0), a.y - (j == 1), a.z - (j == 2));
        r[i] = xyz[j] * r[h];
        v[i] = xyz[j] * v[h];
        if constexpr (L == 1) v[i] += g[j][0] * r[h];
        if constexpr (L == 2) {
            v[i] += g[j][h];
#pragma unroll
            for (int k = 0; k < 3; ++k)
                g[k][i] = xyz[j] * g[k][h] + T(1 + (j == k)) * d[derivative<2>(j, k)] * f[K] * r[h];
        }
        if (a.x + a.y + a.z == K) {
            if constexpr (K % 2) sum[i] -= v[i];
            else sum[i] += v[i];
        }
    }
}

__device__ __forceinline__ static int addr_rt(int L, int t, int u, int v)
{
    int rem = L - t;
    int t_off = ((L + 1) * (L + 2) * (L + 3) - (rem + 1) * (rem + 2) * (rem + 3)) / 6;
    int u_off = u * (2 * rem + 3 - u) / 2;
    return t_off + u_off + v;
}

template<int L, class T>
__device__ __forceinline__ static void dm_radial_moments_3c(
    T (&m)[L + 1], const T *d, int s, T x, T y, T z)
{
    if constexpr (L == 0) {
        m[0] = d[0];
    } else if constexpr (L == 1) {
        m[0] = d[0 * s];
        m[1] = x * d[3 * s] + y * d[2 * s] + z * d[1 * s];
    } else if constexpr (L == 2) {
        m[0] = d[0 * s];
        m[1] = x * d[6 * s] + y * d[3 * s] + (z * d[1 * s] + d[2 * s] + d[5 * s] + d[9 * s]);
        m[2] = x * (x * d[9 * s] + y * d[8 * s] + z * d[7 * s]) + y * (y * d[5 * s] + z * d[4 * s]) + z * (z * d[2 * s]);
    } else if constexpr (L == 3) {
        m[0] = d[0 * s];
        m[1] = x * d[10 * s] + y * d[4 * s] + (z * d[1 * s] + d[2 * s] + d[7 * s] + d[16 * s]);
        m[2] = x * (x * d[16 * s] + y * d[13 * s] + (z * d[11 * s] + (d[12 * s] + d[15 * s] + 3 * d[19 * s])))
             + y * (y * d[7 * s] + (z * d[5 * s] + (d[6 * s] + d[18 * s] + 3 * d[9 * s])))
             + z * (z * d[2 * s] + (d[8 * s] + d[17 * s] + 3 * d[3 * s]));
        m[3] = x * (x * (x * d[19 * s] + y * d[18 * s] + z * d[17 * s]) + y * (y * d[15 * s] + z * d[14 * s]) + z * (z * d[12 * s]))
             + y * (y * (y * d[9 * s] + z * d[8 * s]) + z * (z * d[6 * s])) + z * (z * (z * d[3 * s]));
    } else if constexpr (L == 4) {
        m[0] = d[0 * s];
        m[1] = x * d[15 * s] + y * d[5 * s] + (z * d[1 * s] + d[2 * s] + d[9 * s] + d[25 * s]);
        m[2] = x * (x * d[25 * s] + y * d[19 * s] + (z * d[16 * s] + (d[17 * s] + d[22 * s] + 3 * d[31 * s])))
             + y * (y * d[9 * s] + (z * d[6 * s] + (d[7 * s] + d[28 * s] + 3 * d[12 * s])))
             + (z * (z * d[2 * s] + (d[10 * s] + d[26 * s] + 3 * d[3 * s])) + (d[11 * s] + d[27 * s] + d[30 * s] + 3 * (d[4 * s] + d[14 * s] + d[34 * s])));
        m[3] = x * (x * (x * d[31 * s] + y * d[28 * s] + (z * d[26 * s] + (d[27 * s] + d[30 * s] + 6 * d[34 * s]))) + y * (y * d[22 * s] + (z * d[20 * s] + (d[21 * s] + 3 * (d[24 * s] + d[33 * s])))) + z * (z * d[17 * s] + (d[23 * s] + 3 * (d[18 * s] + d[32 * s]))))
             + y * (y * (y * d[12 * s] + (z * d[10 * s] + (d[11 * s] + d[30 * s] + 6 * d[14 * s]))) + z * (z * d[7 * s] + (d[29 * s] + 3 * (d[8 * s] + d[13 * s]))))
             + z * (z * (z * d[3 * s] + (d[11 * s] + d[27 * s] + 6 * d[4 * s])));
        m[4] = x * (x * (x * (x * d[34 * s] + y * d[33 * s] + z * d[32 * s]) + y * (y * d[30 * s] + z * d[29 * s]) + z * (z * d[27 * s])) + y * (y * (y * d[24 * s] + z * d[23 * s]) + z * (z * d[21 * s])) + z * (z * (z * d[18 * s])))
             + y * (y * (y * (y * d[14 * s] + z * d[13 * s]) + z * (z * d[11 * s])) + z * (z * (z * d[8 * s])))
             + z * (z * (z * (z * d[4 * s])));
    } else {
#pragma unroll
        for (int n = 0; n <= L; ++n) m[n] = T(0);
        T hx[L + 1][L / 2 + 1] = {};
        T hy[L + 1][L / 2 + 1] = {};
        T hz[L + 1][L / 2 + 1] = {};
        hx[0][0] = T(1); hy[0][0] = T(1); hz[0][0] = T(1);
        hx[1][0] = x;    hy[1][0] = y;    hz[1][0] = z;
#pragma unroll
        for (int p = 2; p <= L; ++p) {
#pragma unroll
            for (int a = 0; a <= p / 2; ++a) {
                if (a <= (p - 1) / 2) {
                    hx[p][a] += x * hx[p - 1][a];
                    hy[p][a] += y * hy[p - 1][a];
                    hz[p][a] += z * hz[p - 1][a];
                }
                if (a >= 1 && (a - 1) <= (p - 2) / 2) {
                    hx[p][a] += T(p - 1) * hx[p - 2][a - 1];
                    hy[p][a] += T(p - 1) * hy[p - 2][a - 1];
                    hz[p][a] += T(p - 1) * hz[p - 2][a - 1];
                }
            }
        }
        int idx = 0;
#pragma unroll 1
        for (int t = 0; t <= L; ++t) {
            T my[L + 1] = {};
#pragma unroll 1
            for (int u = 0; u <= L - t; ++u) {
                T mz[L + 1] = {};
                int vmax = L - t - u;
                for (int v = 0; v <= vmax; ++v, ++idx) {
                    T dv = d[idx * s];
                    for (int c = 0; c <= v / 2; ++c) mz[v - c] += dv * hz[v][c];
                }
                for (int b = 0; b <= u / 2; ++b) {
                    T cy = hy[u][b];
                    int ub = u - b;
                    for (int qz = 0; qz <= vmax; ++qz) my[ub + qz] += cy * mz[qz];
                }
            }
            for (int a = 0; a <= t / 2; ++a) {
                T cx = hx[t][a];
                int ta = t - a;
                for (int qyz = 0; qyz <= L - t; ++qyz) m[ta + qyz] += cx * my[qyz];
            }
        }
    }
}

template<int L, class T>
__device__ __forceinline__ static void dm_p_moments_3c(
    T (&pm)[3][L + 1], const T *d, int s, T x, T y, T z)
{
    T m[L + 1];
    dm_radial_moments_3c<L>(m, d, s, x, y, z);
    T xyz[3] = {x, y, z};
#pragma unroll
    for (int ax = 0; ax < 3; ++ax) {
#pragma unroll
        for (int n = 0; n <= L; ++n) pm[ax][n] = xyz[ax] * m[n];
    }
    if constexpr (L >= 1) {
        constexpr HermiteComponents<L - 1> prev;
#pragma unroll 1
        for (int ax = 0; ax < 3; ++ax) {
            T d_shift[nf3(L - 1)];
            for (int i = 0; i < nf3(L - 1); ++i) {
                Component b = prev.xyz[i];
                int deg = (ax == 0 ? b.x : ax == 1 ? b.y : b.z) + 1;
                int idx = addr_rt(L, b.x + (ax == 0), b.y + (ax == 1), b.z + (ax == 2));
                d_shift[i] = T(deg) * d[idx * s];
            }
            T g[L];
            dm_radial_moments_3c<L - 1>(g, d_shift, 1, x, y, z);
#pragma unroll
            for (int n = 0; n < L; ++n) pm[ax][n] += g[n];
        }
    }
}

template<int L, int K>
__device__ static void sep1d_dm_3c_f64(
    double *out_rt, const double *d_ptr, int d_stride, double w_p,
    const double *B, double xpq, double ypq, double zpq, bool sph)
{
    constexpr int M = L + K;
    double hx[M + 1][M / 2 + 1] = {};
    double hy[M + 1][M / 2 + 1] = {};
    double hz[M + 1][M / 2 + 1] = {};
    hx[0][0] = 1.; hy[0][0] = 1.; hz[0][0] = 1.;
    hx[1][0] = xpq; hy[1][0] = ypq; hz[1][0] = zpq;
#pragma unroll
    for (int p = 2; p <= M; ++p) {
#pragma unroll
        for (int a = 0; a <= p / 2; ++a) {
            if (a <= (p - 1) / 2) {
                hx[p][a] += xpq * hx[p - 1][a];
                hy[p][a] += ypq * hy[p - 1][a];
                hz[p][a] += zpq * hz[p - 1][a];
            }
            if (a >= 1 && (a - 1) <= (p - 2) / 2) {
                hx[p][a] += double(p - 1) * hx[p - 2][a - 1];
                hy[p][a] += double(p - 1) * hy[p - 2][a - 1];
                hz[p][a] += double(p - 1) * hz[p - 2][a - 1];
            }
        }
    }

    double w_signed = ((K & 1) != 0) ? -w_p : w_p;
#pragma unroll 1
    for (int P = 0; P <= M; ++P) {
        int s_max_x = M - P;
        double Bx[M + 1];
        for (int s = 0; s <= s_max_x; ++s) {
            double acc = 0.;
            for (int a = 0; a <= P / 2; ++a) acc += hx[P][a] * B[P - a + s];
            Bx[s] = acc;
        }
        int e_lo = (P - L > 0) ? (P - L) : 0;
        int e_hi = (P < K) ? P : K;
        if (e_lo > e_hi) continue;

#pragma unroll 1
        for (int Q = 0; Q <= s_max_x; ++Q) {
            if (Q - L > K) continue;
            int r_max = M - P - Q;
            double Bxy[M + 1];
            for (int s = 0; s <= r_max; ++s) {
                double acc = 0.;
                for (int b = 0; b <= Q / 2; ++b) acc += hy[Q][b] * Bx[Q - b + s];
                Bxy[s] = acc;
            }
            double R_r[M + 1];
            for (int R = 0; R <= r_max; ++R) {
                double acc = 0.;
                for (int c = 0; c <= R / 2; ++c) acc += hz[R][c] * Bxy[R - c];
                R_r[R] = acc;
            }

            for (int E = e_lo; E <= e_hi; ++E) {
                int T = P - E;
                int f_lo = (Q - (L - T) > 0) ? (Q - (L - T)) : 0;
                int f_hi = (Q < K - E) ? Q : (K - E);
                for (int F = f_lo; F <= f_hi; ++F) {
                    int U = Q - F;
                    int v_max = L - T - U;
                    int g_max = K - E - F;
                    int i_base = addr_rt(L, T, U, 0);
                    int k_base = addr_rt(K, E, F, 0);
                    int g_lo = sph ? g_max : ((E + F + K) & 1);
                    for (int V = 0; V <= v_max; ++V) {
                        double dv = __ldg(d_ptr + (i_base + V) * d_stride) * w_signed;
                        for (int G = g_lo; G <= g_max; G += 2) {
                            out_rt[k_base + G] += dv * R_r[V + G];
                        }
                    }
                }
            }
        }
    }
}

template<int L, int K, int I_LEN>
__device__ static void sep1d_aux_slice_3c_f64(
    double (&vij)[I_LEN], int i_start, const double *c_src,
    const double *B, double xpq, double ypq, double zpq, bool sph)
{
    constexpr int M = L + K;
    double hx[M + 1][M / 2 + 1] = {};
    double hy[M + 1][M / 2 + 1] = {};
    double hz[M + 1][M / 2 + 1] = {};
    hx[0][0] = 1.; hy[0][0] = 1.; hz[0][0] = 1.;
    hx[1][0] = xpq; hy[1][0] = ypq; hz[1][0] = zpq;
#pragma unroll
    for (int p = 2; p <= M; ++p) {
#pragma unroll
        for (int a = 0; a <= p / 2; ++a) {
            if (a <= (p - 1) / 2) {
                hx[p][a] += xpq * hx[p - 1][a];
                hy[p][a] += ypq * hy[p - 1][a];
                hz[p][a] += zpq * hz[p - 1][a];
            }
            if (a >= 1 && (a - 1) <= (p - 2) / 2) {
                hx[p][a] += double(p - 1) * hx[p - 2][a - 1];
                hy[p][a] += double(p - 1) * hy[p - 2][a - 1];
                hz[p][a] += double(p - 1) * hz[p - 2][a - 1];
            }
        }
    }

    int i_end = i_start + I_LEN;
#pragma unroll 1
    for (int P = 0; P <= M; ++P) {
        int e_lo = (P - L > 0) ? (P - L) : 0;
        int e_hi = (P < K) ? P : K;
        if (e_lo > e_hi) continue;
        int t_min = P - e_hi;
        int t_max = P - e_lo;
        if (addr_rt(L, t_min, 0, 0) >= i_end) continue;
        if (addr_rt(L, t_max + 1, 0, 0) <= i_start) continue;

        int s_max_x = M - P;
        double Bx[M + 1];
        for (int s = 0; s <= s_max_x; ++s) {
            double acc = 0.;
            for (int a = 0; a <= P / 2; ++a) acc += hx[P][a] * B[P - a + s];
            Bx[s] = acc;
        }

#pragma unroll 1
        for (int Q = 0; Q <= s_max_x; ++Q) {
            if (Q - L > K) continue;
            int r_max = M - P - Q;
            double Bxy[M + 1];
            for (int s = 0; s <= r_max; ++s) {
                double acc = 0.;
                for (int b = 0; b <= Q / 2; ++b) acc += hy[Q][b] * Bx[Q - b + s];
                Bxy[s] = acc;
            }
            double R_r[M + 1];
            for (int R = 0; R <= r_max; ++R) {
                double acc = 0.;
                for (int c = 0; c <= R / 2; ++c) acc += hz[R][c] * Bxy[R - c];
                R_r[R] = acc;
            }

            for (int E = e_lo; E <= e_hi; ++E) {
                int T = P - E;
                int f_lo = (Q - (L - T) > 0) ? (Q - (L - T)) : 0;
                int f_hi = (Q < K - E) ? Q : (K - E);
                for (int F = f_lo; F <= f_hi; ++F) {
                    int U = Q - F;
                    int v_max = L - T - U;
                    int i_base = addr_rt(L, T, U, 0);
                    if (i_base + v_max < i_start || i_base >= i_end) continue;
                    int g_max = K - E - F;
                    int k_base = addr_rt(K, E, F, 0);
                    int g_lo = sph ? g_max : ((E + F + K) & 1);
                    int v_lo = (i_start > i_base) ? (i_start - i_base) : 0;
                    int v_hi = (i_end - 1 - i_base < v_max) ? (i_end - 1 - i_base) : v_max;
                    for (int G = g_lo; G <= g_max; G += 2) {
                        double dk = c_src[k_base + G];
                        if (dk == 0.0) continue;
                        for (int V = v_lo; V <= v_hi; ++V) {
                            vij[i_base + V - i_start] += dk * R_r[V + G];
                        }
                    }
                }
            }
        }
    }
}

template <int L> __device__ __forceinline__ static
void dot_Et_3c(double *out, const double *Rt, double ai)
{
    double aa[L + 1];
    aa[0] = .5 / ai;
#pragma unroll
    for (int n = 1; n < L; n++) aa[n] = aa[n - 1] * aa[0];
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
    }
}

template <int L> __device__ __forceinline__ static
void dot_Et_top_3c(double *out, const double *Rt, double ai)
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

// ============================================================================
// 1. Specialized Non-RDC contract_int3c2e_auxvec FP64 Kernel (M < 10, omega == 0)
// ============================================================================
template<int LIJ, int LK>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(((LIJ <= 2 && LK <= 2) || (LIJ <= 3 && LK <= 1)) ? 128 : 255) static
#else
__global__ static
#endif
void md_3c2e_auxvec_f64_kernel(
    double *vj_xyz, const double *aux_xyz, const int *aux_xyz_loc,
    const BoysTaylor *boys,
    const double *pair_geom, int npairs_tot,
    const int4 *pair_tiles, int n_pair_tiles,
    const double4 *atom_xyzm, const int2 *atom_srange,
    int atom_start_all, int n_atoms_all,
    const double2 *aux_vw,
    int spherical)
{
    static_assert(LIJ + LK < 10 && LK <= 4, "md_3c2e_auxvec_f64_kernel supports M < 10, LK <= 4");
    setup_context();
    constexpr int M = LIJ + LK;
    constexpr double threshold = boys_asymp_cut_f64(M);
    constexpr int NROWS = (LK == 0) ? 1 : (LK == 1) ? 3 : (LK == 2) ? 7 : nf3(LK);
    constexpr int STAGE_ATOMS = (LK <= 1) ? 24 : (LK == 2) ? 16 : 8;
    constexpr int STAGE_SHELLS = (LK == 0) ? 192 : (LK == 1) ? 144 : (LK == 2) ? 96 : 32;

    int tile_idx = blockIdx_x;
    if (tile_idx >= n_pair_tiles) return;
    int k_splits = gridDim_y;
    int k_bid = blockIdx_y;
    int atoms_per_split = (n_atoms_all + k_splits - 1) / k_splits;
    int a_begin = atom_start_all + k_bid * atoms_per_split;
    int a_end = atom_start_all + min(n_atoms_all, (k_bid + 1) * atoms_per_split);
    if (a_begin >= a_end) return;

    int tx = threadIdx_x;
    int4 pt = pair_tiles[tile_idx];
    int chunk_p0 = pt.x;
    int chunk_p1 = pt.y;
    int chunk_loc0 = pt.z;
    int sub_off = pt.w;
    int chunk_stride = chunk_p1 - chunk_p0;
    int p = chunk_p0 + sub_off + tx;
    bool valid_p = (p < chunk_p1);
    int p_safe = valid_p ? p : chunk_p0;

    double px = pair_geom[p_safe + 0 * (size_t)npairs_tot];
    double py = pair_geom[p_safe + 1 * (size_t)npairs_tot];
    double pz = pair_geom[p_safe + 2 * (size_t)npairs_tot];
    double u_p = pair_geom[p_safe + 3 * (size_t)npairs_tot];
    double w_p = valid_p ? pair_geom[p_safe + 4 * (size_t)npairs_tot] : 0.0;
    bool sph = (spherical != 0);

    __shared__ double4 sh_atom_xyzm[STAGE_ATOMS];
    __shared__ int2    sh_atom_sr[STAGE_ATOMS];
    __shared__ double  sh_atom_c[STAGE_ATOMS][NROWS];
    __shared__ double  sh_v[STAGE_SHELLS];
    __shared__ double  sh_c[STAGE_SHELLS][NROWS];

    auto load_shell_row = [&](double *dst, int s_global, bool neg_odd) {
        const double *rt = aux_xyz + aux_xyz_loc[s_global];
        double ws = aux_vw[s_global].y;
        if (neg_odd) ws = -ws;
        if constexpr (LK == 0) {
            dst[0] = ws * rt[0];
        } else if constexpr (LK == 1) {
            dst[0] = -ws * rt[3];
            dst[1] = -ws * rt[2];
            dst[2] = -ws * rt[1];
        } else if constexpr (LK == 2) {
            dst[0] = sph ? 0.0 : (ws * rt[0]);
            dst[1] = ws * rt[9];
            dst[2] = ws * rt[8];
            dst[3] = ws * rt[7];
            dst[4] = ws * rt[5];
            dst[5] = ws * rt[4];
            dst[6] = ws * rt[2];
        } else {
            constexpr HermiteComponents<LK> aux_comp;
#pragma unroll
            for (int j = 0; j < nf3(LK); ++j) {
                Component b = aux_comp.xyz[j];
                int deg = b.x + b.y + b.z;
                bool keep = sph ? (deg == LK) : (deg <= LK && ((deg + LK) % 2 == 0));
                dst[j] = keep ? (ws * rt[j]) : 0.0;
            }
        }
    };

    constexpr bool TWO_SLICE = (LIJ >= 5 && LK >= 2);
    if constexpr (!TWO_SLICE) {
        double vj_acc[nf3(LIJ)] = {};
        int cur_a = a_begin;
        while (cur_a < a_end) {
            int n_a = 0;
            int s_base = atom_srange[cur_a].x;
            int n_s = 0;
            while (cur_a + n_a < a_end && n_a < STAGE_ATOMS) {
                int2 sr = atom_srange[cur_a + n_a];
                int len = sr.y - sr.x;
                if (n_a > 0 && n_s + len > STAGE_SHELLS) break;
                n_s += len;
                ++n_a;
            }
            __syncthreads();
            for (int idx = tx; idx < n_s; idx += THREADS_3C) {
                int sg = s_base + idx;
                sh_v[idx] = aux_vw[sg].x;
                load_shell_row(sh_c[idx], sg, false);
            }
            if (tx < n_a) {
                sh_atom_xyzm[tx] = atom_xyzm[cur_a + tx];
                int2 sr = atom_srange[cur_a + tx];
                sh_atom_sr[tx] = make_int2(sr.x - s_base, sr.y - s_base);
            }
            __syncthreads();
            if (tx < n_a) {
                int2 sr = sh_atom_sr[tx];
                for (int r = 0; r < NROWS; ++r) {
                    double acc = 0.0;
                    for (int s = sr.x; s < sr.y; ++s) acc += sh_c[s][r];
                    sh_atom_c[tx][r] = acc;
                }
            }
            __syncthreads();

            if (valid_p) {
#pragma unroll 1
                for (int a = 0; a < n_a; ++a) {
                    double4 qm = sh_atom_xyzm[a];
                    double x = px - qm.x;
                    double y = py - qm.y;
                    double z = pz - qm.z;
                    double rr = x * x + y * y + z * z;
                    bool atom_far = (rr >= threshold * (u_p + qm.w));
                    int2 sr = sh_atom_sr[a];
                    int s_cnt = atom_far ? 1 : (sr.y - sr.x);
                    bool have_far = false;
                    double inv_r = 0.0;

                    if constexpr (LK <= 2) {
                        double seeds[NROWS][LIJ + 1] = {};
#pragma unroll 1
                        for (int it = 0; it < s_cnt; ++it) {
                            double f[M + 1];
                            const double *c_row = atom_far ? sh_atom_c[a] : sh_c[sr.x + it];
                            if (atom_far || rr >= threshold * (u_p + sh_v[sr.x + it])) {
                                if (!have_far) { inv_r = rsqrt_f64_nr(rr); have_far = true; }
                                boys_far_from_invr<M>(f, inv_r);
                            } else {
                                boys_near_3c_f64<M>(boys, f, u_p + sh_v[sr.x + it], rr);
                            }
                            if constexpr (LK == 0) {
                                double c0 = c_row[0];
#pragma unroll
                                for (int n = 0; n <= LIJ; ++n) seeds[0][n] += c0 * f[n];
                            } else if constexpr (LK == 1) {
#pragma unroll
                                for (int j = 0; j < 3; ++j) {
                                    double cj = c_row[j];
#pragma unroll
                                    for (int n = 0; n <= LIJ; ++n) seeds[j][n] += cj * f[n + 1];
                                }
                            } else {
                                if (!sph) {
                                    double c0 = c_row[0];
                                    double tr = c_row[1] + c_row[4] + c_row[6];
#pragma unroll
                                    for (int n = 0; n <= LIJ; ++n) seeds[0][n] += c0 * f[n] + tr * f[n + 1];
                                }
#pragma unroll
                                for (int r = 1; r < 7; ++r) {
                                    double cr = c_row[r];
#pragma unroll
                                    for (int n = 0; n <= LIJ; ++n) seeds[r][n] += cr * f[n + 2];
                                }
                            }
                        }
                        double tmp[nf3(LIJ)] = {};
                        if constexpr (LK == 0) hermite_R<LIJ>(tmp, seeds[0], x, y, z);
                        else if constexpr (LK == 1) contract_p_3c<LIJ>(tmp, seeds, x, y, z);
                        else contract_d_compact_3c<LIJ>(tmp, seeds, x, y, z, sph);
#pragma unroll
                        for (int i = 0; i < nf3(LIJ); ++i) vj_acc[i] += tmp[i];
                    } else {
#pragma unroll 1
                        for (int it = 0; it < s_cnt; ++it) {
                            double f[M + 1];
                            const double *d_src = atom_far ? sh_atom_c[a] : sh_c[sr.x + it];
                            if (atom_far || rr >= threshold * (u_p + sh_v[sr.x + it])) {
                                if (!have_far) { inv_r = rsqrt_f64_nr(rr); have_far = true; }
                                boys_far_from_invr<M>(f, inv_r);
                            } else {
                                boys_near_3c_f64<M>(boys, f, u_p + sh_v[sr.x + it], rr);
                            }
                            if constexpr (LIJ <= 1) {
                                if (sph) {
                                    aux_moments_sph_3c<LIJ, LK>(vj_acc, d_src, f, x, y, z);
                                    continue;
                                }
                            }
                            contract_polynomial<LK, LIJ>(vj_acc, d_src, f, -x, -y, -z);
                        }
                    }
                }
            }
            cur_a += n_a;
        }
        if (valid_p) {
            int out_base = chunk_loc0 + sub_off + tx;
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) {
                double val = vj_acc[i] * w_p;
                if (val != 0.0) atomicAdd(vj_xyz + out_base + i * chunk_stride, val);
            }
        }
    } else {
        constexpr int SLICE_LEN = nf3(LIJ) / 2;
#pragma unroll 1
        for (int s_pass = 0; s_pass < 2; ++s_pass) {
            double vj_s[SLICE_LEN] = {};
            int cur_a = a_begin;
            while (cur_a < a_end) {
                int n_a = 0;
                int s_base = atom_srange[cur_a].x;
                int n_s = 0;
                while (cur_a + n_a < a_end && n_a < STAGE_ATOMS) {
                    int2 sr = atom_srange[cur_a + n_a];
                    int len = sr.y - sr.x;
                    if (n_a > 0 && n_s + len > STAGE_SHELLS) break;
                    n_s += len;
                    ++n_a;
                }
                __syncthreads();
                for (int idx = tx; idx < n_s; idx += THREADS_3C) {
                    int sg = s_base + idx;
                    sh_v[idx] = aux_vw[sg].x;
                    load_shell_row(sh_c[idx], sg, (LK == 3));
                }
                if (tx < n_a) {
                    sh_atom_xyzm[tx] = atom_xyzm[cur_a + tx];
                    int2 sr = atom_srange[cur_a + tx];
                    sh_atom_sr[tx] = make_int2(sr.x - s_base, sr.y - s_base);
                }
                __syncthreads();
                if (tx < n_a) {
                    int2 sr = sh_atom_sr[tx];
                    for (int r = 0; r < NROWS; ++r) {
                        double acc = 0.0;
                        for (int s = sr.x; s < sr.y; ++s) acc += sh_c[s][r];
                        sh_atom_c[tx][r] = acc;
                    }
                }
                __syncthreads();

                if (valid_p) {
#pragma unroll 1
                    for (int a = 0; a < n_a; ++a) {
                        double4 qm = sh_atom_xyzm[a];
                        double x = px - qm.x;
                        double y = py - qm.y;
                        double z = pz - qm.z;
                        double rr = x * x + y * y + z * z;
                        bool atom_far = (rr >= threshold * (u_p + qm.w));
                        int2 sr = sh_atom_sr[a];
                        int s_cnt = atom_far ? 1 : (sr.y - sr.x);
                        bool have_far = false;
                        double inv_r = 0.0;

                        if constexpr (LK == 2) {
                            double seeds[7][LIJ + 1] = {};
#pragma unroll 1
                            for (int it = 0; it < s_cnt; ++it) {
                                double f[M + 1];
                                const double *c_row = atom_far ? sh_atom_c[a] : sh_c[sr.x + it];
                                if (atom_far || rr >= threshold * (u_p + sh_v[sr.x + it])) {
                                    if (!have_far) { inv_r = rsqrt_f64_nr(rr); have_far = true; }
                                    boys_far_from_invr<M>(f, inv_r);
                                } else {
                                    boys_near_3c_f64<M>(boys, f, u_p + sh_v[sr.x + it], rr);
                                }
                                if (!sph) {
                                    double c0 = c_row[0];
                                    double tr = c_row[1] + c_row[4] + c_row[6];
#pragma unroll
                                    for (int n = 0; n <= LIJ; ++n) seeds[0][n] += c0 * f[n] + tr * f[n + 1];
                                }
#pragma unroll
                                for (int r = 1; r < 7; ++r) {
                                    double cr = c_row[r];
#pragma unroll
                                    for (int n = 0; n <= LIJ; ++n) seeds[r][n] += cr * f[n + 2];
                                }
                            }
                            if (s_pass == 0) flush_spd_seeds_slice<LIJ, 2, 0, SLICE_LEN, 7>(vj_s, seeds, x, y, z, sph);
                            else             flush_spd_seeds_slice<LIJ, 2, SLICE_LEN, SLICE_LEN, 7>(vj_s, seeds, x, y, z, sph);
                        } else {
#pragma unroll 1
                            for (int it = 0; it < s_cnt; ++it) {
                                double f[M + 1];
                                const double *d_src = atom_far ? sh_atom_c[a] : sh_c[sr.x + it];
                                if (atom_far || rr >= threshold * (u_p + sh_v[sr.x + it])) {
                                    if (!have_far) { inv_r = rsqrt_f64_nr(rr); have_far = true; }
                                    boys_far_from_invr<M>(f, inv_r);
                                } else {
                                    boys_near_3c_f64<M>(boys, f, u_p + sh_v[sr.x + it], rr);
                                }
                                sep1d_aux_slice_3c_f64<LIJ, LK, SLICE_LEN>(vj_s, s_pass * SLICE_LEN, d_src, f, x, y, z, sph);
                            }
                        }
                    }
                }
                cur_a += n_a;
            }
            if (valid_p) {
                int out_base = chunk_loc0 + sub_off + tx + (s_pass * SLICE_LEN) * chunk_stride;
#pragma unroll
                for (int i = 0; i < SLICE_LEN; ++i) {
                    double val = vj_s[i] * w_p;
                    if (val != 0.0) atomicAdd(vj_xyz + out_base + i * chunk_stride, val);
                }
            }
        }
    }
}

// ============================================================================
// 2. Register-Accumulating Non-RDC contract_int3c2e_dm FP64 Kernel (M < 10, omega == 0)
// ============================================================================
// Zero barriers, zero warp shuffles, zero shared-memory writes inside the pair loop!
// - LK == 0: up to 8 same-atom shells per CTA in registers sum_s[8], with far-field sharing!
// - LK == 1: up to 6 same-atom shells per CTA in registers sum_p[6][3], with far-field sharing!
// - LK >= 2: 1 shell per CTA in registers sum[nf3(LK)] (spherical_dm_3c for LIJ<=2, contract_polynomial for LIJ<=4, sep1d for LIJ=5,6)!
// - ONE block reduction + ONE atomicAdd per shell component at the CTA epilogue!
template<int LIJ, int LK>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(((LIJ <= 2 && LK <= 2) || (LIJ <= 3 && LK <= 1)) ? 128 : 255) static
#else
__global__ static
#endif
void md_3c2e_dm_f64_kernel(
    double *vj_aux, const double *dm_xyz,
    const BoysTaylor *boys,
    const double *pair_geom, int npairs_tot,
    int group_p0, int group_p1, int group_loc0,
    const int4 *kbatches, int n_kbatches,
    const double4 *atom_xyzm,
    const double2 *aux_vw, const double2 *aux_ak_ck, const int *aux_ao_off,
    int spherical)
{
    static_assert(LIJ + LK < 10 && LK <= 4, "md_3c2e_dm_f64_kernel supports M < 10, LK <= 4");
    setup_context();
    constexpr int M = LIJ + LK;
    constexpr double threshold = boys_asymp_cut_f64(M);

    int kb_id = blockIdx_x;
    if (kb_id >= n_kbatches) return;
    int p_splits = gridDim_y;
    int p_bid = blockIdx_y;
    int group_npairs = group_p1 - group_p0;
    int pairs_per_split = (group_npairs + p_splits - 1) / p_splits;
    int p_begin = group_p0 + p_bid * pairs_per_split;
    int p_end = group_p0 + min(group_npairs, (p_bid + 1) * pairs_per_split);
    if (p_begin >= p_end) return;

    int tx = threadIdx_x;
    int lane = tx % WARP_SIZE;
    int wid = tx / WARP_SIZE;
    bool sph = (spherical != 0);

    int4 kb = kbatches[kb_id];
    int a_id = kb.x;
    int s0 = kb.y;
    int n_s = kb.z - kb.y;
    double4 qm = atom_xyzm[a_id];
    double qx = qm.x, qy = qm.y, qz = qm.z;

    __shared__ double sh_red[NWARPS_3C];
    auto block_reduce = [&](double val) -> double {
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            val += __shfl_down_sync(MD3C_WARP_MASK, val, off, WARP_SIZE);
        if (lane == 0) sh_red[wid] = val;
        __syncthreads();
        double tot = 0.0;
        if (tx == 0) {
#pragma unroll
            for (int w = 0; w < NWARPS_3C; ++w) tot += sh_red[w];
        }
        __syncthreads();
        return tot;
    };

    if constexpr (LK == 0) {
        constexpr int MAX_B = 8;
        double sh_v[MAX_B], sh_w[MAX_B];
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < n_s) {
                double2 vw = aux_vw[s0 + b];
                sh_v[b] = vw.x;
                sh_w[b] = vw.y;
            } else {
                sh_v[b] = 1e30;
                sh_w[b] = 0.0;
            }
        }
        double sum_s[MAX_B] = {};
        double sum_far = 0.0;
        double vmax_b = sh_v[n_s - 1];

        for (int p = p_begin + tx; p < p_end; p += THREADS_3C) {
            double px = pair_geom[p + 0 * (size_t)npairs_tot];
            double py = pair_geom[p + 1 * (size_t)npairs_tot];
            double pz = pair_geom[p + 2 * (size_t)npairs_tot];
            double u_p = pair_geom[p + 3 * (size_t)npairs_tot];
            double w_p = pair_geom[p + 4 * (size_t)npairs_tot];
            double x = px - qx, y = py - qy, z = pz - qz;
            double rr = x * x + y * y + z * z;
            const double *d_ptr = dm_xyz + group_loc0 + (p - group_p0);
            double m[LIJ + 1];
            dm_radial_moments_3c<LIJ>(m, d_ptr, group_npairs, x, y, z);
#pragma unroll
            for (int n = 0; n <= LIJ; ++n) m[n] *= w_p;

            if (rr >= threshold * (u_p + vmax_b)) {
                double f[M + 1];
                boys_far_from_invr<M>(f, rsqrt_f64_nr(rr));
                double v = 0.0;
#pragma unroll
                for (int n = 0; n <= LIJ; ++n) v += m[n] * f[n];
                sum_far += v;
            } else {
                bool have_far = false;
                double v_far = 0.0;
#pragma unroll 1
                for (int b = 0; b < n_s; ++b) {
                    double vs = sh_v[b];
                    if (rr >= threshold * (u_p + vs)) {
                        if (!have_far) {
                            double f[M + 1];
                            boys_far_from_invr<M>(f, rsqrt_f64_nr(rr));
                            v_far = 0.0;
#pragma unroll
                            for (int n = 0; n <= LIJ; ++n) v_far += m[n] * f[n];
                            have_far = true;
                        }
                        sum_s[b] += v_far;
                    } else {
                        double f[M + 1];
                        boys_near_3c_f64<M>(boys, f, u_p + vs, rr);
                        double v = 0.0;
#pragma unroll
                        for (int n = 0; n <= LIJ; ++n) v += m[n] * f[n];
                        sum_s[b] += v;
                    }
                }
            }
        }
        double tot_far = block_reduce(sum_far);
        for (int b = 0; b < n_s; ++b) {
            double tot = block_reduce(sum_s[b]) + tot_far;
            if (tx == 0) {
                double2 ac = aux_ak_ck[s0 + b];
                double val = tot * sh_w[b] * ac.y;
                if (val != 0.0) atomicAdd(vj_aux + aux_ao_off[s0 + b], val);
            }
        }
    } else if constexpr (LK == 1) {
        constexpr int MAX_B = 6;
        double sh_v[MAX_B], sh_w[MAX_B];
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < n_s) {
                double2 vw = aux_vw[s0 + b];
                sh_v[b] = vw.x;
                sh_w[b] = vw.y;
            } else {
                sh_v[b] = 1e30;
                sh_w[b] = 0.0;
            }
        }
        double sum_p[MAX_B][3] = {};
        double sum_far[3] = {};
        double vmax_b = sh_v[n_s - 1];

        for (int p = p_begin + tx; p < p_end; p += THREADS_3C) {
            double px = pair_geom[p + 0 * (size_t)npairs_tot];
            double py = pair_geom[p + 1 * (size_t)npairs_tot];
            double pz = pair_geom[p + 2 * (size_t)npairs_tot];
            double u_p = pair_geom[p + 3 * (size_t)npairs_tot];
            double w_p = pair_geom[p + 4 * (size_t)npairs_tot];
            double x = px - qx, y = py - qy, z = pz - qz;
            double rr = x * x + y * y + z * z;
            const double *d_ptr = dm_xyz + group_loc0 + (p - group_p0);
            double pm[3][LIJ + 1];
            dm_p_moments_3c<LIJ>(pm, d_ptr, group_npairs, x, y, z);
#pragma unroll
            for (int ax = 0; ax < 3; ++ax)
#pragma unroll
                for (int n = 0; n <= LIJ; ++n) pm[ax][n] *= w_p;

            if (rr >= threshold * (u_p + vmax_b)) {
                double f[M + 1];
                boys_far_from_invr<M>(f, rsqrt_f64_nr(rr));
#pragma unroll
                for (int ax = 0; ax < 3; ++ax) {
                    double v = 0.0;
#pragma unroll
                    for (int n = 0; n <= LIJ; ++n) v += pm[ax][n] * f[n + 1];
                    sum_far[ax] += v;
                }
            } else {
                bool have_far = false;
                double vf[3] = {};
#pragma unroll 1
                for (int b = 0; b < n_s; ++b) {
                    double vs = sh_v[b];
                    if (rr >= threshold * (u_p + vs)) {
                        if (!have_far) {
                            double f[M + 1];
                            boys_far_from_invr<M>(f, rsqrt_f64_nr(rr));
#pragma unroll
                            for (int ax = 0; ax < 3; ++ax) {
                                double v = 0.0;
#pragma unroll
                                for (int n = 0; n <= LIJ; ++n) v += pm[ax][n] * f[n + 1];
                                vf[ax] = v;
                            }
                            have_far = true;
                        }
                        sum_p[b][0] += vf[0];
                        sum_p[b][1] += vf[1];
                        sum_p[b][2] += vf[2];
                    } else {
                        double f[M + 1];
                        boys_near_3c_f64<M>(boys, f, u_p + vs, rr);
#pragma unroll
                        for (int ax = 0; ax < 3; ++ax) {
                            double v = 0.0;
#pragma unroll
                            for (int n = 0; n <= LIJ; ++n) v += pm[ax][n] * f[n + 1];
                            sum_p[b][ax] += v;
                        }
                    }
                }
            }
        }
        double tot_far[3];
        for (int ax = 0; ax < 3; ++ax) tot_far[ax] = block_reduce(sum_far[ax]);
        for (int b = 0; b < n_s; ++b) {
            double2 ac = aux_ak_ck[s0 + b];
            double scale_k = (-0.5 / ac.x) * ac.y * sh_w[b];
            int out_loc = aux_ao_off[s0 + b];
            for (int ax = 0; ax < 3; ++ax) {
                double tot = block_reduce(sum_p[b][ax]) + tot_far[ax];
                if (tx == 0) {
                    double val = tot * scale_k;
                    if (val != 0.0) atomicAdd(vj_aux + out_loc + ax, val);
                }
            }
        }
    } else {
        // LK == 2, 3, 4: 1 shell per CTA, 100% register accumulation, ZERO inner-loop barriers/shuffles!
        constexpr int NCOMP = nf3(LK);
        double2 vw = aux_vw[s0];
        double vs = vw.x;
        double ws = vw.y;
        double sum[NCOMP] = {};

        for (int p = p_begin + tx; p < p_end; p += THREADS_3C) {
            double px = pair_geom[p + 0 * (size_t)npairs_tot];
            double py = pair_geom[p + 1 * (size_t)npairs_tot];
            double pz = pair_geom[p + 2 * (size_t)npairs_tot];
            double u_p = pair_geom[p + 3 * (size_t)npairs_tot];
            double w_p = pair_geom[p + 4 * (size_t)npairs_tot];
            double x = px - qx, y = py - qy, z = pz - qz;
            double rr = x * x + y * y + z * z;
            double f[M + 1];
            if (rr >= threshold * (u_p + vs)) {
                boys_far_from_invr<M>(f, rsqrt_f64_nr(rr));
            } else {
                boys_near_3c_f64<M>(boys, f, u_p + vs, rr);
            }
            const double *d_ptr = dm_xyz + group_loc0 + (p - group_p0);
            if constexpr (LIJ == 0) {
                double r[NCOMP];
                hermite_R<LK>(r, f, x, y, z);
                double d0 = __ldg(d_ptr) * w_p;
                if constexpr ((LK & 1) != 0) d0 = -d0;
#pragma unroll
                for (int j = 0; j < NCOMP; ++j) sum[j] += d0 * r[j];
            } else if constexpr (LIJ <= 2) {
                double d[nf3(LIJ)];
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) d[i] = __ldg(d_ptr + i * group_npairs) * w_p;
                if (sph) spherical_dm_3c<LIJ, LK>(sum, d, f, x, y, z);
                else contract_polynomial<LIJ, LK>(sum, d, f, x, y, z);
            } else if constexpr (LIJ <= 4) {
                double d[nf3(LIJ)];
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) d[i] = __ldg(d_ptr + i * group_npairs) * w_p;
                if (sph) contract_polynomial<LIJ, LK, double, true, false>(sum, d, f, x, y, z);
                else contract_polynomial<LIJ, LK>(sum, d, f, x, y, z);
            } else {
                sep1d_dm_3c_f64<LIJ, LK>(sum, d_ptr, group_npairs, w_p, f, x, y, z, sph);
            }
        }

        constexpr HermiteComponents<LK> aux_c;
        double rt_tot[NCOMP] = {};
        for (int c = 0; c < NCOMP; ++c) {
            Component bc = aux_c.xyz[c];
            int deg = bc.x + bc.y + bc.z;
            if (sph ? (deg != LK) : (((deg + LK) & 1) != 0)) continue;
            rt_tot[c] = block_reduce(sum[c]) * ws;
        }
        if (tx == 0) {
            double2 ac = aux_ak_ck[s0];
            double ak = ac.x, ck = ac.y;
            int out_loc = aux_ao_off[s0];
            constexpr int ncart = (LK + 1) * (LK + 2) / 2;
            double v_out[ncart];
            if (sph) dot_Et_top_3c<LK>(v_out, rt_tot, ak);
            else dot_Et_3c<LK>(v_out, rt_tot, ak);
#pragma unroll
            for (int i = 0; i < ncart; ++i) {
                double val = v_out[i] * ck;
                if (val != 0.0) atomicAdd(vj_aux + out_loc + i, val);
            }
        }
    }
}

struct MD3CStreamPool {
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

static MD3CStreamPool g_md3c_pools[16];

template<int LIJ, int LK>
static void launch_auxvec_one(
    double *vj_xyz, const double *aux_xyz, const int *aux_xyz_loc,
    const BoysTaylor *boys,
    const double *pair_geom, int npairs_tot,
    const int4 *pair_tiles, int n_pair_tiles,
    const double4 *atom_xyzm, const int2 *atom_srange,
    int atom_start_all, int n_atoms_all,
    const double2 *aux_vw, int spherical, cudaStream_t st)
{
    if (n_pair_tiles <= 0 || n_atoms_all <= 0) return;
    int k_splits = 1;
    if (n_pair_tiles < 432 && n_atoms_all > 1) {
        k_splits = (432 + n_pair_tiles - 1) / n_pair_tiles;
        if (k_splits > n_atoms_all) k_splits = n_atoms_all;
        if (k_splits > 16) k_splits = 16;
    }
    auto grid = make_grid(n_pair_tiles, k_splits);
    auto block = make_block(THREADS_3C);
    LAUNCH_KERNEL((md_3c2e_auxvec_f64_kernel<LIJ, LK>), grid, block, 0, st,
                  vj_xyz, aux_xyz, aux_xyz_loc, boys,
                  pair_geom, npairs_tot, pair_tiles, n_pair_tiles,
                  atom_xyzm, atom_srange, atom_start_all, n_atoms_all,
                  aux_vw, spherical);
}

template<int LIJ, int LK>
static void launch_dm_one(
    double *vj_aux, const double *dm_xyz,
    const BoysTaylor *boys,
    const double *pair_geom, int npairs_tot,
    int group_p0, int group_p1, int group_loc0,
    const int4 *kbatches, int n_kbatches,
    const double4 *atom_xyzm,
    const double2 *aux_vw, const double2 *aux_ak_ck, const int *aux_ao_off,
    int spherical, cudaStream_t st)
{
    int np = group_p1 - group_p0;
    if (np <= 0 || n_kbatches <= 0) return;
    int max_splits_by_pairs = (np + 511) / 512;
    int target_splits = (432 + n_kbatches - 1) / n_kbatches;
    int p_splits = target_splits < 1 ? 1 : target_splits;
    if (p_splits > max_splits_by_pairs) p_splits = max_splits_by_pairs > 0 ? max_splits_by_pairs : 1;
    if (p_splits > 64) p_splits = 64;
    auto grid = make_grid(n_kbatches, p_splits);
    auto block = make_block(THREADS_3C);
    LAUNCH_KERNEL((md_3c2e_dm_f64_kernel<LIJ, LK>), grid, block, 0, st,
                  vj_aux, dm_xyz, boys, pair_geom, npairs_tot,
                  group_p0, group_p1, group_loc0,
                  kbatches, n_kbatches, atom_xyzm,
                  aux_vw, aux_ak_ck, aux_ao_off, spherical);
}

} // namespace md_3c2e

extern "C" {

int MD_3c2e_use_ffloat()
{
    return md_use_ffloat();
}

int MD_contract_int3c2e_auxvec_fast(
    double *vj_xyz, const double *aux_xyz, const int *aux_xyz_loc,
    const BoysTaylor *boys,
    const double *pair_geom, int npairs_tot,
    const int4 *pair_tiles,
    const double4 *atom_xyzm, const int2 *atom_srange,
    const double2 *aux_vw, int spherical,
    int ntasks, const int *tasks, cudaStream_t stream)
{
    if (ntasks <= 0) return 0;
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    bool use_pool = (ntasks > 1 && cur_dev >= 0 && cur_dev < 16 && md_3c2e::g_md3c_pools[cur_dev].ensure());
    md_3c2e::MD3CStreamPool *pool = use_pool ? &md_3c2e::g_md3c_pools[cur_dev] : nullptr;
    if (pool) {
        cudaEventRecord(pool->start_ev, stream);
        for (int s = 0; s < md_3c2e::MD3CStreamPool::NSTREAMS; ++s) {
            cudaStreamWaitEvent(pool->streams[s], pool->start_ev, 0);
        }
    }

    for (int t = 0; t < ntasks; ++t) {
        int lij     = tasks[t * 6 + 0];
        int lk      = tasks[t * 6 + 1];
        int tile0   = tasks[t * 6 + 2];
        int n_tiles = tasks[t * 6 + 3];
        int atom0   = tasks[t * 6 + 4];
        int n_atoms = tasks[t * 6 + 5];
        cudaStream_t st = pool ? pool->streams[t % md_3c2e::MD3CStreamPool::NSTREAMS] : stream;
#define CASE_AUX(I, K) case (I)*10 + (K): \
        md_3c2e::launch_auxvec_one<I, K>(vj_xyz, aux_xyz, aux_xyz_loc, boys, pair_geom, npairs_tot, \
            pair_tiles + tile0, n_tiles, atom_xyzm, atom_srange, atom0, n_atoms, aux_vw, spherical, st); break
        switch (lij * 10 + lk) {
        CASE_AUX(0,0); CASE_AUX(0,1); CASE_AUX(0,2); CASE_AUX(0,3); CASE_AUX(0,4);
        CASE_AUX(1,0); CASE_AUX(1,1); CASE_AUX(1,2); CASE_AUX(1,3); CASE_AUX(1,4);
        CASE_AUX(2,0); CASE_AUX(2,1); CASE_AUX(2,2); CASE_AUX(2,3); CASE_AUX(2,4);
        CASE_AUX(3,0); CASE_AUX(3,1); CASE_AUX(3,2); CASE_AUX(3,3); CASE_AUX(3,4);
        CASE_AUX(4,0); CASE_AUX(4,1); CASE_AUX(4,2); CASE_AUX(4,3); CASE_AUX(4,4);
        CASE_AUX(5,0); CASE_AUX(5,1); CASE_AUX(5,2); CASE_AUX(5,3); CASE_AUX(5,4);
        CASE_AUX(6,0); CASE_AUX(6,1); CASE_AUX(6,2); CASE_AUX(6,3);
        default: return 1;
        }
#undef CASE_AUX
    }

    if (pool) {
        for (int s = 0; s < md_3c2e::MD3CStreamPool::NSTREAMS; ++s) {
            cudaEventRecord(pool->done_ev[s], pool->streams[s]);
            cudaStreamWaitEvent(stream, pool->done_ev[s], 0);
        }
    }
    return cudaGetLastError() != cudaSuccess;
}

// Batch LPT launcher for M < 10 contract_int3c2e_dm tasks
// tasks[t * 7 + {0..6}] = {lij, lk, group_p0, group_p1, group_loc0, kb0, n_kb}
int MD_contract_int3c2e_dm_fast(
    double *vj_aux, const double *dm_xyz,
    const BoysTaylor *boys,
    const double *pair_geom, int npairs_tot,
    const int4 *kbatches,
    const double4 *atom_xyzm,
    const double2 *aux_vw, const double2 *aux_ak_ck, const int *aux_ao_off,
    int spherical, int ntasks, const int *tasks, cudaStream_t stream)
{
    if (ntasks <= 0) return 0;
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    bool use_pool = (ntasks > 1 && cur_dev >= 0 && cur_dev < 16 && md_3c2e::g_md3c_pools[cur_dev].ensure());
    md_3c2e::MD3CStreamPool *pool = use_pool ? &md_3c2e::g_md3c_pools[cur_dev] : nullptr;
    if (pool) {
        cudaEventRecord(pool->start_ev, stream);
        for (int s = 0; s < md_3c2e::MD3CStreamPool::NSTREAMS; ++s) {
            cudaStreamWaitEvent(pool->streams[s], pool->start_ev, 0);
        }
    }

    for (int t = 0; t < ntasks; ++t) {
        int lij        = tasks[t * 7 + 0];
        int lk         = tasks[t * 7 + 1];
        int group_p0   = tasks[t * 7 + 2];
        int group_p1   = tasks[t * 7 + 3];
        int group_loc0 = tasks[t * 7 + 4];
        int kb0        = tasks[t * 7 + 5];
        int n_kb       = tasks[t * 7 + 6];
        cudaStream_t st = pool ? pool->streams[t % md_3c2e::MD3CStreamPool::NSTREAMS] : stream;
#define CASE_DM(I, K) case (I)*10 + (K): \
        md_3c2e::launch_dm_one<I, K>(vj_aux, dm_xyz, boys, pair_geom, npairs_tot, \
            group_p0, group_p1, group_loc0, kbatches + kb0, n_kb, \
            atom_xyzm, aux_vw, aux_ak_ck, aux_ao_off, spherical, st); break
        switch (lij * 10 + lk) {
        CASE_DM(0,0); CASE_DM(0,1); CASE_DM(0,2); CASE_DM(0,3); CASE_DM(0,4);
        CASE_DM(1,0); CASE_DM(1,1); CASE_DM(1,2); CASE_DM(1,3); CASE_DM(1,4);
        CASE_DM(2,0); CASE_DM(2,1); CASE_DM(2,2); CASE_DM(2,3); CASE_DM(2,4);
        CASE_DM(3,0); CASE_DM(3,1); CASE_DM(3,2); CASE_DM(3,3); CASE_DM(3,4);
        CASE_DM(4,0); CASE_DM(4,1); CASE_DM(4,2); CASE_DM(4,3); CASE_DM(4,4);
        CASE_DM(5,0); CASE_DM(5,1); CASE_DM(5,2); CASE_DM(5,3); CASE_DM(5,4);
        CASE_DM(6,0); CASE_DM(6,1); CASE_DM(6,2); CASE_DM(6,3);
        default: return 1;
        }
#undef CASE_DM
    }

    if (pool) {
        for (int s = 0; s < md_3c2e::MD3CStreamPool::NSTREAMS; ++s) {
            cudaEventRecord(pool->done_ev[s], pool->streams[s]);
            cudaStreamWaitEvent(stream, pool->done_ev[s], 0);
        }
    }
    return cudaGetLastError() != cudaSuccess;
}

} // extern "C"
