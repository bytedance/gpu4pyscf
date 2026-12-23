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

// Int3c2eOpt routes full-range CUDA FP64 tasks here for single-primitive auxiliary
// shells with LIJ = li + lj <= 6, LK = laux <= 4 and LIJ + LK < 10. Both kernels
// specialize on (LIJ, LK). The density kernel reduces orbital pairs into auxiliary
// shells. The auxiliary-vector kernel sums shells into orbital Hermite components.
//
// LK       md_3c2e_dm_f64_kernel              md_3c2e_auxvec_f64_kernel
// 0 (s)    Up to 8 shells, radial moments     Combine scalar seeds per center
// 1 (p)    Up to 6 shells, gradient moments   Combine three directional seeds per center
// 2 (d)    One shell per batch                Combine quadratic seeds per center
// 3,4      One shell per batch                Contract f or g source polynomials
//
// For LIJ = 5 or 6 the density kernel uses separable recurrences for d through g.
// The reverse kernel splits d through g outputs into slices to limit live accumulators.
// For a distant s or p batch the density kernel reduces a common far-field sum
// before applying shell weights. The reverse kernel can first combine source weights.
//
// contract_int3c2e.cu handles mixed precision, other backends and remaining FP64
// tasks. Its contract_dm_s_batch and contract_dm_p_batch cover LIJ <= 4, including
// single-shell batches. They share moments within a center but accumulate separate
// shell outputs in the pair loop. See try_contract_low_order for the full dispatch.
//
// Factor the weights out of the recurrence. An orbital pair contributes 2*pi^(5/2)*u^(3/2)
// with u = 1/(ai+aj), and an auxiliary shell contributes v^(3/2) with v = 1/ak.

#include <stdint.h>
#include <stdio.h>
#include "warp_size.h"
#include "gvhf-md/hermite_3c2e.cuh"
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

/**
 * Select the order-dependent crossover for the distance-only radial recurrence.
 *
 * @param[in] m  Combined Hermite order from 0 through 9.
 * @return Threshold in the dimensionless Boys argument.
 */
__device__ __forceinline__ static constexpr double boys_asymp_cut_f64(int m)
{
    constexpr double cuts[10] = {36., 40., 44., 47., 50., 52., 55., 57., 60., 62.};
    return cuts[m];
}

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

/**
 * Interpolate the highest Boys order and recur downward for a near-field shell.
 *
 * @param[in]  tables     Boys interpolation tables indexed by total order.
 * @param[out] out        M+1 seeds including sqrt(theta) and powers of -2*theta.
 * @param[in]  inv_theta  Sum of the inverse orbital-pair and auxiliary exponents.
 * @param[in]  rr         Squared distance between Gaussian product centers.
 */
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

/**
 * Convert accumulated s, p or d radial seeds to the requested orbital Hermite slice.
 *
 * @param[in,out] vj_slice  I_LEN output components starting at I_START.
 * @param[in]     seeds     [NROWS,L+1] Radial contributions grouped by auxiliary moment.
 * @param[in]     x         Pair center minus auxiliary center along x.
 * @param[in]     y         Pair center minus auxiliary center along y.
 * @param[in]     z         Pair center minus auxiliary center along z.
 * @param[in]     sph       Use only the highest auxiliary degree for spherical projection.
 */
template<int L, int LK, int I_START, int I_LEN, int NROWS>
__device__ __forceinline__ static void flush_spd_seeds_slice(
    double (&vj_slice)[I_LEN], const double seeds[NROWS][L + 1],
    double x, double y, double z, bool sph)
{
    double tmp[nf3(L)] = {};
    if constexpr (LK == 0) {
        hermite_R<L>(tmp, seeds[0], x, y, z);
    } else if constexpr (LK == 1) {
        contract_p<L>(tmp, seeds, x, y, z);
    } else {
        contract_d<L>(tmp, seeds, x, y, z, sph);
    }
#pragma unroll
    for (int i = 0; i < I_LEN; ++i) {
        vj_slice[i] += tmp[I_START + i];
    }
}

/**
 * Reuse density moments for p shells sharing an auxiliary center.
 *
 * @param[out] pm  [3,L+1] Radial moment coefficients for the three p directions.
 * @param[in]  d   Source Hermite coefficients.
 * @param[in]  s   Source component stride in elements.
 * @param[in]  x   Pair center minus auxiliary center along x.
 * @param[in]  y   Pair center minus auxiliary center along y.
 * @param[in]  z   Pair center minus auxiliary center along z.
 */
template<int L, class T>
__device__ __forceinline__ static void dm_p_moments_3c(
    T (&pm)[3][L + 1], const T *d, int s, T x, T y, T z)
{
    T m[L + 1];
    dm_radial_moments<L>(m, d, s, x, y, z);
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
                int idx = addr<L>(b.x + (ax == 0), b.y + (ax == 1), b.z + (ax == 2));
                d_shift[i] = T(deg) * d[idx * s];
            }
            T g[L];
            dm_radial_moments<L - 1>(g, d_shift, 1, x, y, z);
#pragma unroll
            for (int n = 0; n < L; ++n) pm[ax][n] += g[n];
        }
    }
}

/**
 * Generate one z slice of the Hermite tensor at a time and contract the orbital density into the
 * auxiliary components.
 *
 * @param[in,out] out_rt    Auxiliary Hermite accumulators including the auxiliary phase.
 * @param[in]     d_ptr     First density coefficient of this orbital pair.
 * @param[in]     d_stride  Density component spacing in doubles.
 * @param[in]     w_p       Orbital pair weight before applying the auxiliary phase.
 * @param[in]     B         Scaled Boys seeds through the combined order.
 * @param[in]     xpq       Pair center minus auxiliary center along x.
 * @param[in]     ypq       Pair center minus auxiliary center along y.
 * @param[in]     zpq       Pair center minus auxiliary center along z.
 * @param[in]     sph       Use only the highest auxiliary degree for spherical projection.
 */
template<int L, int K>
__device__ static void sep1d_dm_3c_f64(
    double *out_rt, const double *d_ptr, int d_stride, double w_p,
    const double *B, double xpq, double ypq, double zpq, bool sph)
{
    constexpr int M = L + K;
    double hx[M + 1][M / 2 + 1] = {};
    double hy[M + 1][M / 2 + 1] = {};
    double hz[M + 1][M / 2 + 1] = {};
    hermite_coefficients<M>(hx, xpq);
    hermite_coefficients<M>(hy, ypq);
    hermite_coefficients<M>(hz, zpq);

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
                    int i_base = addr<L>(T, U, 0);
                    int k_base = addr<K>(E, F, 0);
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

/**
 * Restrict the separable recurrence to terms contributing to this orbital output slice.
 *
 * @param[in,out] vij      I_LEN consecutive ij accumulators.
 * @param[in]     i_start  First output component in the full Hermite ordering.
 * @param[in]     c_src    Weighted auxiliary Hermite coefficients for this center.
 * @param[in]     B        Scaled Boys seeds through the combined order.
 * @param[in]     xpq      Pair center minus auxiliary center along x.
 * @param[in]     ypq      Pair center minus auxiliary center along y.
 * @param[in]     zpq      Pair center minus auxiliary center along z.
 * @param[in]     sph      Use only the highest auxiliary degree for spherical projection.
 */
template<int L, int K, int I_LEN>
__device__ static void sep1d_aux_slice_3c_f64(
    double (&vij)[I_LEN], int i_start, const double *c_src,
    const double *B, double xpq, double ypq, double zpq, bool sph)
{
    constexpr int M = L + K;
    double hx[M + 1][M / 2 + 1] = {};
    double hy[M + 1][M / 2 + 1] = {};
    double hz[M + 1][M / 2 + 1] = {};
    hermite_coefficients<M>(hx, xpq);
    hermite_coefficients<M>(hy, ypq);
    hermite_coefficients<M>(hz, zpq);

    int i_end = i_start + I_LEN;
#pragma unroll 1
    for (int P = 0; P <= M; ++P) {
        int e_lo = (P - L > 0) ? (P - L) : 0;
        int e_hi = (P < K) ? P : K;
        if (e_lo > e_hi) continue;
        int t_min = P - e_hi;
        int t_max = P - e_lo;
        if (addr<L>(t_min, 0, 0) >= i_end) continue;
        if (addr<L>(t_max + 1, 0, 0) <= i_start) continue;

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
                    int i_base = addr<L>(T, U, 0);
                    if (i_base + v_max < i_start || i_base >= i_end) continue;
                    int g_max = K - E - F;
                    int k_base = addr<K>(E, F, 0);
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

/**
 * Accumulate auxiliary coefficients into orbital Hermite pairs. If the most diffuse shell is
 * already in the far field, the whole same-center group shares the asymptotic radial sequence.
 *
 * @param[in,out] vj_xyz          Orbital Hermite output, component-major within each chunk.
 * @param[in]     aux_xyz         Transformed auxiliary coefficients in shell order.
 * @param[in]     aux_xyz_loc     Starting coefficient offset for each auxiliary shell.
 * @param[in]     boys            Device Boys tables indexed by total order.
 * @param[in]     pair_geom       Five FP64 planes holding the ij center, inverse exponent and
 *                                weight.
 * @param[in]     npairs_tot      Total orbital pair count and pair_geom plane stride.
 * @param[in]     pair_tiles      int4 rows (chunk begin, end, coefficient base, pair suboffset).
 * @param[in]     n_pair_tiles    Number of pair tiles in this task.
 * @param[in]     atom_xyzm       double4 rows (x, y, z, largest inverse exponent) per shell group.
 * @param[in]     atom_srange     Half-open auxiliary shell range per same-center group.
 * @param[in]     atom_start_all  First same-center group for this task.
 * @param[in]     n_atoms_all     Number of same-center groups assigned to this task.
 * @param[in]     aux_vw          Per auxiliary shell, inverse exponent v and weight v^(3/2).
 * @param[in]     spherical       Nonzero when the auxiliary basis uses spherical projection.
 */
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
                        else if constexpr (LK == 1) contract_p<LIJ>(tmp, seeds, x, y, z);
                        else contract_d<LIJ>(tmp, seeds, x, y, z, sph);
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
                                    // For s pairs the general kernel includes (-1)^LK in the Boys factors.
                                    if constexpr (LIJ == 0 && LK % 2) f[LK] = -f[LK];
                                    contract_aux_spherical<LIJ, LK>(vj_acc, d_src, f, x, y, z);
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

/**
 * Contract a split of the orbital density into a same-center auxiliary batch. Reduce partial
 * results before updating the shared output vector.
 *
 * Each block handles up to eight s shells, six p shells or one higher-order shell. Threads reduce
 * their partial sums once after the pair loop.
 *
 * @param[in,out] vj_aux      Cartesian auxiliary output before recontraction.
 * @param[in]     dm_xyz      FP64 density in component-major order within each pair group.
 * @param[in]     boys        Device Boys tables indexed by total order.
 * @param[in]     pair_geom   Five FP64 planes holding the ij center, inverse exponent and weight.
 * @param[in]     npairs_tot  Total orbital pair count and pair_geom plane stride.
 * @param[in]     group_p0    First orbital pair of the angular group.
 * @param[in]     group_p1    Exclusive end of the orbital pair group.
 * @param[in]     group_loc0  Base of the group in dm_xyz, with component stride group_p1-group_p0.
 * @param[in]     kbatches    int4 rows (center group, first shell, exclusive end, unused).
 * @param[in]     n_kbatches  Number of auxiliary batches in this task.
 * @param[in]     atom_xyzm   double4 rows (x, y, z, largest inverse exponent) per shell group.
 * @param[in]     aux_vw      Per auxiliary shell, inverse exponent v and weight v^(3/2).
 * @param[in]     aux_ak_ck   Auxiliary exponent and contraction coefficient per shell.
 * @param[in]     aux_ao_off  First Cartesian output index of each auxiliary shell.
 * @param[in]     spherical   Nonzero when the auxiliary basis uses spherical projection.
 */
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
            dm_radial_moments<LIJ>(m, d_ptr, group_npairs, x, y, z);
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
                if (sph) contract_dm_spherical<LIJ, LK>(sum, d, f, x, y, z);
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

/**
 * Split the center range to approach 432 blocks on small grids. Cap the split at 16 and at the
 * group count to limit partial output updates.
 *
 * @param[in,out] vj_xyz          Orbital Hermite output, component-major within each chunk.
 * @param[in]     aux_xyz         Transformed auxiliary coefficients in shell order.
 * @param[in]     aux_xyz_loc     Starting coefficient offset for each auxiliary shell.
 * @param[in]     boys            Device Boys tables indexed by total order.
 * @param[in]     pair_geom       Five FP64 planes holding the ij center, inverse exponent and
 *                                weight.
 * @param[in]     npairs_tot      Total orbital pair count and pair_geom plane stride.
 * @param[in]     pair_tiles      int4 rows (chunk begin, end, coefficient base, pair suboffset).
 * @param[in]     n_pair_tiles    Number of pair tiles in this task.
 * @param[in]     atom_xyzm       double4 rows (x, y, z, largest inverse exponent) per shell group.
 * @param[in]     atom_srange     Half-open auxiliary shell range per same-center group.
 * @param[in]     atom_start_all  First same-center group for this task.
 * @param[in]     n_atoms_all     Number of same-center groups assigned to this task.
 * @param[in]     aux_vw          Per auxiliary shell, inverse exponent v and weight v^(3/2).
 * @param[in]     spherical       Nonzero when the auxiliary basis uses spherical projection.
 * @param[in]     st              CUDA stream for this task.
 */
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

/**
 * Split the pair range to approach 432 blocks. Limit partial reductions to at most 64 splits and
 * ceil(group size/512).
 *
 * @param[in,out] vj_aux      Cartesian auxiliary output before recontraction.
 * @param[in]     dm_xyz      FP64 density in component-major order within each pair group.
 * @param[in]     boys        Device Boys tables indexed by total order.
 * @param[in]     pair_geom   Five FP64 planes holding the ij center, inverse exponent and weight.
 * @param[in]     npairs_tot  Total orbital pair count and pair_geom plane stride.
 * @param[in]     group_p0    First orbital pair of the angular group.
 * @param[in]     group_p1    Exclusive end of the orbital pair group.
 * @param[in]     group_loc0  Base of the group in dm_xyz, with component stride group_p1-group_p0.
 * @param[in]     kbatches    int4 rows (center group, first shell, exclusive end, unused).
 * @param[in]     n_kbatches  Number of auxiliary batches in this task.
 * @param[in]     atom_xyzm   double4 rows (x, y, z, largest inverse exponent) per shell group.
 * @param[in]     aux_vw      Per auxiliary shell, inverse exponent v and weight v^(3/2).
 * @param[in]     aux_ak_ck   Auxiliary exponent and contraction coefficient per shell.
 * @param[in]     aux_ao_off  First Cartesian output index of each auxiliary shell.
 * @param[in]     spherical   Nonzero when the auxiliary basis uses spherical projection.
 * @param[in]     st          CUDA stream for this task.
 */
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

/**
 * Submit full-range FP64 tasks for auxiliary-to-pair contraction. The caller routes unsupported
 * order combinations separately.
 *
 * @param[in,out] vj_xyz       Orbital Hermite output, component-major within each chunk.
 * @param[in]     aux_xyz      Transformed auxiliary coefficients in shell order.
 * @param[in]     aux_xyz_loc  Starting coefficient offset for each auxiliary shell.
 * @param[in]     boys         Device Boys tables indexed by total order.
 * @param[in]     pair_geom    Five FP64 planes holding the ij center, inverse exponent and weight.
 * @param[in]     npairs_tot   Total orbital pair count and pair_geom plane stride.
 * @param[in]     pair_tiles   int4 rows (chunk begin, end, coefficient base, pair suboffset).
 * @param[in]     atom_xyzm    double4 rows (x, y, z, largest inverse exponent) per shell group.
 * @param[in]     atom_srange  Half-open auxiliary shell range per same-center group.
 * @param[in]     aux_vw       Per auxiliary shell, inverse exponent v and weight v^(3/2).
 * @param[in]     spherical    Nonzero when the auxiliary basis uses spherical projection.
 * @param[in]     ntasks       Number of host task descriptors.
 * @param[in]     tasks        Host [ntasks,6] rows (lij, lk, tile0, tile count, group0, group
 *                             count).
 * @param[in]     stream       CUDA stream for asynchronous launches.
 * @return Zero on success, nonzero for an unsupported task or launch error.
 */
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
    for (int t = 0; t < ntasks; ++t) {
        int lij     = tasks[t * 6 + 0];
        int lk      = tasks[t * 6 + 1];
        int tile0   = tasks[t * 6 + 2];
        int n_tiles = tasks[t * 6 + 3];
        int atom0   = tasks[t * 6 + 4];
        int n_atoms = tasks[t * 6 + 5];
#define CASE_AUX(I, K) case (I)*10 + (K): \
        md_3c2e::launch_auxvec_one<I, K>(vj_xyz, aux_xyz, aux_xyz_loc, boys, pair_geom, npairs_tot, \
            pair_tiles + tile0, n_tiles, atom_xyzm, atom_srange, atom0, n_atoms, aux_vw, spherical, stream); break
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

    return cudaGetLastError() != cudaSuccess;
}

/**
 * Submit full-range FP64 tasks for pair-to-auxiliary contraction. The caller routes unsupported
 * order combinations separately.
 *
 * @param[in,out] vj_aux      Cartesian auxiliary output before recontraction.
 * @param[in]     dm_xyz      FP64 density in component-major order within each pair group.
 * @param[in]     boys        Device Boys tables indexed by total order.
 * @param[in]     pair_geom   Five FP64 planes holding the ij center, inverse exponent and weight.
 * @param[in]     npairs_tot  Total orbital pair count and pair_geom plane stride.
 * @param[in]     kbatches    int4 rows (center group, first shell, exclusive end, unused).
 * @param[in]     atom_xyzm   double4 rows (x, y, z, largest inverse exponent) per shell group.
 * @param[in]     aux_vw      Per auxiliary shell, inverse exponent v and weight v^(3/2).
 * @param[in]     aux_ak_ck   Auxiliary exponent and contraction coefficient per shell.
 * @param[in]     aux_ao_off  First Cartesian output index of each auxiliary shell.
 * @param[in]     spherical   Nonzero when the auxiliary basis uses spherical projection.
 * @param[in]     ntasks      Number of host task descriptors.
 * @param[in]     tasks       Host [ntasks,7] rows (lij, lk, group_p0, group_p1, group_loc0, kb0,
 *                            batch count).
 * @param[in]     stream      CUDA stream for asynchronous launches.
 * @return Zero on success, nonzero for an unsupported task or launch error.
 */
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
    for (int t = 0; t < ntasks; ++t) {
        int lij        = tasks[t * 7 + 0];
        int lk         = tasks[t * 7 + 1];
        int group_p0   = tasks[t * 7 + 2];
        int group_p1   = tasks[t * 7 + 3];
        int group_loc0 = tasks[t * 7 + 4];
        int kb0        = tasks[t * 7 + 5];
        int n_kb       = tasks[t * 7 + 6];
#define CASE_DM(I, K) case (I)*10 + (K): \
        md_3c2e::launch_dm_one<I, K>(vj_aux, dm_xyz, boys, pair_geom, npairs_tot, \
            group_p0, group_p1, group_loc0, kbatches + kb0, n_kb, \
            atom_xyzm, aux_vw, aux_ak_ck, aux_ao_off, spherical, stream); break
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

    return cudaGetLastError() != cudaSuccess;
}

} // extern "C"
