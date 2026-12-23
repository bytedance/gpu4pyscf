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

#pragma once
#include "gvhf-md/boys_mixed.cuh"

// Combined order LIJ + LK for the specialized three-center kernels.
__device__ static constexpr int boys_asymptotic_cutoff_3c(int order)
{
    constexpr int cutoff[] = {36, 40, 44, 47, 50, 52, 55, 57, 60};
    return cutoff[order];
}

/**
 * Index the symmetric quadratic coefficients in contract_d.
 *
 * @param[in] j  First Cartesian axis (0, 1, 2 for x, y, z).
 * @param[in] k  Second Cartesian axis.
 * @return Row 1 through 6 in xx, xy, xz, yy, yz, zz order. Row 0 holds scalar and trace terms.
 */
__device__ static constexpr int d_seed_row(int j, int k)
{
    int lo = j < k ? j : k;
    int hi = j < k ? k : j;
    return lo == 0 ? 1 + hi : lo == 1 ? 3 + hi : 6;
}

/**
 * Add the terms from lowering one orbital index in the Hermite recurrence
 * R_(a+e_j) = x_j R_a^(1) + a_j R_(a-e_j)^(1). The caller has already
 * contracted the displacement term, which differs for p and d shells.
 *
 * @param[in,out] sum    Orbital Hermite coefficients through order LIJ.
 * @param[in]     seeds  Radial sequences for the three first derivatives.
 * @param[in]     x      Pair center minus auxiliary center along x.
 * @param[in]     y      Corresponding y displacement.
 * @param[in]     z      Corresponding z displacement.
 */
template<int LIJ, class T>
__device__ static inline void add_lowered_terms(T *sum, const T seeds[3][LIJ+1],
                                                T x, T y, T z)
{
    if constexpr (LIJ > 0) {
        constexpr HermiteComponents<LIJ-1> terms;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            T r[nf3(LIJ-1)];
            hermite_R<LIJ-1>(r, seeds[j], x, y, z);
#pragma unroll
            for (int i = 0; i < nf3(LIJ-1); ++i) {
                Component a = terms.xyz[i];
                int q = addr<LIJ>(a.x+(j==0), a.y+(j==1), a.z+(j==2));
                sum[q] += (1 + (j == 0 ? a.x : j == 1 ? a.y : a.z)) * r[i];
            }
        }
    }
}

/**
 * Contract the three p components before building the orbital Hermite tensor.
 *
 * @param[out] sum    Orbital Hermite coefficients through order LIJ.
 * @param[in]  seeds  Radial sequences for x, y and z, including the auxiliary phase.
 * @param[in]  x      Pair center minus auxiliary center along x.
 * @param[in]  y      Corresponding y displacement.
 * @param[in]  z      Corresponding z displacement.
 */
template<int LIJ, class T>
__device__ static inline void contract_p(T *sum, const T seeds[3][LIJ+1], T x, T y, T z)
{
    T radial[LIJ+1];
#pragma unroll
    for (int n = 0; n <= LIJ; ++n)
        radial[n] = x*seeds[0][n] + y*seeds[1][n] + z*seeds[2][n];
    hermite_R<LIJ>(sum, radial, x, y, z);
    add_lowered_terms<LIJ>(sum, seeds, x, y, z);
}

/**
 * Apply the p recurrence twice. For each quadratic Q, g is its gradient
 * and Q = (x*g_x + y*g_y + z*g_z)/2. Lowering both orbital indices gives
 * the final second-derivative term.
 *
 * @param[out] sum        Orbital Hermite coefficients through order LIJ.
 * @param[in]  seeds      Radial rows for scalar plus trace, xx, xy, xz, yy, yz, zz.
 * @param[in]  x          Pair center minus auxiliary center along x.
 * @param[in]  y          Corresponding y displacement.
 * @param[in]  z          Corresponding z displacement.
 * @param[in]  spherical  Omit the trace annihilated by spherical projection.
 */
template<int LIJ, class T>
__device__ static inline void contract_d(T *sum, const T seeds[7][LIJ+1],
                                       T x, T y, T z, bool spherical=false)
{
    T xyz[] = {x,y,z};
    T g[3][LIJ+1] = {};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
#pragma unroll
            for (int n = 0; n <= LIJ; ++n)
                g[j][n] += ((1+(j==k)) * xyz[k]) * seeds[d_seed_row(j,k)][n];
        }
    }
    T radial[LIJ+1];
#pragma unroll
    for (int n = 0; n <= LIJ; ++n) {
        radial[n] = .5f * (x*g[0][n] + y*g[1][n] + z*g[2][n]);
        if (!spherical) radial[n] += seeds[0][n];
    }
    hermite_R<LIJ>(sum, radial, x, y, z);
    add_lowered_terms<LIJ>(sum, g, x, y, z);
    if constexpr (LIJ >= 2) {
        constexpr HermiteComponents<LIJ-2> terms;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
#pragma unroll
            for (int k = j; k < 3; ++k) {
                T r[nf3(LIJ-2)];
                hermite_R<LIJ-2>(r, seeds[d_seed_row(j,k)], x, y, z);
#pragma unroll
                for (int i = 0; i < nf3(LIJ-2); ++i) {
                    Component a = terms.xyz[i];
                    int q = addr<LIJ>(a.x+(j==0)+(k==0), a.y+(j==1)+(k==1), a.z+(j==2)+(k==2));
                    int u = 1 + (j == 0 ? a.x : j == 1 ? a.y : a.z);
                    int v = 1 + (k == 0 ? a.x : k == 1 ? a.y : a.z) + (k==j);
                    sum[q] += (u*v)*r[i];
                }
            }
        }
    }
}

/**
 * Project the density onto a spherical auxiliary target. Solid harmonics
 * are traceless, so omit contractions between two target axes. Traces of
 * the orbital density still contribute to the radial coefficients.
 *
 * @param[in,out] sum  Degree LK auxiliary components before spherical projection.
 * @param[in]     dm   Orbital Hermite density through order LIJ (0, 1 or 2).
 * @param[in]     f    Scaled radial seeds through order LIJ + LK.
 * @param[in]     x    Signed center displacement along x.
 * @param[in]     y    Corresponding y displacement.
 * @param[in]     z    Corresponding z displacement.
 */
template<int LIJ, int LK, class T>
__device__ static inline void contract_dm_spherical(T *sum, const T *dm, const T *f,
        T x, T y, T z)
{
    constexpr HermiteComponents<LK> terms;
    T r[nf3(LK)], v[nf3(LK)], g[3][nf3(LK)];
    T xyz[] = {x,y,z};
    r[0] = T{1};
    v[0] = dm[0]*f[LK];
    if constexpr (LIJ >= 1) {
        T first = {}, second = {};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            T linear = dm[derivative<LIJ>(j)];
            g[j][0] = linear*f[LK];
            if constexpr (LIJ == 2) {
                T h = {};
#pragma unroll
                for (int k = 0; k < 3; ++k)
                    h += (1+(k==j))*dm[derivative<2>(j,k)]*xyz[k];
                g[j][0] += h*f[LK+1];
                first += dm[derivative<2>(j,j)];
                second += xyz[j]*h;
            }
            first += xyz[j]*linear;
        }
        v[0] += first*f[LK+1];
        if constexpr (LIJ == 2) v[0] += .5f*second*f[LK+2];
    }
#pragma unroll
    for (int i = 1; i < nf3(LK); ++i) {
        Component a = terms.xyz[i];
        int j = a.x ? 0 : a.y ? 1 : 2;
        int h = addr<LK>(a.x-(j==0),a.y-(j==1),a.z-(j==2));
        r[i] = xyz[j]*r[h];
        v[i] = xyz[j]*v[h];
        if constexpr (LIJ == 1) v[i] += g[j][0]*r[h];
        if constexpr (LIJ == 2) {
            v[i] += g[j][h];
#pragma unroll
            for (int k = 0; k < 3; ++k)
                g[k][i] = xyz[j]*g[k][h] + (1+(j==k))*dm[derivative<2>(j,k)]*f[LK]*r[h];
        }
        if (a.x+a.y+a.z == LK) {
            if constexpr (LIJ > 0 && LK%2) sum[i] -= v[i];
            else sum[i] += v[i];
        }
    }
}

/**
 * Evaluate the homogeneous auxiliary polynomial and, for LIJ = 1, its
 * gradient. Spherical f and g sources have no lower-degree or trace terms.
 *
 * @param[in,out] sum  Orbital Hermite components through order LIJ (0 or 1).
 * @param[in]     aux  Auxiliary Hermite coefficients with only degree LK populated.
 * @param[in]     f    Scaled radial seeds through order LIJ + LK.
 * @param[in]     x    Signed center displacement along x.
 * @param[in]     y    Corresponding y displacement.
 * @param[in]     z    Corresponding z displacement.
 */
template<int LIJ, int LK, class T>
__device__ static inline void contract_aux_spherical(T *sum, const T *aux,
        const T *f, T x, T y, T z)
{
    constexpr HermiteComponents<LK> terms;
    T p[] = {x,y,z};
    T mon[nf3(LK)];
    mon[0] = T{1};
#pragma unroll
    for (int i = 1; i < nf3(LK); ++i) {
        Component b = terms.xyz[i];
        int j = b.x ? 0 : b.y ? 1 : 2;
        int h = addr<LK>(b.x-(j==0),b.y-(j==1),b.z-(j==2));
        mon[i] = p[j]*mon[h];
    }
    T v = {}, grad[3] = {};
#pragma unroll
    for (int i = 0; i < nf3(LK); ++i) {
        Component b = terms.xyz[i];
        if (b.x+b.y+b.z != LK) continue;
        v += aux[i] * mon[i];
        if constexpr (LIJ == 1) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                int k = j == 0 ? b.x : j == 1 ? b.y : b.z;
                if (!k) continue;
                int h = addr<LK>(b.x-(j==0),b.y-(j==1),b.z-(j==2));
                grad[j] += k*aux[i]*mon[h];
            }
        }
    }
    constexpr int sign = LIJ == 1 && LK%2 ? -1 : 1;
    sum[0] += sign*(v*f[LK]);
    if constexpr (LIJ == 1) {
#pragma unroll
        for (int j = 0; j < 3; ++j) sum[3-j] += sign*(p[j]*(v*f[LK+1]) + grad[j]*f[LK]);
    }
}

/**
 * Group the density contraction by radial order so shells at the same
 * center can reuse the moments with different exponent-dependent seeds.
 * For displacement r and radial seeds f,
 *   sum_a dm[a] R_a(r) = sum_n moments[n] f[n].
 * Through order four, evaluate the polynomials in Horner form to avoid
 * indexing temporary coefficient tables in the inner loop.
 *
 * @param[out] moments    LIJ+1 coefficients in ascending radial order.
 * @param[in]  dm         Orbital Hermite density with z varying fastest.
 * @param[in]  dm_stride  Spacing between components in elements.
 * @param[in]  x          Pair center minus auxiliary center along x.
 * @param[in]  y          Corresponding y displacement.
 * @param[in]  z          Corresponding z displacement.
 */
template<int LIJ, class T>
__device__ static inline void dm_radial_moments(T *moments, const T *dm, int dm_stride,
                                                T x, T y, T z)
{
    moments[0] = dm[0];
    if constexpr (LIJ == 0) return;

    T dx = dm[addr<LIJ>(1,0,0)*dm_stride];
    T dy = dm[addr<LIJ>(0,1,0)*dm_stride];
    T dz = dm[addr<LIJ>(0,0,1)*dm_stride];
    if constexpr (LIJ == 1) {
        moments[1] = x*dx + (y*dy + z*dz);
        return;
    }

    T dxx = dm[addr<LIJ>(2,0,0)*dm_stride];
    T dxy = dm[addr<LIJ>(1,1,0)*dm_stride];
    T dxz = dm[addr<LIJ>(1,0,1)*dm_stride];
    T dyy = dm[addr<LIJ>(0,2,0)*dm_stride];
    T dyz = dm[addr<LIJ>(0,1,1)*dm_stride];
    T dzz = dm[addr<LIJ>(0,0,2)*dm_stride];
    moments[1] = x*dx + (y*dy + (z*dz + dzz + dyy + dxx));
    if constexpr (LIJ == 2) {
        moments[2] = x*(x*dxx + (y*dxy + z*dxz)) + (y*(y*dyy + z*dyz) + z*(z*dzz));
        return;
    }

    T dxxx = dm[addr<LIJ>(3,0,0)*dm_stride];
    T dxxy = dm[addr<LIJ>(2,1,0)*dm_stride];
    T dxxz = dm[addr<LIJ>(2,0,1)*dm_stride];
    T dxyy = dm[addr<LIJ>(1,2,0)*dm_stride];
    T dxyz = dm[addr<LIJ>(1,1,1)*dm_stride];
    T dxzz = dm[addr<LIJ>(1,0,2)*dm_stride];
    T dyyy = dm[addr<LIJ>(0,3,0)*dm_stride];
    T dyyz = dm[addr<LIJ>(0,2,1)*dm_stride];
    T dyzz = dm[addr<LIJ>(0,1,2)*dm_stride];
    T dzzz = dm[addr<LIJ>(0,0,3)*dm_stride];
    T trace_x = dxzz + dxyy + 3*dxxx;
    T trace_y = dyzz + dxxy + 3*dyyy;
    T trace_z = dyyz + dxxz + 3*dzzz;
    T qx = x*dxx + (y*dxy + (z*dxz + trace_x));
    T qy = y*dyy + (z*dyz + trace_y);
    T qz = z*dzz + trace_z;
    if constexpr (LIJ == 3) {
        moments[2] = x*qx + (y*qy + z*qz);
        T cx = x*(x*dxxx + (y*dxxy + z*dxxz)) + (y*(y*dxyy + z*dxyz) + z*(z*dxzz));
        T cy = y*(y*dyyy + z*dyyz) + z*(z*dyzz);
        moments[3] = x*cx + (y*cy + z*(z*(z*dzzz)));
        return;
    }

    T dxxxx = dm[addr<LIJ>(4,0,0)*dm_stride];
    T dxxxy = dm[addr<LIJ>(3,1,0)*dm_stride];
    T dxxxz = dm[addr<LIJ>(3,0,1)*dm_stride];
    T dxxyy = dm[addr<LIJ>(2,2,0)*dm_stride];
    T dxxyz = dm[addr<LIJ>(2,1,1)*dm_stride];
    T dxxzz = dm[addr<LIJ>(2,0,2)*dm_stride];
    T dxyyy = dm[addr<LIJ>(1,3,0)*dm_stride];
    T dxyyz = dm[addr<LIJ>(1,2,1)*dm_stride];
    T dxyzz = dm[addr<LIJ>(1,1,2)*dm_stride];
    T dxzzz = dm[addr<LIJ>(1,0,3)*dm_stride];
    T dyyyy = dm[addr<LIJ>(0,4,0)*dm_stride];
    T dyyyz = dm[addr<LIJ>(0,3,1)*dm_stride];
    T dyyzz = dm[addr<LIJ>(0,2,2)*dm_stride];
    T dyzzz = dm[addr<LIJ>(0,1,3)*dm_stride];
    T dzzzz = dm[addr<LIJ>(0,0,4)*dm_stride];
    T trace2 = dyyzz + dxxzz + dxxyy + 3*(dzzzz + dyyyy + dxxxx);
    moments[2] = x*qx + (y*qy + (z*qz + trace2));

    T trace_xx = dxxzz + dxxyy + 6*dxxxx;
    T trace_xy = dxyzz + 3*(dxyyy + dxxxy);
    T trace_xz = dxyyz + 3*(dxzzz + dxxxz);
    T trace_yy = dyyzz + dxxyy + 6*dyyyy;
    T trace_yz = dxxyz + 3*(dyzzz + dyyyz);
    T trace_zz = dyyzz + dxxzz + 6*dzzzz;
    T cx = x*(x*dxxx + (y*dxxy + (z*dxxz + trace_xx)))
         + (y*(y*dxyy + (z*dxyz + trace_xy)) + z*(z*dxzz + trace_xz));
    T cy = y*(y*dyyy + (z*dyyz + trace_yy)) + z*(z*dyzz + trace_yz);
    moments[3] = x*cx + (y*cy + z*(z*(z*dzzz + trace_zz)));

    T quartic_xx = x*(x*dxxxx + (y*dxxxy + z*dxxxz))
                 + (y*(y*dxxyy + z*dxxyz) + z*(z*dxxzz));
    T quartic_xy = y*(y*dxyyy + z*dxyyz) + z*(z*dxyzz);
    T quartic_x = x*quartic_xx + (y*quartic_xy + z*(z*(z*dxzzz)));
    T quartic_y = y*(y*(y*dyyyy + z*dyyyz) + z*(z*dyyzz)) + z*(z*(z*dyzzz));
    moments[4] = x*quartic_x + (y*quartic_y + z*(z*(z*(z*dzzzz))));
}

// Keep the order-5 and order-6 polynomials unrolled for both precisions.
template<int L, class T>
__device__ static inline void dm_batch_radial_moments(T *m, const T *d, int s, T x, T y, T z)
{
    if constexpr (L <= 4) {
        dm_radial_moments<L>(m, d, s, x, y, z);
    }
    else if constexpr (L == 5) {
        m[0] = d[0*s];
        m[1] = (x*(d[21*s]) + (y*(d[6*s]) + (z*(d[1*s]) + d[2*s] + d[11*s] + d[36*s])));
        m[2] = (x*((x*(d[36*s]) + (y*(d[26*s]) + (z*(d[22*s]) + (d[23*s] + d[30*s] + 3*d[46*s]))))) + (y*((y*(d[11*s]) + (z*(d[7*s]) + (d[8*s] + d[40*s] + 3*d[15*s])))) + (z*((z*(d[2*s]) + (d[12*s] + d[37*s] + 3*d[3*s]))) + (d[13*s] + d[38*s] + d[43*s] + 3*(d[4*s] + d[18*s] + d[52*s])))));
        m[3] = (x*((x*((x*(d[46*s]) + (y*(d[40*s]) + (z*(d[37*s]) + (d[38*s] + d[43*s] + 6*d[52*s]))))) + (y*((y*(d[30*s]) + (z*(d[27*s]) + (d[28*s] + 3*(d[33*s] + d[49*s]))))) + (z*((z*(d[23*s]) + (d[31*s] + 3*(d[24*s] + d[47*s])))) + (d[32*s] + 3*(d[25*s] + d[35*s] + d[48*s] + d[51*s]) + 15*d[55*s]))))) + (y*((y*((y*(d[15*s]) + (z*(d[12*s]) + (d[13*s] + d[43*s] + 6*d[18*s])))) + (z*((z*(d[8*s]) + (d[41*s] + 3*(d[9*s] + d[16*s])))) + (d[42*s] + 3*(d[10*s] + d[17*s] + d[45*s] + d[54*s]) + 15*d[20*s])))) + z*((z*((z*(d[3*s]) + (d[13*s] + d[38*s] + 6*d[4*s]))) + (d[44*s] + 3*(d[14*s] + d[19*s] + d[39*s] + d[53*s]) + 15*d[5*s])))));
        m[4] = (x*((x*((x*((x*(d[52*s]) + (y*(d[49*s]) + (z*(d[47*s]) + (d[48*s] + d[51*s] + 10*d[55*s]))))) + (y*((y*(d[43*s]) + (z*(d[41*s]) + (d[42*s] + 3*d[45*s] + 6*d[54*s])))) + z*((z*(d[38*s]) + (d[44*s] + 3*d[39*s] + 6*d[53*s])))))) + (y*((y*((y*(d[33*s]) + (z*(d[31*s]) + (d[32*s] + 3*d[51*s] + 6*d[35*s])))) + z*((z*(d[28*s]) + 3*(d[29*s] + d[34*s] + d[50*s]))))) + z*(z*((z*(d[24*s]) + (d[32*s] + 3*d[48*s] + 6*d[25*s]))))))) + (y*((y*((y*((y*(d[18*s]) + (z*(d[16*s]) + (d[17*s] + d[45*s] + 10*d[20*s])))) + z*((z*(d[13*s]) + (d[44*s] + 3*d[14*s] + 6*d[19*s]))))) + z*(z*((z*(d[9*s]) + (d[42*s] + 3*d[17*s] + 6*d[10*s])))))) + z*(z*(z*((z*(d[4*s]) + (d[14*s] + d[39*s] + 10*d[5*s])))))));
        m[5] = (x*((x*((x*((x*((x*(d[55*s]) + (y*(d[54*s]) + z*(d[53*s])))) + (y*((y*(d[51*s]) + z*(d[50*s]))) + z*(z*(d[48*s]))))) + (y*((y*((y*(d[45*s]) + z*(d[44*s]))) + z*(z*(d[42*s])))) + z*(z*(z*(d[39*s])))))) + (y*((y*((y*((y*(d[35*s]) + z*(d[34*s]))) + z*(z*(d[32*s])))) + z*(z*(z*(d[29*s]))))) + z*(z*(z*(z*(d[25*s]))))))) + (y*((y*((y*((y*((y*(d[20*s]) + z*(d[19*s]))) + z*(z*(d[17*s])))) + z*(z*(z*(d[14*s]))))) + z*(z*(z*(z*(d[10*s])))))) + z*(z*(z*(z*(z*(d[5*s])))))));
    }
    else if constexpr (L == 6) {
        m[0] = d[0*s];
        m[1] = (x*(d[28*s]) + (y*(d[7*s]) + (z*(d[1*s]) + d[2*s] + d[13*s] + d[49*s])));
        m[2] = (x*((x*(d[49*s]) + (y*(d[34*s]) + (z*(d[29*s]) + (d[30*s] + d[39*s] + 3*d[64*s]))))) + (y*((y*(d[13*s]) + (z*(d[8*s]) + (d[9*s] + d[54*s] + 3*d[18*s])))) + (z*((z*(d[2*s]) + (d[14*s] + d[50*s] + 3*d[3*s]))) + (d[15*s] + d[51*s] + d[58*s] + 3*(d[4*s] + d[22*s] + d[74*s])))));
        m[3] = (x*((x*((x*(d[64*s]) + (y*(d[54*s]) + (z*(d[50*s]) + (d[51*s] + d[58*s] + 6*d[74*s]))))) + (y*((y*(d[39*s]) + (z*(d[35*s]) + (d[36*s] + 3*(d[43*s] + d[68*s]))))) + (z*((z*(d[30*s]) + (d[40*s] + 3*(d[31*s] + d[65*s])))) + (d[41*s] + 3*(d[32*s] + d[46*s] + d[66*s] + d[71*s]) + 15*d[80*s]))))) + (y*((y*((y*(d[18*s]) + (z*(d[14*s]) + (d[15*s] + d[58*s] + 6*d[22*s])))) + (z*((z*(d[9*s]) + (d[55*s] + 3*(d[10*s] + d[19*s])))) + (d[56*s] + 3*(d[11*s] + d[20*s] + d[61*s] + d[77*s]) + 15*d[25*s])))) + (z*((z*((z*(d[3*s]) + (d[15*s] + d[51*s] + 6*d[4*s]))) + (d[59*s] + 3*(d[16*s] + d[23*s] + d[52*s] + d[75*s]) + 15*d[5*s]))) + (d[60*s] + 3*(d[17*s] + d[24*s] + d[53*s] + d[63*s] + d[76*s] + d[79*s]) + 15*(d[6*s] + d[27*s] + d[83*s])))));
        m[4] = (x*((x*((x*((x*(d[74*s]) + (y*(d[68*s]) + (z*(d[65*s]) + (d[66*s] + d[71*s] + 10*d[80*s]))))) + (y*((y*(d[58*s]) + (z*(d[55*s]) + (d[56*s] + 3*d[61*s] + 6*d[77*s])))) + (z*((z*(d[51*s]) + (d[59*s] + 3*d[52*s] + 6*d[75*s]))) + (d[60*s] + 3*(d[53*s] + d[63*s]) + 6*(d[76*s] + d[79*s]) + 45*d[83*s]))))) + (y*((y*((y*(d[43*s]) + (z*(d[40*s]) + (d[41*s] + 3*d[71*s] + 6*d[46*s])))) + (z*((z*(d[36*s]) + 3*(d[37*s] + d[44*s] + d[69*s]))) + (3*(d[38*s] + d[45*s] + d[70*s]) + 9*d[73*s] + 15*(d[48*s] + d[82*s]))))) + z*((z*((z*(d[31*s]) + (d[41*s] + 3*d[66*s] + 6*d[32*s]))) + (3*(d[42*s] + d[47*s] + d[72*s]) + 9*d[67*s] + 15*(d[33*s] + d[81*s]))))))) + (y*((y*((y*((y*(d[22*s]) + (z*(d[19*s]) + (d[20*s] + d[61*s] + 10*d[25*s])))) + (z*((z*(d[15*s]) + (d[59*s] + 3*d[16*s] + 6*d[23*s]))) + (d[60*s] + 3*(d[17*s] + d[79*s]) + 6*(d[24*s] + d[63*s]) + 45*d[27*s])))) + z*((z*((z*(d[10*s]) + (d[56*s] + 3*d[20*s] + 6*d[11*s]))) + (3*(d[57*s] + d[62*s] + d[78*s]) + 9*d[21*s] + 15*(d[12*s] + d[26*s])))))) + z*(z*((z*((z*(d[4*s]) + (d[16*s] + d[52*s] + 10*d[5*s]))) + (d[60*s] + 3*(d[24*s] + d[76*s]) + 6*(d[17*s] + d[53*s]) + 45*d[6*s]))))));
        m[5] = (x*((x*((x*((x*((x*(d[80*s]) + (y*(d[77*s]) + (z*(d[75*s]) + (d[76*s] + d[79*s] + 15*d[83*s]))))) + (y*((y*(d[71*s]) + (z*(d[69*s]) + (d[70*s] + 3*d[73*s] + 10*d[82*s])))) + z*((z*(d[66*s]) + (d[72*s] + 3*d[67*s] + 10*d[81*s])))))) + (y*((y*((y*(d[61*s]) + (z*(d[59*s]) + (d[60*s] + 6*(d[63*s] + d[79*s]))))) + z*((z*(d[56*s]) + (3*(d[57*s] + d[62*s]) + 6*d[78*s]))))) + z*(z*((z*(d[52*s]) + (d[60*s] + 6*(d[53*s] + d[76*s])))))))) + (y*((y*((y*((y*(d[46*s]) + (z*(d[44*s]) + (d[45*s] + 3*d[73*s] + 10*d[48*s])))) + z*((z*(d[41*s]) + (3*(d[42*s] + d[72*s]) + 6*d[47*s]))))) + z*(z*((z*(d[37*s]) + (3*(d[45*s] + d[70*s]) + 6*d[38*s])))))) + z*(z*(z*((z*(d[32*s]) + (d[42*s] + 3*d[67*s] + 10*d[33*s])))))))) + (y*((y*((y*((y*((y*(d[25*s]) + (z*(d[23*s]) + (d[24*s] + d[63*s] + 15*d[27*s])))) + z*((z*(d[20*s]) + (d[62*s] + 3*d[21*s] + 10*d[26*s]))))) + z*(z*((z*(d[16*s]) + (d[60*s] + 6*(d[17*s] + d[24*s]))))))) + z*(z*(z*((z*(d[11*s]) + (d[57*s] + 3*d[21*s] + 10*d[12*s]))))))) + z*(z*(z*(z*((z*(d[5*s]) + (d[17*s] + d[53*s] + 15*d[6*s]))))))));
        m[6] = (x*((x*((x*((x*((x*((x*(d[83*s]) + (y*(d[82*s]) + z*(d[81*s])))) + (y*((y*(d[79*s]) + z*(d[78*s]))) + z*(z*(d[76*s]))))) + (y*((y*((y*(d[73*s]) + z*(d[72*s]))) + z*(z*(d[70*s])))) + z*(z*(z*(d[67*s])))))) + (y*((y*((y*((y*(d[63*s]) + z*(d[62*s]))) + z*(z*(d[60*s])))) + z*(z*(z*(d[57*s]))))) + z*(z*(z*(z*(d[53*s]))))))) + (y*((y*((y*((y*((y*(d[48*s]) + z*(d[47*s]))) + z*(z*(d[45*s])))) + z*(z*(z*(d[42*s]))))) + z*(z*(z*(z*(d[38*s])))))) + z*(z*(z*(z*(z*(d[33*s])))))))) + (y*((y*((y*((y*((y*((y*(d[27*s]) + z*(d[26*s]))) + z*(z*(d[24*s])))) + z*(z*(z*(d[21*s]))))) + z*(z*(z*(z*(d[17*s])))))) + z*(z*(z*(z*(z*(d[12*s]))))))) + z*(z*(z*(z*(z*(z*(d[6*s]))))))));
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
    else if constexpr (L == 5) {
        g[0][0] = d[21*s];
        g[0][1] = (x*(2*d[36*s]) + (y*(d[26*s]) + (z*(d[22*s]) + (d[23*s] + d[30*s] + 3*d[46*s]))));
        g[0][2] = (x*((x*(3*d[46*s]) + (y*(2*d[40*s]) + (z*(2*d[37*s]) + (2*(d[38*s] + d[43*s]) + 12*d[52*s]))))) + (y*((y*(d[30*s]) + (z*(d[27*s]) + (d[28*s] + 3*(d[33*s] + d[49*s]))))) + (z*((z*(d[23*s]) + (d[31*s] + 3*(d[24*s] + d[47*s])))) + (d[32*s] + 3*(d[25*s] + d[35*s] + d[48*s] + d[51*s]) + 15*d[55*s]))));
        g[0][3] = (x*((x*((x*(4*d[52*s]) + (y*(3*d[49*s]) + (z*(3*d[47*s]) + (3*(d[48*s] + d[51*s]) + 30*d[55*s]))))) + (y*((y*(2*d[43*s]) + (z*(2*d[41*s]) + (2*d[42*s] + 6*d[45*s] + 12*d[54*s])))) + z*((z*(2*d[38*s]) + (2*d[44*s] + 6*d[39*s] + 12*d[53*s])))))) + (y*((y*((y*(d[33*s]) + (z*(d[31*s]) + (d[32*s] + 3*d[51*s] + 6*d[35*s])))) + z*((z*(d[28*s]) + (3*(d[29*s] + d[34*s] + d[50*s])))))) + z*(z*((z*(d[24*s]) + (d[32*s] + 3*d[48*s] + 6*d[25*s]))))));
        g[0][4] = (x*((x*((x*((x*(5*d[55*s]) + (y*(4*d[54*s]) + z*(4*d[53*s])))) + (y*((y*(3*d[51*s]) + z*(3*d[50*s]))) + z*(z*(3*d[48*s]))))) + (y*((y*((y*(2*d[45*s]) + z*(2*d[44*s]))) + z*(z*(2*d[42*s])))) + z*(z*(z*(2*d[39*s])))))) + (y*((y*((y*((y*(d[35*s]) + z*(d[34*s]))) + z*(z*(d[32*s])))) + z*(z*(z*(d[29*s]))))) + z*(z*(z*(z*(d[25*s]))))));
        g[1][0] = d[6*s];
        g[1][1] = (x*(d[26*s]) + (y*(2*d[11*s]) + (z*(d[7*s]) + (d[8*s] + d[40*s] + 3*d[15*s]))));
        g[1][2] = (x*((x*(d[40*s]) + (y*(2*d[30*s]) + (z*(d[27*s]) + (d[28*s] + 3*(d[33*s] + d[49*s])))))) + (y*((y*(3*d[15*s]) + (z*(2*d[12*s]) + (2*(d[13*s] + d[43*s]) + 12*d[18*s])))) + (z*((z*(d[8*s]) + (d[41*s] + 3*(d[9*s] + d[16*s])))) + (d[42*s] + 3*(d[10*s] + d[17*s] + d[45*s] + d[54*s]) + 15*d[20*s]))));
        g[1][3] = (x*((x*((x*(d[49*s]) + (y*(2*d[43*s]) + (z*(d[41*s]) + (d[42*s] + 3*d[45*s] + 6*d[54*s]))))) + (y*((y*(3*d[33*s]) + (z*(2*d[31*s]) + (2*d[32*s] + 6*d[51*s] + 12*d[35*s])))) + z*((z*(d[28*s]) + (3*(d[29*s] + d[34*s] + d[50*s]))))))) + (y*((y*((y*(4*d[18*s]) + (z*(3*d[16*s]) + (3*(d[17*s] + d[45*s]) + 30*d[20*s])))) + z*((z*(2*d[13*s]) + (2*d[44*s] + 6*d[14*s] + 12*d[19*s]))))) + z*(z*((z*(d[9*s]) + (d[42*s] + 3*d[17*s] + 6*d[10*s]))))));
        g[1][4] = (x*((x*((x*((x*(d[54*s]) + (y*(2*d[51*s]) + z*(d[50*s])))) + (y*((y*(3*d[45*s]) + z*(2*d[44*s]))) + z*(z*(d[42*s]))))) + (y*((y*((y*(4*d[35*s]) + z*(3*d[34*s]))) + z*(z*(2*d[32*s])))) + z*(z*(z*(d[29*s])))))) + (y*((y*((y*((y*(5*d[20*s]) + z*(4*d[19*s]))) + z*(z*(3*d[17*s])))) + z*(z*(z*(2*d[14*s]))))) + z*(z*(z*(z*(d[10*s]))))));
        g[2][0] = d[1*s];
        g[2][1] = (x*(d[22*s]) + (y*(d[7*s]) + (z*(2*d[2*s]) + (d[12*s] + d[37*s] + 3*d[3*s]))));
        g[2][2] = (x*((x*(d[37*s]) + (y*(d[27*s]) + (z*(2*d[23*s]) + (d[31*s] + 3*(d[24*s] + d[47*s])))))) + (y*((y*(d[12*s]) + (z*(2*d[8*s]) + (d[41*s] + 3*(d[9*s] + d[16*s]))))) + (z*((z*(3*d[3*s]) + (2*(d[13*s] + d[38*s]) + 12*d[4*s]))) + (d[44*s] + 3*(d[14*s] + d[19*s] + d[39*s] + d[53*s]) + 15*d[5*s]))));
        g[2][3] = (x*((x*((x*(d[47*s]) + (y*(d[41*s]) + (z*(2*d[38*s]) + (d[44*s] + 3*d[39*s] + 6*d[53*s]))))) + (y*((y*(d[31*s]) + (z*(2*d[28*s]) + (3*(d[29*s] + d[34*s] + d[50*s]))))) + z*((z*(3*d[24*s]) + (2*d[32*s] + 6*d[48*s] + 12*d[25*s])))))) + (y*((y*((y*(d[16*s]) + (z*(2*d[13*s]) + (d[44*s] + 3*d[14*s] + 6*d[19*s])))) + z*((z*(3*d[9*s]) + (2*d[42*s] + 6*d[17*s] + 12*d[10*s]))))) + z*(z*((z*(4*d[4*s]) + (3*(d[14*s] + d[39*s]) + 30*d[5*s]))))));
        g[2][4] = (x*((x*((x*((x*(d[53*s]) + (y*(d[50*s]) + z*(2*d[48*s])))) + (y*((y*(d[44*s]) + z*(2*d[42*s]))) + z*(z*(3*d[39*s]))))) + (y*((y*((y*(d[34*s]) + z*(2*d[32*s]))) + z*(z*(3*d[29*s])))) + z*(z*(z*(4*d[25*s])))))) + (y*((y*((y*((y*(d[19*s]) + z*(2*d[17*s]))) + z*(z*(3*d[14*s])))) + z*(z*(z*(4*d[10*s]))))) + z*(z*(z*(z*(5*d[5*s]))))));
    }
    else if constexpr (L == 6) {
        g[0][0] = d[28*s];
        g[0][1] = (x*(2*d[49*s]) + (y*(d[34*s]) + (z*(d[29*s]) + (d[30*s] + d[39*s] + 3*d[64*s]))));
        g[0][2] = (x*((x*(3*d[64*s]) + (y*(2*d[54*s]) + (z*(2*d[50*s]) + (2*(d[51*s] + d[58*s]) + 12*d[74*s]))))) + (y*((y*(d[39*s]) + (z*(d[35*s]) + (d[36*s] + 3*(d[43*s] + d[68*s]))))) + (z*((z*(d[30*s]) + (d[40*s] + 3*(d[31*s] + d[65*s])))) + (d[41*s] + 3*(d[32*s] + d[46*s] + d[66*s] + d[71*s]) + 15*d[80*s]))));
        g[0][3] = (x*((x*((x*(4*d[74*s]) + (y*(3*d[68*s]) + (z*(3*d[65*s]) + (3*(d[66*s] + d[71*s]) + 30*d[80*s]))))) + (y*((y*(2*d[58*s]) + (z*(2*d[55*s]) + (2*d[56*s] + 6*d[61*s] + 12*d[77*s])))) + (z*((z*(2*d[51*s]) + (2*d[59*s] + 6*d[52*s] + 12*d[75*s]))) + (2*d[60*s] + 6*(d[53*s] + d[63*s]) + 12*(d[76*s] + d[79*s]) + 90*d[83*s]))))) + (y*((y*((y*(d[43*s]) + (z*(d[40*s]) + (d[41*s] + 3*d[71*s] + 6*d[46*s])))) + (z*((z*(d[36*s]) + (3*(d[37*s] + d[44*s] + d[69*s])))) + (3*(d[38*s] + d[45*s] + d[70*s]) + 9*d[73*s] + 15*(d[48*s] + d[82*s]))))) + z*((z*((z*(d[31*s]) + (d[41*s] + 3*d[66*s] + 6*d[32*s]))) + (3*(d[42*s] + d[47*s] + d[72*s]) + 9*d[67*s] + 15*(d[33*s] + d[81*s]))))));
        g[0][4] = (x*((x*((x*((x*(5*d[80*s]) + (y*(4*d[77*s]) + (z*(4*d[75*s]) + (4*(d[76*s] + d[79*s]) + 60*d[83*s]))))) + (y*((y*(3*d[71*s]) + (z*(3*d[69*s]) + (3*d[70*s] + 9*d[73*s] + 30*d[82*s])))) + z*((z*(3*d[66*s]) + (3*d[72*s] + 9*d[67*s] + 30*d[81*s])))))) + (y*((y*((y*(2*d[61*s]) + (z*(2*d[59*s]) + (2*d[60*s] + 12*(d[63*s] + d[79*s]))))) + z*((z*(2*d[56*s]) + (6*(d[57*s] + d[62*s]) + 12*d[78*s]))))) + z*(z*((z*(2*d[52*s]) + (2*d[60*s] + 12*(d[53*s] + d[76*s])))))))) + (y*((y*((y*((y*(d[46*s]) + (z*(d[44*s]) + (d[45*s] + 3*d[73*s] + 10*d[48*s])))) + z*((z*(d[41*s]) + (3*(d[42*s] + d[72*s]) + 6*d[47*s]))))) + z*(z*((z*(d[37*s]) + (3*(d[45*s] + d[70*s]) + 6*d[38*s])))))) + z*(z*(z*((z*(d[32*s]) + (d[42*s] + 3*d[67*s] + 10*d[33*s])))))));
        g[0][5] = (x*((x*((x*((x*((x*(6*d[83*s]) + (y*(5*d[82*s]) + z*(5*d[81*s])))) + (y*((y*(4*d[79*s]) + z*(4*d[78*s]))) + z*(z*(4*d[76*s]))))) + (y*((y*((y*(3*d[73*s]) + z*(3*d[72*s]))) + z*(z*(3*d[70*s])))) + z*(z*(z*(3*d[67*s])))))) + (y*((y*((y*((y*(2*d[63*s]) + z*(2*d[62*s]))) + z*(z*(2*d[60*s])))) + z*(z*(z*(2*d[57*s]))))) + z*(z*(z*(z*(2*d[53*s]))))))) + (y*((y*((y*((y*((y*(d[48*s]) + z*(d[47*s]))) + z*(z*(d[45*s])))) + z*(z*(z*(d[42*s]))))) + z*(z*(z*(z*(d[38*s])))))) + z*(z*(z*(z*(z*(d[33*s])))))));
        g[1][0] = d[7*s];
        g[1][1] = (x*(d[34*s]) + (y*(2*d[13*s]) + (z*(d[8*s]) + (d[9*s] + d[54*s] + 3*d[18*s]))));
        g[1][2] = (x*((x*(d[54*s]) + (y*(2*d[39*s]) + (z*(d[35*s]) + (d[36*s] + 3*(d[43*s] + d[68*s])))))) + (y*((y*(3*d[18*s]) + (z*(2*d[14*s]) + (2*(d[15*s] + d[58*s]) + 12*d[22*s])))) + (z*((z*(d[9*s]) + (d[55*s] + 3*(d[10*s] + d[19*s])))) + (d[56*s] + 3*(d[11*s] + d[20*s] + d[61*s] + d[77*s]) + 15*d[25*s]))));
        g[1][3] = (x*((x*((x*(d[68*s]) + (y*(2*d[58*s]) + (z*(d[55*s]) + (d[56*s] + 3*d[61*s] + 6*d[77*s]))))) + (y*((y*(3*d[43*s]) + (z*(2*d[40*s]) + (2*d[41*s] + 6*d[71*s] + 12*d[46*s])))) + (z*((z*(d[36*s]) + (3*(d[37*s] + d[44*s] + d[69*s])))) + (3*(d[38*s] + d[45*s] + d[70*s]) + 9*d[73*s] + 15*(d[48*s] + d[82*s])))))) + (y*((y*((y*(4*d[22*s]) + (z*(3*d[19*s]) + (3*(d[20*s] + d[61*s]) + 30*d[25*s])))) + (z*((z*(2*d[15*s]) + (2*d[59*s] + 6*d[16*s] + 12*d[23*s]))) + (2*d[60*s] + 6*(d[17*s] + d[79*s]) + 12*(d[24*s] + d[63*s]) + 90*d[27*s])))) + z*((z*((z*(d[10*s]) + (d[56*s] + 3*d[20*s] + 6*d[11*s]))) + (3*(d[57*s] + d[62*s] + d[78*s]) + 9*d[21*s] + 15*(d[12*s] + d[26*s]))))));
        g[1][4] = (x*((x*((x*((x*(d[77*s]) + (y*(2*d[71*s]) + (z*(d[69*s]) + (d[70*s] + 3*d[73*s] + 10*d[82*s]))))) + (y*((y*(3*d[61*s]) + (z*(2*d[59*s]) + (2*d[60*s] + 12*(d[63*s] + d[79*s]))))) + z*((z*(d[56*s]) + (3*(d[57*s] + d[62*s]) + 6*d[78*s])))))) + (y*((y*((y*(4*d[46*s]) + (z*(3*d[44*s]) + (3*d[45*s] + 9*d[73*s] + 30*d[48*s])))) + z*((z*(2*d[41*s]) + (6*(d[42*s] + d[72*s]) + 12*d[47*s]))))) + z*(z*((z*(d[37*s]) + (3*(d[45*s] + d[70*s]) + 6*d[38*s]))))))) + (y*((y*((y*((y*(5*d[25*s]) + (z*(4*d[23*s]) + (4*(d[24*s] + d[63*s]) + 60*d[27*s])))) + z*((z*(3*d[20*s]) + (3*d[62*s] + 9*d[21*s] + 30*d[26*s]))))) + z*(z*((z*(2*d[16*s]) + (2*d[60*s] + 12*(d[17*s] + d[24*s]))))))) + z*(z*(z*((z*(d[11*s]) + (d[57*s] + 3*d[21*s] + 10*d[12*s])))))));
        g[1][5] = (x*((x*((x*((x*((x*(d[82*s]) + (y*(2*d[79*s]) + z*(d[78*s])))) + (y*((y*(3*d[73*s]) + z*(2*d[72*s]))) + z*(z*(d[70*s]))))) + (y*((y*((y*(4*d[63*s]) + z*(3*d[62*s]))) + z*(z*(2*d[60*s])))) + z*(z*(z*(d[57*s])))))) + (y*((y*((y*((y*(5*d[48*s]) + z*(4*d[47*s]))) + z*(z*(3*d[45*s])))) + z*(z*(z*(2*d[42*s]))))) + z*(z*(z*(z*(d[38*s]))))))) + (y*((y*((y*((y*((y*(6*d[27*s]) + z*(5*d[26*s]))) + z*(z*(4*d[24*s])))) + z*(z*(z*(3*d[21*s]))))) + z*(z*(z*(z*(2*d[17*s])))))) + z*(z*(z*(z*(z*(d[12*s])))))));
        g[2][0] = d[1*s];
        g[2][1] = (x*(d[29*s]) + (y*(d[8*s]) + (z*(2*d[2*s]) + (d[14*s] + d[50*s] + 3*d[3*s]))));
        g[2][2] = (x*((x*(d[50*s]) + (y*(d[35*s]) + (z*(2*d[30*s]) + (d[40*s] + 3*(d[31*s] + d[65*s])))))) + (y*((y*(d[14*s]) + (z*(2*d[9*s]) + (d[55*s] + 3*(d[10*s] + d[19*s]))))) + (z*((z*(3*d[3*s]) + (2*(d[15*s] + d[51*s]) + 12*d[4*s]))) + (d[59*s] + 3*(d[16*s] + d[23*s] + d[52*s] + d[75*s]) + 15*d[5*s]))));
        g[2][3] = (x*((x*((x*(d[65*s]) + (y*(d[55*s]) + (z*(2*d[51*s]) + (d[59*s] + 3*d[52*s] + 6*d[75*s]))))) + (y*((y*(d[40*s]) + (z*(2*d[36*s]) + (3*(d[37*s] + d[44*s] + d[69*s]))))) + (z*((z*(3*d[31*s]) + (2*d[41*s] + 6*d[66*s] + 12*d[32*s]))) + (3*(d[42*s] + d[47*s] + d[72*s]) + 9*d[67*s] + 15*(d[33*s] + d[81*s])))))) + (y*((y*((y*(d[19*s]) + (z*(2*d[15*s]) + (d[59*s] + 3*d[16*s] + 6*d[23*s])))) + (z*((z*(3*d[10*s]) + (2*d[56*s] + 6*d[20*s] + 12*d[11*s]))) + (3*(d[57*s] + d[62*s] + d[78*s]) + 9*d[21*s] + 15*(d[12*s] + d[26*s]))))) + z*((z*((z*(4*d[4*s]) + (3*(d[16*s] + d[52*s]) + 30*d[5*s]))) + (2*d[60*s] + 6*(d[24*s] + d[76*s]) + 12*(d[17*s] + d[53*s]) + 90*d[6*s])))));
        g[2][4] = (x*((x*((x*((x*(d[75*s]) + (y*(d[69*s]) + (z*(2*d[66*s]) + (d[72*s] + 3*d[67*s] + 10*d[81*s]))))) + (y*((y*(d[59*s]) + (z*(2*d[56*s]) + (3*(d[57*s] + d[62*s]) + 6*d[78*s])))) + z*((z*(3*d[52*s]) + (2*d[60*s] + 12*(d[53*s] + d[76*s]))))))) + (y*((y*((y*(d[44*s]) + (z*(2*d[41*s]) + (3*(d[42*s] + d[72*s]) + 6*d[47*s])))) + z*((z*(3*d[37*s]) + (6*(d[45*s] + d[70*s]) + 12*d[38*s]))))) + z*(z*((z*(4*d[32*s]) + (3*d[42*s] + 9*d[67*s] + 30*d[33*s]))))))) + (y*((y*((y*((y*(d[23*s]) + (z*(2*d[20*s]) + (d[62*s] + 3*d[21*s] + 10*d[26*s])))) + z*((z*(3*d[16*s]) + (2*d[60*s] + 12*(d[17*s] + d[24*s])))))) + z*(z*((z*(4*d[11*s]) + (3*d[57*s] + 9*d[21*s] + 30*d[12*s])))))) + z*(z*(z*((z*(5*d[5*s]) + (4*(d[17*s] + d[53*s]) + 60*d[6*s])))))));
        g[2][5] = (x*((x*((x*((x*((x*(d[81*s]) + (y*(d[78*s]) + z*(2*d[76*s])))) + (y*((y*(d[72*s]) + z*(2*d[70*s]))) + z*(z*(3*d[67*s]))))) + (y*((y*((y*(d[62*s]) + z*(2*d[60*s]))) + z*(z*(3*d[57*s])))) + z*(z*(z*(4*d[53*s])))))) + (y*((y*((y*((y*(d[47*s]) + z*(2*d[45*s]))) + z*(z*(3*d[42*s])))) + z*(z*(z*(4*d[38*s]))))) + z*(z*(z*(z*(5*d[33*s]))))))) + (y*((y*((y*((y*((y*(d[26*s]) + z*(2*d[24*s]))) + z*(z*(3*d[21*s])))) + z*(z*(z*(4*d[17*s]))))) + z*(z*(z*(z*(5*d[12*s])))))) + z*(z*(z*(z*(z*(6*d[6*s])))))));
    }
}

// For p shells the derivative along axis j changes m[n] to r[j]*m[n]+g[j][n]
// and shifts the radial order from n to n+1. The highest order has no gradient.
template<int LIJ, int LK, class T>
__device__ static inline void dm_sp_moments(T moments[][LIJ+1], const T *dm,
                                           int stride, T x, T y, T z)
{
    if constexpr (LIJ == 0 && LK == 1) {
        moments[0][0] = x * dm[0];
        moments[1][0] = y * dm[0];
        moments[2][0] = z * dm[0];
    } else if constexpr (LK == 0) {
        dm_batch_radial_moments<LIJ>(moments[0], dm, stride, x, y, z);
    } else {
        T m[LIJ+1], g[3][LIJ];
        dm_batch_radial_moments<LIJ>(m, dm, stride, x, y, z);
        dm_p_grad_moments<LIJ>(g, dm, stride, x, y, z);
        T xyz[3] = {x, y, z};
#pragma unroll
        for (int ax = 0; ax < 3; ++ax) {
#pragma unroll
            for (int n = 0; n <= LIJ; ++n) {
                T v = xyz[ax] * m[n];
                if (n < LIJ) v = v + g[ax][n];
                if constexpr (std::is_same_v<T, ffloat>) v = exact_add(v.hi, v.lo);
                moments[ax][n] = v;
            }
        }
    }
}

/*
Et_base is generated using the recursion
def get_E_tensor(l):
    Et = np.zeros((l+1, l+1))
    pow_a = np.zeros((l+1, l+1), dtype=int)
    Et[0,0] = 1
    for i in range(1, l+1):
        Et[i,0] = Et[i-1,1]
        pow_a[i,0] = pow_a[i-1,1]
        for t in range(1, l+1):
            Et[i,t] = i/(2*t)*Et[i-1,t-1]
            pow_a[i,t] = pow_a[i-1,t-1] + 1

    for i, (ix, iy, iz) in enumerate((ix, iy, l-ix-iy) for ix in reversed(range(l+1)) for iy in reversed(range(l+1-ix))):
        for n, (t, u, v) in enumerate((t, u, v) for t in range(l+1) for u in range(l+1-t) for v in range(l+1-t-u)):
            if Et[ix,t] * Et[iy,u] * Et[iz,v] != 0:
                a_idx = pow_a[ix,t] + pow_a[iy,u] + pow_a[iz,v] - 1
                if a_idx >= 0:
                    print(f'out[{i}] += Rt[{n}] * aa[{a_idx}] * {Et[ix,t] * Et[iy,u] * Et[iz,v]};')
                else:
                    print(f'out[{i}] += Rt[{n}] * {Et[ix,t] * Et[iy,u] * Et[iz,v]};')
 */
/**
 * Transform one auxiliary Hermite result into the Cartesian components of its primitive shell.
 *
 * @param[out] out  Cartesian shell components in decreasing x, then decreasing y order.
 * @param[in]  Rt   Auxiliary Hermite components in z-fastest order.
 * @param[in]  ai   Auxiliary primitive exponent.
 */
template <int L> __device__ static inline
void hermite_to_aux_cart(double *out, const double *Rt, double ai)
{
    double aa[L+1];
    aa[0] = .5 / ai;
#pragma unroll
    for (int n = 1; n < L; n++) {
        aa[n] = aa[n-1] * aa[0];
    }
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
    } else if constexpr (L == 5) {
        out[0] = Rt[21] * aa[2] * 15 + Rt[46] * aa[3] * 10 + Rt[55] * aa[4];
        out[1] = Rt[6] * aa[2] * 3 + Rt[40] * aa[3] * 6 + Rt[54] * aa[4];
        out[2] = Rt[1] * aa[2] * 3 + Rt[37] * aa[3] * 6 + Rt[53] * aa[4];
        out[3] = Rt[21] * aa[2] * 3 + Rt[30] * aa[3] * 3 + Rt[46] * aa[3] + Rt[51] * aa[4];
        out[4] = Rt[27] * aa[3] * 3 + Rt[50] * aa[4];
        out[5] = Rt[21] * aa[2] * 3 + Rt[23] * aa[3] * 3 + Rt[46] * aa[3] + Rt[48] * aa[4];
        out[6] = Rt[6] * aa[2] * 3 + Rt[15] * aa[3] + Rt[40] * aa[3] * 3 + Rt[45] * aa[4];
        out[7] = Rt[1] * aa[2] + Rt[12] * aa[3] + Rt[37] * aa[3] + Rt[44] * aa[4];
        out[8] = Rt[6] * aa[2] + Rt[8] * aa[3] + Rt[40] * aa[3] + Rt[42] * aa[4];
        out[9] = Rt[1] * aa[2] * 3 + Rt[3] * aa[3] + Rt[37] * aa[3] * 3 + Rt[39] * aa[4];
        out[10] = Rt[21] * aa[2] * 3 + Rt[30] * aa[3] * 6 + Rt[35] * aa[4];
        out[11] = Rt[27] * aa[3] * 3 + Rt[34] * aa[4];
        out[12] = Rt[21] * aa[2] + Rt[23] * aa[3] + Rt[30] * aa[3] + Rt[32] * aa[4];
        out[13] = Rt[27] * aa[3] * 3 + Rt[29] * aa[4];
        out[14] = Rt[21] * aa[2] * 3 + Rt[23] * aa[3] * 6 + Rt[25] * aa[4];
        out[15] = Rt[6] * aa[2] * 15 + Rt[15] * aa[3] * 10 + Rt[20] * aa[4];
        out[16] = Rt[1] * aa[2] * 3 + Rt[12] * aa[3] * 6 + Rt[19] * aa[4];
        out[17] = Rt[6] * aa[2] * 3 + Rt[8] * aa[3] * 3 + Rt[15] * aa[3] + Rt[17] * aa[4];
        out[18] = Rt[1] * aa[2] * 3 + Rt[3] * aa[3] + Rt[12] * aa[3] * 3 + Rt[14] * aa[4];
        out[19] = Rt[6] * aa[2] * 3 + Rt[8] * aa[3] * 6 + Rt[10] * aa[4];
        out[20] = Rt[1] * aa[2] * 15 + Rt[3] * aa[3] * 10 + Rt[5] * aa[4];
    } else if constexpr (L == 6) {
        out[0] = Rt[0] * aa[2] * 15 + Rt[49] * aa[3] * 45 + Rt[74] * aa[4] * 15 + Rt[83] * aa[5];
        out[1] = Rt[34] * aa[3] * 15 + Rt[68] * aa[4] * 10 + Rt[82] * aa[5];
        out[2] = Rt[29] * aa[3] * 15 + Rt[65] * aa[4] * 10 + Rt[81] * aa[5];
        out[3] = Rt[0] * aa[2] * 3 + Rt[13] * aa[3] * 3 + Rt[49] * aa[3] * 6 + Rt[58] * aa[4] * 6 + Rt[74] * aa[4] + Rt[79] * aa[5];
        out[4] = Rt[8] * aa[3] * 3 + Rt[55] * aa[4] * 6 + Rt[78] * aa[5];
        out[5] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 3 + Rt[49] * aa[3] * 6 + Rt[51] * aa[4] * 6 + Rt[74] * aa[4] + Rt[76] * aa[5];
        out[6] = Rt[34] * aa[3] * 9 + Rt[43] * aa[4] * 3 + Rt[68] * aa[4] * 3 + Rt[73] * aa[5];
        out[7] = Rt[29] * aa[3] * 3 + Rt[40] * aa[4] * 3 + Rt[65] * aa[4] + Rt[72] * aa[5];
        out[8] = Rt[34] * aa[3] * 3 + Rt[36] * aa[4] * 3 + Rt[68] * aa[4] + Rt[70] * aa[5];
        out[9] = Rt[29] * aa[3] * 9 + Rt[31] * aa[4] * 3 + Rt[65] * aa[4] * 3 + Rt[67] * aa[5];
        out[10] = Rt[0] * aa[2] * 3 + Rt[13] * aa[3] * 6 + Rt[22] * aa[4] + Rt[49] * aa[3] * 3 + Rt[58] * aa[4] * 6 + Rt[63] * aa[5];
        out[11] = Rt[8] * aa[3] * 3 + Rt[19] * aa[4] + Rt[55] * aa[4] * 3 + Rt[62] * aa[5];
        out[12] = Rt[0] * aa[2] + Rt[2] * aa[3] + Rt[13] * aa[3] + Rt[15] * aa[4] + Rt[49] * aa[3] + Rt[51] * aa[4] + Rt[58] * aa[4] + Rt[60] * aa[5];
        out[13] = Rt[8] * aa[3] * 3 + Rt[10] * aa[4] + Rt[55] * aa[4] * 3 + Rt[57] * aa[5];
        out[14] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 6 + Rt[4] * aa[4] + Rt[49] * aa[3] * 3 + Rt[51] * aa[4] * 6 + Rt[53] * aa[5];
        out[15] = Rt[34] * aa[3] * 15 + Rt[43] * aa[4] * 10 + Rt[48] * aa[5];
        out[16] = Rt[29] * aa[3] * 3 + Rt[40] * aa[4] * 6 + Rt[47] * aa[5];
        out[17] = Rt[34] * aa[3] * 3 + Rt[36] * aa[4] * 3 + Rt[43] * aa[4] + Rt[45] * aa[5];
        out[18] = Rt[29] * aa[3] * 3 + Rt[31] * aa[4] + Rt[40] * aa[4] * 3 + Rt[42] * aa[5];
        out[19] = Rt[34] * aa[3] * 3 + Rt[36] * aa[4] * 6 + Rt[38] * aa[5];
        out[20] = Rt[29] * aa[3] * 15 + Rt[31] * aa[4] * 10 + Rt[33] * aa[5];
        out[21] = Rt[0] * aa[2] * 15 + Rt[13] * aa[3] * 45 + Rt[22] * aa[4] * 15 + Rt[27] * aa[5];
        out[22] = Rt[8] * aa[3] * 15 + Rt[19] * aa[4] * 10 + Rt[26] * aa[5];
        out[23] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 3 + Rt[13] * aa[3] * 6 + Rt[15] * aa[4] * 6 + Rt[22] * aa[4] + Rt[24] * aa[5];
        out[24] = Rt[8] * aa[3] * 9 + Rt[10] * aa[4] * 3 + Rt[19] * aa[4] * 3 + Rt[21] * aa[5];
        out[25] = Rt[0] * aa[2] * 3 + Rt[2] * aa[3] * 6 + Rt[4] * aa[4] + Rt[13] * aa[3] * 3 + Rt[15] * aa[4] * 6 + Rt[17] * aa[5];
        out[26] = Rt[8] * aa[3] * 15 + Rt[10] * aa[4] * 10 + Rt[12] * aa[5];
        out[27] = Rt[0] * aa[2] * 15 + Rt[2] * aa[3] * 45 + Rt[4] * aa[4] * 15 + Rt[6] * aa[5];
    }
}

/**
 * Keep only degree L when subsequent spherical projection removes the lower-degree traces.
 *
 * @param[out] out  Cartesian shell components for spherical projection.
 * @param[in]  Rt   Auxiliary Hermite components in z-fastest order.
 * @param[in]  ai   Auxiliary primitive exponent.
 */
template <int L> __device__ static inline
void hermite_to_aux_cart_for_spherical(double *out, const double *Rt, double ai)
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
