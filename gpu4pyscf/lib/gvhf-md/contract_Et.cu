/*
 * Copyright 2026 The PySCF Developers. All Rights Reserved.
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
#include <assert.h>
#include "gvhf-rys/vhf.cuh"
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "gdft/ffloat.cuh"

__device__ static inline bool et_can_split(double x)
{
    unsigned hi = __double2hiint(x) & 0x7fffffffU;
    constexpr unsigned low = (1023-96) << 20;
    return hi-low < ((96+12) << 20) || (hi | __double2loint(x)) == 0;
}

__device__ static inline ffloat et_split_double(double x)
{
    unsigned top = __double2hiint(x);
    unsigned exponent = (top >> 20) & 2047;
    if (exponent < 926 || exponent > 1149) return FFLOAT_ZERO;
    unsigned low = __double2loint(x);
    unsigned bits = ((top << 3) | (low >> 29)) - (896U << 23);
    bits += (low & 0x1fffffffU) > 0x10000000U - (bits & 1);
    float hi = __uint_as_float(bits | (top & 0x80000000U));
    int delta = (low << 2) - (bits << 31);
    unsigned scale = (top & 0x80000000U) | ((exponent - 919) << 23);
    return {hi, (__int2float_rn(delta)*0x1p-31f) * __uint_as_float(scale)};
}
#endif

#define THREADS         256
#define DM_BLOCK        8
#define Ex_at(i,j,t)    Ex[(i)*5+(j)+(t)*25]
#define Ey_at(i,j,t)    Ey[(i)*5+(j)+(t)*25]
#define Ez_at(i,j,t)    Ez[(i)*5+(j)+(t)*25]

__global__ static
void dm_to_Rt_kernel(double *out, double *dm, int n_dm, RysIntEnvVars envs,
                     uint32_t *bas_ij_idx, int *pair_loc, int npairs,
                     int *ao_loc)
{
    setup_context();
    int pair_ij = global_x;
    if (pair_ij >= npairs) {
        return;
    }
    double *env = envs.env;
    int *bas = envs.bas;
    int nbas = envs.nbas;
    uint32_t bas_ij = bas_ij_idx[pair_ij];
    int ish = bas_ij / nbas;
    int jsh = bas_ij % nbas;
    int li = bas[ish*BAS_SLOTS+ANG_OF];
    int lj = bas[jsh*BAS_SLOTS+ANG_OF];
    int ri = bas[ish*BAS_SLOTS+PTR_BAS_COORD];
    int rj = bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
    double ai = env[bas[ish*BAS_SLOTS+PTR_EXP]];
    double aj = env[bas[jsh*BAS_SLOTS+PTR_EXP]];
    double ci = env[bas[ish*BAS_SLOTS+PTR_COEFF]];
    double cj = env[bas[jsh*BAS_SLOTS+PTR_COEFF]];
    double aij = ai + aj;
    double aj_aij = aj / aij;
    double xi = env[ri+0];
    double yi = env[ri+1];
    double zi = env[ri+2];
    double xj = env[rj+0];
    double yj = env[rj+1];
    double zj = env[rj+2];
    double xjxi = xj - xi;
    double yjyi = yj - yi;
    double zjzi = zj - zi;
    double rr_ij = xjxi*xjxi + yjyi*yjyi + zjzi*zjzi;
    double xpa = xjxi * aj_aij;
    double ypa = yjyi * aj_aij;
    double zpa = zjzi * aj_aij;
    double xpb = xpa - xjxi;
    double ypb = ypa - yjyi;
    double zpb = zpa - zjzi;
    double theta_ij = ai * aj / aij;
    double Kab = exp(-theta_ij * rr_ij);
    double cc = Kab * ci * cj;
    if (ish == jsh) {
        cc *= .5;
    }
    double *Rt = out + pair_loc[pair_ij];
    int i0 = ao_loc[ish];
    int j0 = ao_loc[jsh];
    size_t Nao = ao_loc[nbas];
    dm += i0 * Nao + j0;
    size_t dm_xyz_size = pair_loc[npairs];
    size_t Nao2 = Nao * Nao;

    int lij = li + lj;
    double Ex[5*5*9];
    double Ey[5*5*9];
    double Ez[5*5*9];
    Ex_at(0,0,0) = 1.;
    Ey_at(0,0,0) = 1.;
    Ez_at(0,0,0) = cc;
    for (int t = 1; t <= lij; t++) {
        Ex_at(0,0,t) = 0.;
        Ey_at(0,0,t) = 0.;
        Ez_at(0,0,t) = 0.;
    }

    for (int j = 1; j <= lj; j++) {
        Ex_at(0,j,0) = xpb * Ex_at(0,j-1,0) + Ex_at(0,j-1,1);
        Ey_at(0,j,0) = ypb * Ey_at(0,j-1,0) + Ey_at(0,j-1,1);
        Ez_at(0,j,0) = zpb * Ez_at(0,j-1,0) + Ez_at(0,j-1,1);
        for (int t = 1; t <= lij; t++) {
            double fac = j/(2*aij*t);
            Ex_at(0,j,t) = fac * Ex_at(0,j-1,t-1);
            Ey_at(0,j,t) = fac * Ey_at(0,j-1,t-1);
            Ez_at(0,j,t) = fac * Ez_at(0,j-1,t-1);
        }
    }

    for (int i = 1; i <= li; i++) {
        Ex_at(i,0,0) = xpa * Ex_at(i-1,0,0) + Ex_at(i-1,0,1);
        Ey_at(i,0,0) = ypa * Ey_at(i-1,0,0) + Ey_at(i-1,0,1);
        Ez_at(i,0,0) = zpa * Ez_at(i-1,0,0) + Ez_at(i-1,0,1);
        for (int t = 1; t <= lij; t++) {
            double fac = i/(2*aij*t);
            Ex_at(i,0,t) = fac * Ex_at(i-1,0,t-1);
            Ey_at(i,0,t) = fac * Ey_at(i-1,0,t-1);
            Ez_at(i,0,t) = fac * Ez_at(i-1,0,t-1);
        }
    }

    for (int i = 1; i <= li; i++) {
        for (int j = 1; j <= lj; j++) {
            Ex_at(i,j,0) = xpb * Ex_at(i,j-1,0) + Ex_at(i,j-1,1);
            Ey_at(i,j,0) = ypb * Ey_at(i,j-1,0) + Ey_at(i,j-1,1);
            Ez_at(i,j,0) = zpb * Ez_at(i,j-1,0) + Ez_at(i,j-1,1);
            for (int t = 1; t <= lij; t++) {
                double fac = i/(2*aij*t);
                double fac1 = j/(2*aij*t);
                Ex_at(i,j,t) = fac*Ex_at(i-1,j,t-1) + fac1*Ex_at(i,j-1,t-1);
                Ey_at(i,j,t) = fac*Ey_at(i-1,j,t-1) + fac1*Ey_at(i,j-1,t-1);
                Ez_at(i,j,t) = fac*Ez_at(i-1,j,t-1) + fac1*Ez_at(i,j-1,t-1);
            }
        }
    }

    for (int m0 = 0; m0 < n_dm; m0 += DM_BLOCK) {
        int n = 0;
        // products subject to t+u+v <= li+lj
        for (int t = 0; t <= lij; t++) {
        for (int u = 0; u <= lij-t; u++) {
        for (int v = 0; v <= lij-t-u; v++, n++) {
            double res[DM_BLOCK];
#pragma unroll
            for (int m = 0; m < DM_BLOCK; m++) {
                if (m + m0 >= n_dm) break;
                res[m] = 0;
            }
            for (int ix = li, i = 0; ix >= 0; ix--) {
            for (int iy = li-ix; iy >= 0; iy--, i++) {
                int iz = li - ix - iy;
                // Skip powers for which any of t,u,v exceeds the combined
                // Cartesian degree along its axis.
                int jx_min = t > ix ? t-ix : 0;
                int jy_min = u > iy ? u-iy : 0;
                int jz_min = v > iz ? v-iz : 0;
                for (int jx = lj-jy_min-jz_min; jx >= jx_min; jx--) {
                int j = (lj-jx)*(lj-jx+1)/2 + jz_min;
                for (int jy = lj-jx-jz_min; jy >= jy_min; jy--, j++) {
                    int jz = lj - jx - jy;
                    double Et = Ex_at(ix,jx,t) * Ey_at(iy,jy,u) * Ez_at(iz,jz,v);
#pragma unroll
                    for (int m = 0; m < DM_BLOCK; m++) {
                        if (m0 + m >= n_dm) break;
                        res[m] += Et * dm[(m0+m)*Nao2+i*Nao+j];
                    }
                } }
            } }
#pragma unroll
            for (int m = 0; m < DM_BLOCK; m++) {
                if (m0 + m >= n_dm) break;
                Rt[(m0+m)*dm_xyz_size+n] = res[m];
            }
        } } }
    }
}

__global__ static
void Rt_to_dm_kernel(double *dm, double *Rt, int n_dm, RysIntEnvVars envs,
                     uint32_t *bas_ij_idx, int *pair_loc, int npairs,
                     int *ao_loc)
{
    setup_context();
    int pair_ij = global_x;
    if (pair_ij >= npairs) {
        return;
    }
    double *env = envs.env;
    int *bas = envs.bas;
    int nbas = envs.nbas;
    uint32_t bas_ij = bas_ij_idx[pair_ij];
    int ish = bas_ij / nbas;
    int jsh = bas_ij % nbas;
    int li = bas[ish*BAS_SLOTS+ANG_OF];
    int lj = bas[jsh*BAS_SLOTS+ANG_OF];
    int ri = bas[ish*BAS_SLOTS+PTR_BAS_COORD];
    int rj = bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
    double ai = env[bas[ish*BAS_SLOTS+PTR_EXP]];
    double aj = env[bas[jsh*BAS_SLOTS+PTR_EXP]];
    double ci = env[bas[ish*BAS_SLOTS+PTR_COEFF]];
    double cj = env[bas[jsh*BAS_SLOTS+PTR_COEFF]];
    double aij = ai + aj;
    double aj_aij = aj / aij;
    double xi = env[ri+0];
    double yi = env[ri+1];
    double zi = env[ri+2];
    double xj = env[rj+0];
    double yj = env[rj+1];
    double zj = env[rj+2];
    double xjxi = xj - xi;
    double yjyi = yj - yi;
    double zjzi = zj - zi;
    double rr_ij = xjxi*xjxi + yjyi*yjyi + zjzi*zjzi;
    double xpa = xjxi * aj_aij;
    double ypa = yjyi * aj_aij;
    double zpa = zjzi * aj_aij;
    double xpb = xpa - xjxi;
    double ypb = ypa - yjyi;
    double zpb = zpa - zjzi;
    double theta_ij = ai * aj / aij;
    double Kab = exp(-theta_ij * rr_ij);
    double cc = Kab * ci * cj;
    if (ish == jsh) {
        cc *= .5;
    }
    Rt += pair_loc[pair_ij];
    int i0 = ao_loc[ish];
    int j0 = ao_loc[jsh];
    size_t Nao = ao_loc[nbas];
    dm += i0 * Nao + j0;
    size_t dm_xyz_size = pair_loc[npairs];
    size_t Nao2 = Nao * Nao;

    int lij = li + lj;
    double Ex[5*5*9];
    double Ey[5*5*9];
    double Ez[5*5*9];
    Ex_at(0,0,0) = 1.;
    Ey_at(0,0,0) = 1.;
    Ez_at(0,0,0) = cc;
    for (int t = 1; t <= lij; t++) {
        Ex_at(0,0,t) = 0.;
        Ey_at(0,0,t) = 0.;
        Ez_at(0,0,t) = 0.;
    }

    for (int j = 1; j <= lj; j++) {
        Ex_at(0,j,0) = xpb * Ex_at(0,j-1,0) + Ex_at(0,j-1,1);
        Ey_at(0,j,0) = ypb * Ey_at(0,j-1,0) + Ey_at(0,j-1,1);
        Ez_at(0,j,0) = zpb * Ez_at(0,j-1,0) + Ez_at(0,j-1,1);
        for (int t = 1; t <= lij; t++) {
            double fac = j/(2*aij*t);
            Ex_at(0,j,t) = fac * Ex_at(0,j-1,t-1);
            Ey_at(0,j,t) = fac * Ey_at(0,j-1,t-1);
            Ez_at(0,j,t) = fac * Ez_at(0,j-1,t-1);
        }
    }

    for (int i = 1; i <= li; i++) {
        Ex_at(i,0,0) = xpa * Ex_at(i-1,0,0) + Ex_at(i-1,0,1);
        Ey_at(i,0,0) = ypa * Ey_at(i-1,0,0) + Ey_at(i-1,0,1);
        Ez_at(i,0,0) = zpa * Ez_at(i-1,0,0) + Ez_at(i-1,0,1);
        for (int t = 1; t <= lij; t++) {
            double fac = i/(2*aij*t);
            Ex_at(i,0,t) = fac * Ex_at(i-1,0,t-1);
            Ey_at(i,0,t) = fac * Ey_at(i-1,0,t-1);
            Ez_at(i,0,t) = fac * Ez_at(i-1,0,t-1);
        }
    }

    for (int i = 1; i <= li; i++) {
        for (int j = 1; j <= lj; j++) {
            Ex_at(i,j,0) = xpb * Ex_at(i,j-1,0) + Ex_at(i,j-1,1);
            Ey_at(i,j,0) = ypb * Ey_at(i,j-1,0) + Ey_at(i,j-1,1);
            Ez_at(i,j,0) = zpb * Ez_at(i,j-1,0) + Ez_at(i,j-1,1);
            for (int t = 1; t <= lij; t++) {
                double fac = i/(2*aij*t);
                double fac1 = j/(2*aij*t);
                Ex_at(i,j,t) = fac*Ex_at(i-1,j,t-1) + fac1*Ex_at(i,j-1,t-1);
                Ey_at(i,j,t) = fac*Ey_at(i-1,j,t-1) + fac1*Ey_at(i,j-1,t-1);
                Ez_at(i,j,t) = fac*Ez_at(i-1,j,t-1) + fac1*Ez_at(i,j-1,t-1);
            }
        }
    }

    for (int m0 = 0; m0 < n_dm; m0 += DM_BLOCK) {
        for (int ix = li, i = 0; ix >= 0; ix--) {
        for (int iy = li-ix; iy >= 0; iy--, i++) {
            int iz = li - ix - iy;
            for (int jx = lj, j = 0; jx >= 0; jx--) {
            for (int jy = lj-jx; jy >= 0; jy--, j++) {
                int jz = lj - jx - jy;
                double res[DM_BLOCK];
#pragma unroll
                for (int m = 0; m < DM_BLOCK; m++) {
                    if (m + m0 >= n_dm) break;
                    res[m] = 0;
                }
                // E_t(i,j) vanishes for t > i+j. Keep the offsets in the
                // full tetrahedral Rt array while traversing the nonzero box.
                int plane = 0;
                for (int t = 0; t <= ix+jx; t++) {
                    int n = plane;
                    plane += (lij-t+1)*(lij-t+2)/2;
                    for (int u = 0; u <= iy+jy; u++) {
                        double Exy = Ex_at(ix,jx,t) * Ey_at(iy,jy,u);
                        for (int v = 0; v <= iz+jz; v++) {
                            double Et = Exy * Ez_at(iz,jz,v);
#pragma unroll
                            for (int m = 0; m < DM_BLOCK; m++) {
                                if (m0 + m >= n_dm) break;
                                res[m] += Et * Rt[(m0+m)*dm_xyz_size+n+v];
                            }
                        }
                        n += lij-t-u+1;
                    }
                }
#pragma unroll
                for (int m = 0; m < DM_BLOCK; m++) {
                    if (m + m0 >= n_dm) break;
                    dm[(m0+m)*Nao2+i*Nao+j] = res[m];
                }
            } }
        } }
    }
}

__global__ static
void aux_to_Rt_kernel(double *out, double *aux, RysIntEnvVars envs,
              int *aux_loc, int *aux_xyz_loc, int nbas_aux
#if defined(__CUDACC__) && !defined(__HIPCC__)
              , ffloat *pack = nullptr, const int *group_info = nullptr
#endif
              )
{
    setup_context();
    int ksh = global_x;
    if (ksh >= nbas_aux) {
        return;
    }
    int ksh_idx = ksh;
    aux += aux_loc[ksh];
    double *Rt = out + aux_xyz_loc[ksh];
    double *env = envs.env;
    int *bas = envs.bas;
    int nbas = envs.nbas;
    ksh += nbas;
    int lk = bas[ksh*BAS_SLOTS+ANG_OF];
    int nf3k = (lk + 1) * (lk + 2) * (lk + 3) / 6;
    for (int i = 0; i < nf3k; ++i) Rt[i] = 0.;
    double ak = env[bas[ksh*BAS_SLOTS+PTR_EXP]];
    double ck = env[bas[ksh*BAS_SLOTS+PTR_COEFF]];

    double aa[6];
    aa[0] = .5 / ak;
    for (int n = 1; n < 6; n++) aa[n] = aa[n-1] * aa[0];

    switch (lk) {
    case 0:
    Rt[0] = ck * (aux[0]);
    break;
    case 1:
    Rt[1] = ck * (aux[2] * aa[0]);
    Rt[2] = ck * (aux[1] * aa[0]);
    Rt[3] = ck * (aux[0] * aa[0]);
    break;
    case 2:
    Rt[0] = ck * (aux[0] * aa[0] + aux[3] * aa[0] + aux[5] * aa[0]);
    Rt[2] = ck * (aux[5] * aa[1]);
    Rt[4] = ck * (aux[4] * aa[1]);
    Rt[5] = ck * (aux[3] * aa[1]);
    Rt[7] = ck * (aux[2] * aa[1]);
    Rt[8] = ck * (aux[1] * aa[1]);
    Rt[9] = ck * (aux[0] * aa[1]);
    break;
    case 3:
    Rt[1] = ck * (aux[2] * aa[1] + aux[7] * aa[1] + aux[9] * aa[1] * 3.0);
    Rt[3] = ck * (aux[9] * aa[2]);
    Rt[4] = ck * (aux[1] * aa[1] + aux[6] * aa[1] * 3.0 + aux[8] * aa[1]);
    Rt[6] = ck * (aux[8] * aa[2]);
    Rt[8] = ck * (aux[7] * aa[2]);
    Rt[9] = ck * (aux[6] * aa[2]);
    Rt[10] = ck * (aux[0] * aa[1] * 3.0 + aux[3] * aa[1] + aux[5] * aa[1]);
    Rt[12] = ck * (aux[5] * aa[2]);
    Rt[14] = ck * (aux[4] * aa[2]);
    Rt[15] = ck * (aux[3] * aa[2]);
    Rt[17] = ck * (aux[2] * aa[2]);
    Rt[18] = ck * (aux[1] * aa[2]);
    Rt[19] = ck * (aux[0] * aa[2]);
    break;
    case 4:
    Rt[0] = ck * (aux[0] * aa[1] * 3.0 + aux[3] * aa[1] + aux[5] * aa[1] + aux[10] * aa[1] * 3.0 + aux[12] * aa[1] + aux[14] * aa[1] * 3.0);
    Rt[2] = ck * (aux[5] * aa[2] + aux[12] * aa[2] + aux[14] * aa[2] * 6.0);
    Rt[4] = ck * (aux[14] * aa[3]);
    Rt[6] = ck * (aux[4] * aa[2] + aux[11] * aa[2] * 3.0 + aux[13] * aa[2] * 3.0);
    Rt[8] = ck * (aux[13] * aa[3]);
    Rt[9] = ck * (aux[3] * aa[2] + aux[10] * aa[2] * 6.0 + aux[12] * aa[2]);
    Rt[11] = ck * (aux[12] * aa[3]);
    Rt[13] = ck * (aux[11] * aa[3]);
    Rt[14] = ck * (aux[10] * aa[3]);
    Rt[16] = ck * (aux[2] * aa[2] * 3.0 + aux[7] * aa[2] + aux[9] * aa[2] * 3.0);
    Rt[18] = ck * (aux[9] * aa[3]);
    Rt[19] = ck * (aux[1] * aa[2] * 3.0 + aux[6] * aa[2] * 3.0 + aux[8] * aa[2]);
    Rt[21] = ck * (aux[8] * aa[3]);
    Rt[23] = ck * (aux[7] * aa[3]);
    Rt[24] = ck * (aux[6] * aa[3]);
    Rt[25] = ck * (aux[0] * aa[2] * 6.0 + aux[3] * aa[2] + aux[5] * aa[2]);
    Rt[27] = ck * (aux[5] * aa[3]);
    Rt[29] = ck * (aux[4] * aa[3]);
    Rt[30] = ck * (aux[3] * aa[3]);
    Rt[32] = ck * (aux[2] * aa[3]);
    Rt[33] = ck * (aux[1] * aa[3]);
    Rt[34] = ck * (aux[0] * aa[3]);
    break;
    case 5:
    Rt[1] = ck * (aux[2] * aa[2] * 3.0 + aux[7] * aa[2] + aux[9] * aa[2] * 3.0 + aux[16] * aa[2] * 3.0 + aux[18] * aa[2] * 3.0 + aux[20] * aa[2] * 15.0);
    Rt[3] = ck * (aux[9] * aa[3] + aux[18] * aa[3] + aux[20] * aa[3] * 10.0);
    Rt[5] = ck * (aux[20] * aa[4]);
    Rt[6] = ck * (aux[1] * aa[2] * 3.0 + aux[6] * aa[2] * 3.0 + aux[8] * aa[2] + aux[15] * aa[2] * 15.0 + aux[17] * aa[2] * 3.0 + aux[19] * aa[2] * 3.0);
    Rt[8] = ck * (aux[8] * aa[3] + aux[17] * aa[3] * 3.0 + aux[19] * aa[3] * 6.0);
    Rt[10] = ck * (aux[19] * aa[4]);
    Rt[12] = ck * (aux[7] * aa[3] + aux[16] * aa[3] * 6.0 + aux[18] * aa[3] * 3.0);
    Rt[14] = ck * (aux[18] * aa[4]);
    Rt[15] = ck * (aux[6] * aa[3] + aux[15] * aa[3] * 10.0 + aux[17] * aa[3]);
    Rt[17] = ck * (aux[17] * aa[4]);
    Rt[19] = ck * (aux[16] * aa[4]);
    Rt[20] = ck * (aux[15] * aa[4]);
    Rt[21] = ck * (aux[0] * aa[2] * 15.0 + aux[3] * aa[2] * 3.0 + aux[5] * aa[2] * 3.0 + aux[10] * aa[2] * 3.0 + aux[12] * aa[2] + aux[14] * aa[2] * 3.0);
    Rt[23] = ck * (aux[5] * aa[3] * 3.0 + aux[12] * aa[3] + aux[14] * aa[3] * 6.0);
    Rt[25] = ck * (aux[14] * aa[4]);
    Rt[27] = ck * (aux[4] * aa[3] * 3.0 + aux[11] * aa[3] * 3.0 + aux[13] * aa[3] * 3.0);
    Rt[29] = ck * (aux[13] * aa[4]);
    Rt[30] = ck * (aux[3] * aa[3] * 3.0 + aux[10] * aa[3] * 6.0 + aux[12] * aa[3]);
    Rt[32] = ck * (aux[12] * aa[4]);
    Rt[34] = ck * (aux[11] * aa[4]);
    Rt[35] = ck * (aux[10] * aa[4]);
    Rt[37] = ck * (aux[2] * aa[3] * 6.0 + aux[7] * aa[3] + aux[9] * aa[3] * 3.0);
    Rt[39] = ck * (aux[9] * aa[4]);
    Rt[40] = ck * (aux[1] * aa[3] * 6.0 + aux[6] * aa[3] * 3.0 + aux[8] * aa[3]);
    Rt[42] = ck * (aux[8] * aa[4]);
    Rt[44] = ck * (aux[7] * aa[4]);
    Rt[45] = ck * (aux[6] * aa[4]);
    Rt[46] = ck * (aux[0] * aa[3] * 10.0 + aux[3] * aa[3] + aux[5] * aa[3]);
    Rt[48] = ck * (aux[5] * aa[4]);
    Rt[50] = ck * (aux[4] * aa[4]);
    Rt[51] = ck * (aux[3] * aa[4]);
    Rt[53] = ck * (aux[2] * aa[4]);
    Rt[54] = ck * (aux[1] * aa[4]);
    Rt[55] = ck * (aux[0] * aa[4]);
    break;
    case 6:
    Rt[0] = ck * (aux[0] * aa[2] * 15.0 + aux[3] * aa[2] * 3.0 + aux[5] * aa[2] * 3.0 + aux[10] * aa[2] * 3.0 + aux[12] * aa[2] + aux[14] * aa[2] * 3.0 + aux[21] * aa[2] * 15.0 + aux[23] * aa[2] * 3.0 + aux[25] * aa[2] * 3.0 + aux[27] * aa[2] * 15.0);
    Rt[2] = ck * (aux[5] * aa[3] * 3.0 + aux[12] * aa[3] + aux[14] * aa[3] * 6.0 + aux[23] * aa[3] * 3.0 + aux[25] * aa[3] * 6.0 + aux[27] * aa[3] * 45.0);
    Rt[4] = ck * (aux[14] * aa[4] + aux[25] * aa[4] + aux[27] * aa[4] * 15.0);
    Rt[6] = ck * (aux[27] * aa[5]);
    Rt[8] = ck * (aux[4] * aa[3] * 3.0 + aux[11] * aa[3] * 3.0 + aux[13] * aa[3] * 3.0 + aux[22] * aa[3] * 15.0 + aux[24] * aa[3] * 9.0 + aux[26] * aa[3] * 15.0);
    Rt[10] = ck * (aux[13] * aa[4] + aux[24] * aa[4] * 3.0 + aux[26] * aa[4] * 10.0);
    Rt[12] = ck * (aux[26] * aa[5]);
    Rt[13] = ck * (aux[3] * aa[3] * 3.0 + aux[10] * aa[3] * 6.0 + aux[12] * aa[3] + aux[21] * aa[3] * 45.0 + aux[23] * aa[3] * 6.0 + aux[25] * aa[3] * 3.0);
    Rt[15] = ck * (aux[12] * aa[4] + aux[23] * aa[4] * 6.0 + aux[25] * aa[4] * 6.0);
    Rt[17] = ck * (aux[25] * aa[5]);
    Rt[19] = ck * (aux[11] * aa[4] + aux[22] * aa[4] * 10.0 + aux[24] * aa[4] * 3.0);
    Rt[21] = ck * (aux[24] * aa[5]);
    Rt[22] = ck * (aux[10] * aa[4] + aux[21] * aa[4] * 15.0 + aux[23] * aa[4]);
    Rt[24] = ck * (aux[23] * aa[5]);
    Rt[26] = ck * (aux[22] * aa[5]);
    Rt[27] = ck * (aux[21] * aa[5]);
    Rt[29] = ck * (aux[2] * aa[3] * 15.0 + aux[7] * aa[3] * 3.0 + aux[9] * aa[3] * 9.0 + aux[16] * aa[3] * 3.0 + aux[18] * aa[3] * 3.0 + aux[20] * aa[3] * 15.0);
    Rt[31] = ck * (aux[9] * aa[4] * 3.0 + aux[18] * aa[4] + aux[20] * aa[4] * 10.0);
    Rt[33] = ck * (aux[20] * aa[5]);
    Rt[34] = ck * (aux[1] * aa[3] * 15.0 + aux[6] * aa[3] * 9.0 + aux[8] * aa[3] * 3.0 + aux[15] * aa[3] * 15.0 + aux[17] * aa[3] * 3.0 + aux[19] * aa[3] * 3.0);
    Rt[36] = ck * (aux[8] * aa[4] * 3.0 + aux[17] * aa[4] * 3.0 + aux[19] * aa[4] * 6.0);
    Rt[38] = ck * (aux[19] * aa[5]);
    Rt[40] = ck * (aux[7] * aa[4] * 3.0 + aux[16] * aa[4] * 6.0 + aux[18] * aa[4] * 3.0);
    Rt[42] = ck * (aux[18] * aa[5]);
    Rt[43] = ck * (aux[6] * aa[4] * 3.0 + aux[15] * aa[4] * 10.0 + aux[17] * aa[4]);
    Rt[45] = ck * (aux[17] * aa[5]);
    Rt[47] = ck * (aux[16] * aa[5]);
    Rt[48] = ck * (aux[15] * aa[5]);
    Rt[49] = ck * (aux[0] * aa[3] * 45.0 + aux[3] * aa[3] * 6.0 + aux[5] * aa[3] * 6.0 + aux[10] * aa[3] * 3.0 + aux[12] * aa[3] + aux[14] * aa[3] * 3.0);
    Rt[51] = ck * (aux[5] * aa[4] * 6.0 + aux[12] * aa[4] + aux[14] * aa[4] * 6.0);
    Rt[53] = ck * (aux[14] * aa[5]);
    Rt[55] = ck * (aux[4] * aa[4] * 6.0 + aux[11] * aa[4] * 3.0 + aux[13] * aa[4] * 3.0);
    Rt[57] = ck * (aux[13] * aa[5]);
    Rt[58] = ck * (aux[3] * aa[4] * 6.0 + aux[10] * aa[4] * 6.0 + aux[12] * aa[4]);
    Rt[60] = ck * (aux[12] * aa[5]);
    Rt[62] = ck * (aux[11] * aa[5]);
    Rt[63] = ck * (aux[10] * aa[5]);
    Rt[65] = ck * (aux[2] * aa[4] * 10.0 + aux[7] * aa[4] + aux[9] * aa[4] * 3.0);
    Rt[67] = ck * (aux[9] * aa[5]);
    Rt[68] = ck * (aux[1] * aa[4] * 10.0 + aux[6] * aa[4] * 3.0 + aux[8] * aa[4]);
    Rt[70] = ck * (aux[8] * aa[5]);
    Rt[72] = ck * (aux[7] * aa[5]);
    Rt[73] = ck * (aux[6] * aa[5]);
    Rt[74] = ck * (aux[0] * aa[4] * 15.0 + aux[3] * aa[4] + aux[5] * aa[4]);
    Rt[76] = ck * (aux[5] * aa[5]);
    Rt[78] = ck * (aux[4] * aa[5]);
    Rt[79] = ck * (aux[3] * aa[5]);
    Rt[81] = ck * (aux[2] * aa[5]);
    Rt[82] = ck * (aux[1] * aa[5]);
    Rt[83] = ck * (aux[0] * aa[5]);
    break;
    }
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (pack && lk <= 4) {
        int p0 = group_info[2*ksh_idx];
        int n = group_info[2*ksh_idx + 1];
        int i = ksh_idx - p0;
        ffloat *pout = pack + aux_xyz_loc[p0];
        bool safe = true;
        for (int j = 0; j < nf3k; ++j) {
            double v = Rt[j];
            safe &= et_can_split(v);
            pout[j*n + i] = et_split_double(v);
        }
        if (!safe) pout[i] = {4096.f, 0.f};
    }
#endif
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Each row of the sparse AO transform is one Cartesian (or contracted)
// function. Compute the lower triangle of C A C^T and write both halves.
__global__ static void ao_symmetric(double *out, const double *mat, const int *ptr,
                                     const int *idx, const double *coeff, int n, int m)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j > i) return;
    double sum = 0.;
    for (int p = ptr[i]; p < ptr[i+1]; ++p) {
        const double *row = mat + (size_t)idx[p]*m;
        double tmp = 0.;
        for (int q = ptr[j]; q < ptr[j+1]; ++q) {
            tmp += row[idx[q]] * coeff[q];
        }
        sum += coeff[p] * tmp;
    }
    out[(size_t)i*n+j] = sum;
    if (i != j) out[(size_t)j*n+i] = sum;
}

extern "C" int MD_j_ao(double *out, double *mat, int *ptr, int *idx, double *coeff,
                       int n, int m, cudaStream_t stream)
{
    auto block = make_block(32, 8);
    auto grid = make_grid((n+31)/32, (n+7)/8);
    LAUNCH_KERNEL(ao_symmetric, grid, block, 0, stream, out, mat, ptr, idx, coeff, n, m);
    return cudaGetLastError() != cudaSuccess;
}

// Store only E_t(i,j) with t <= i+j. The 1D table has (L+1)^3
// entries, so s,p,d pairs require only 27 doubles per axis.
template<int L>
__device__ static inline int et_idx(int i, int j, int t)
{
    return ((L+1)*i*(i+L+1) + j*(2*i+j+1))/2 + t;
}

// Decode a Cartesian function in descending x, then descending y.
__device__ static inline void et_component(int l, int f, int &x, int &y, int &z)
{
    int n = 0;
    while (f > n) {
        ++n;
        f -= n;
    }
    x = l - n;
    y = n - f;
    z = f;
}

// A W-lane group owns one pair. Three lanes generate the Hermite
// coefficients along independent axes, then all lanes contract outputs.
// L is the maximum order of either shell, not their sum.
template<bool INVERSE, int W, int L, bool SYMM = false, bool PACK = false>
__global__ static void et_single(double *dm, double *Rt, RysIntEnvVars envs,
                                uint32_t *bas_ij_idx, int *pair_loc,
                                int npairs, int *ao_loc,
                                ffloat *pack = nullptr, const int *group_offsets = nullptr,
                                int pair_base = 0)
{
    int pair_ij = (blockIdx.x * blockDim.x + threadIdx.x) / W;
    if (pair_ij >= npairs) return;
    int lane = threadIdx.x % W;
    double *env = envs.env;
    int *bas = envs.bas;
    int nbas = envs.nbas;
    uint32_t bas_ij = bas_ij_idx[pair_ij];
    int ish = bas_ij / nbas;
    int jsh = bas_ij % nbas;
    int li = bas[ish*BAS_SLOTS+ANG_OF];
    int lj = bas[jsh*BAS_SLOTS+ANG_OF];
    int ri = bas[ish*BAS_SLOTS+PTR_BAS_COORD];
    int rj = bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
    double ai = env[bas[ish*BAS_SLOTS+PTR_EXP]];
    double aj = env[bas[jsh*BAS_SLOTS+PTR_EXP]];
    double ci = env[bas[ish*BAS_SLOTS+PTR_COEFF]];
    double cj = env[bas[jsh*BAS_SLOTS+PTR_COEFF]];
    double aij = ai + aj;
    double aj_aij = aj / aij;
    double dx = env[rj]   - env[ri];
    double dy = env[rj+1] - env[ri+1];
    double dz = env[rj+2] - env[ri+2];
    double rr_ij = dx*dx + dy*dy + dz*dz;
    double cc = exp(-(ai*aj/aij) * rr_ij) * ci * cj;
    if (!SYMM && ish == jsh) cc *= .5;
    Rt += pair_loc[pair_ij];
    int i0 = ao_loc[ish];
    int j0 = ao_loc[jsh];
    size_t Nao = ao_loc[nbas];
    double *dm_T = dm + j0 * Nao + i0;
    dm += i0 * Nao + j0;

    int lij = li + lj;
    extern __shared__ double work[];
    constexpr int stride = (L+1)*(L+1)*(L+1);
    double *ex = work + threadIdx.x/W*stride*3;
    double *ey = ex + stride;
    double *ez = ey + stride;
    if (lane < 3) {
        double *e = ex + lane*stride;
        double delta = lane == 0 ? dx : lane == 1 ? dy : dz;
        double pa = delta * aj_aij;
        double pb = pa - delta;
        e[0] = lane == 2 ? cc : 1.;
        double a2 = .5/aij;
        for (int i = 0; i <= li; ++i) {
            // E(0,0,0) was initialized above.
            for (int j = (i == 0 ? 1 : 0); j <= lj; ++j) {
                double *v = e + et_idx<L>(i,j,0);
                double *p = e + (j ? et_idx<L>(i,j-1,0) : et_idx<L>(i-1,j,0));
                double x = j ? pb : pa;
                double prev = 0., value = p[0];
                for (int t = 0; t < i+j; ++t) {
                    double next = t+1 < i+j ? p[t+1] : 0.;
                    v[t] = a2*prev + x*value + (t+1)*next;
                    prev = value;
                    value = next;
                }
                v[i+j] = a2 * prev;
            }
        }
    }
    unsigned mask = ((1u << W) - 1) << (threadIdx.x % 32 / W * W);
    __syncwarp(mask);
    if constexpr (!INVERSE) {
        int count = (lij+1)*(lij+2)*(lij+3)/6;
        ffloat *pout = nullptr;
        int group_len = 0, group_off = 0;
        bool do_pack = false;
        if constexpr (PACK) {
            if (count >= 4 && count <= 84) {
                do_pack = true;
                int global_p = pair_ij + pair_base;
                int g = 0;
                while (global_p >= group_offsets[g+1]) ++g;
                int p0 = group_offsets[g];
                group_len = group_offsets[g+1] - p0;
                group_off = global_p - p0;
                const int *full_loc = pair_loc - pair_base;
                pout = pack + full_loc[p0];
            }
        }
        bool lane_safe = true;
        for (int n = lane; n < count; n += W) {
            int v = n;
            int t = 0, u = 0;
            // Decode the packed index n in ascending t, u, v order.
            int span = (lij+1)*(lij+2)/2;
            while (v >= span) {
                v -= span;
                span -= lij-t+1;
                ++t;
            }
            while (v >= lij-t-u+1) {
                v -= lij-t-u+1;
                ++u;
            }
            double val = 0.;
            for (int ix = li, i = 0; ix >= 0; ix--) {
            for (int iy = li-ix; iy >= 0; iy--, i++) {
                int iz = li - ix - iy;
                // Skip powers for which any of t,u,v exceeds the combined
                // Cartesian degree along its axis.
                int jx_min = t > ix ? t-ix : 0;
                int jy_min = u > iy ? u-iy : 0;
                int jz_min = v > iz ? v-iz : 0;
                for (int jx = lj-jy_min-jz_min; jx >= jx_min; jx--) {
                int j = (lj-jx)*(lj-jx+1)/2 + jz_min;
                for (int jy = lj-jx-jz_min; jy >= jy_min; jy--, j++) {
                    int jz = lj - jx - jy;
                    double Et = ex[et_idx<L>(ix,jx,t)] * ey[et_idx<L>(iy,jy,u)] * ez[et_idx<L>(iz,jz,v)];
                    val += Et * dm[i*Nao+j];
                } }
            } }
            Rt[n] = val;
            if constexpr (PACK) {
                if (do_pack) {
                    lane_safe &= et_can_split(val);
                    pout[n * group_len + group_off] = et_split_double(val);
                }
            }
        }
        if constexpr (PACK) {
            if (do_pack) {
                if (!__all_sync(mask, lane_safe) && lane == 0) {
                    pout[group_off] = {4096.f, 0.f};
                }
            }
        }
    } else {
        int ni = (li+1)*(li+2)/2, nj = (lj+1)*(lj+2)/2;
        for (int n = lane; n < ni*nj; n += W) {
            int i = n/nj, j = n%nj;
            int ix, iy, iz, jx, jy, jz;
            et_component(li,i,ix,iy,iz);
            et_component(lj,j,jx,jy,jz);
            double val = 0.;
            int plane = 0;
            for (int t = 0; t <= ix+jx; t++) {
                int offset = plane;
                plane += (lij-t+1)*(lij-t+2)/2;
                for (int u = 0; u <= iy+jy; u++) {
                    double Exy = ex[et_idx<L>(ix,jx,t)] * ey[et_idx<L>(iy,jy,u)];
                    for (int v = 0; v <= iz+jz; v++) {
                        double Et = Exy * ez[et_idx<L>(iz,jz,v)];
                        val += Et * Rt[offset+v];
                    }
                    offset += lij-t-u+1;
                }
            }
            dm[i*Nao+j] = val;
            if constexpr (SYMM) {
                if (ish != jsh) dm_T[j*Nao+i] = val;
            }
        }
    }
}

template<int L, int W, int P>
static void launch_et(double *dm, double *rt, RysIntEnvVars *envs,
                      uint32_t *pairs, int *loc, int count, int inverse, cudaStream_t stream)
{
    if (count == 0) return;
    constexpr int bytes = P * 3 * (L+1)*(L+1)*(L+1) * sizeof(double);
    auto g = make_grid((count+P-1)/P);
    auto b = make_block(P*W);
    if (inverse == 2) {
        LAUNCH_KERNEL((et_single<true,W,L,true>), g, b, bytes, stream,
                      dm, rt, *envs, pairs, loc, count, envs->ao_loc);
    } else if (inverse) {
        LAUNCH_KERNEL((et_single<true,W,L,false>), g, b, bytes, stream,
                      dm, rt, *envs, pairs, loc, count, envs->ao_loc);
    } else {
        LAUNCH_KERNEL((et_single<false,W,L,false>), g, b, bytes, stream,
                      dm, rt, *envs, pairs, loc, count, envs->ao_loc);
    }
}

extern "C" int MD_j_et(double *dm, double *rt, RysIntEnvVars *envs,
                      uint32_t *pairs, int *loc, int count, int low,
                      int inverse, cudaStream_t stream, cudaStream_t high)
{
    launch_et<2,4,32>(dm, rt, envs, pairs, loc, low, inverse, stream);
    launch_et<4,8,8>(dm, rt, envs, pairs+low, loc+low, count-low, inverse, high);
    return cudaGetLastError() != cudaSuccess;
}

template<int L, int W, int P>
static void launch_et_pack(double *dm, double *rt, ffloat *pack, const int *group_offsets,
                           RysIntEnvVars *envs, uint32_t *pairs, int *loc,
                           int count, int pair_base, cudaStream_t stream)
{
    if (count == 0) return;
    constexpr int bytes = P * 3 * (L+1)*(L+1)*(L+1) * sizeof(double);
    auto g = make_grid((count+P-1)/P);
    auto b = make_block(P*W);
    LAUNCH_KERNEL((et_single<false,W,L,false,true>), g, b, bytes, stream,
                  dm, rt, *envs, pairs, loc, count, envs->ao_loc, pack, group_offsets, pair_base);
}

extern "C" int MD_j_et_pack(double *dm, double *rt, ffloat *pack, const int *group_offsets,
                            RysIntEnvVars *envs, uint32_t *pairs, int *loc, int count, int low,
                            cudaStream_t stream, cudaStream_t high)
{
    launch_et_pack<2,4,32>(dm, rt, pack, group_offsets, envs, pairs, loc, low, 0, stream);
    launch_et_pack<4,8,8>(dm, rt, pack, group_offsets, envs, pairs+low, loc+low, count-low, low, high);
    return cudaGetLastError() != cudaSuccess;
}

extern "C" int aux_to_Rt_pack(double *out, ffloat *pack, const int *group_info,
                              double *aux, RysIntEnvVars *envs,
                              int *aux_loc, int *aux_xyz_loc, int nbas_aux, cudaStream_t stream)
{
    int blocks = (nbas_aux + THREADS - 1) / THREADS;
    auto threads = make_block(THREADS);
    auto grid = make_grid(blocks);
    LAUNCH_KERNEL(aux_to_Rt_kernel, grid, threads, 0, stream,
                  out, aux, *envs, aux_loc, aux_xyz_loc, nbas_aux, pack, group_info);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in aux_to_Rt_pack: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
#endif

extern "C" {
int dm_to_Rt(double *out, double *dm, int n_dm, RysIntEnvVars *envs,
             uint32_t *bas_ij_idx, int *pair_loc, int npairs, int *ao_loc, cudaStream_t stream)
{
    int blocks = (npairs + THREADS - 1) / THREADS;
    auto threads = make_block(THREADS);
    auto grid = make_grid(blocks);
    LAUNCH_KERNEL(dm_to_Rt_kernel, grid, threads, 0, stream, out, dm, n_dm, *envs, bas_ij_idx, pair_loc, npairs, ao_loc);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in dm_to_Rt_kernel: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int Rt_to_dm(double *dm, double *Rt, int n_dm, RysIntEnvVars *envs,
             uint32_t *bas_ij_idx, int *pair_loc, int npairs, int *ao_loc, cudaStream_t stream)
{
    int blocks = (npairs + THREADS - 1) / THREADS;
    auto threads = make_block(THREADS);
    auto grid = make_grid(blocks);
    LAUNCH_KERNEL(Rt_to_dm_kernel, grid, threads, 0, stream, dm, Rt, n_dm, *envs, bas_ij_idx, pair_loc, npairs, ao_loc);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in Rt_to_dm_kernel: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int aux_to_Rt(double *out, double *aux, RysIntEnvVars *envs,
              int *aux_loc, int *aux_xyz_loc, int nbas_aux, cudaStream_t stream)
{
    int blocks = (nbas_aux + THREADS - 1) / THREADS;
    auto threads = make_block(THREADS);
    auto grid = make_grid(blocks);
    LAUNCH_KERNEL(aux_to_Rt_kernel, grid, threads, 0, stream, out, aux, *envs, aux_loc, aux_xyz_loc, nbas_aux);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in aux_to_Rt_kernel: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
}
