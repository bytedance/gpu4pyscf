/*
 * Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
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
#include <string.h>
#include <math.h>
#include "gvhf-rys/vhf.cuh"
#include "gvhf-md/md_j.cuh"

#define RT2_MAX 9
static int host_Rt2_idx_offsets[] = {
0,1,5,15,35,70,126,210,330,
495,499,515,555,635,775,999,1335,1815,
2475,2485,2525,2625,2825,3175,3735,4575,5775,
7425,7445,7525,7725,8125,8825,9945,11625,14025,
17325,17360,17500,17850,18550,19775,21735,24675,28875,
34650,34706,34930,35490,36610,38570,41706,46410,53130,
62370,62454,62790,63630,65310,68250,72954,80010,90090,
103950,104070,104550,105750,108150,112350,119070,129150,143550,
163350,163515,164175,165825,169125,174900,184140,198000,217800,
245025,
};

int offset_for_Rt2_idx(int lij, int lkl)
{
    return host_Rt2_idx_offsets[lij*RT2_MAX+lkl];
}

int qd_offset_for_threads(int npairs, int threads)
{
    // Layered pyramid of warp-aligned npairs strata. Alignment unit is
    // MD_J_QD_ALIGN (defined in md_j.cuh) -- the host-side mirror of
    // `warpSize` (which is device-only and cannot be used here).
    int npairs_aligned = (npairs + (MD_J_QD_ALIGN - 1)) & ~(MD_J_QD_ALIGN - 1);
    int address = 0;
    for (int i = 1; i < threads; i *= 2) {
        address += npairs_aligned;
        npairs_aligned /= 2;
    }
    return address;
}

// Paired-FP32 (ffloat) is ~2.8x slower than native FP64 on 1:2 datacenter GPUs
// (V100/A100/H100), but much faster than FP64 on 1:32/1:64 GPUs (RTX/L40).
// Gate ffloat on hardware FP32:FP64 throughput ratio (overridable via env).
int md_use_ffloat()
{
    static int env_override = -2;
    if (env_override == -2) {
        const char *env = getenv("GPU4PYSCF_MD_FFLOAT");
        if (env && env[0] == '0') env_override = 0;
        else if (env && env[0] == '1') env_override = 1;
        else env_override = -1;
    }
    if (env_override >= 0) return env_override;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
    int dev = 0;
    cudaGetDevice(&dev);
    static int cached[64] = {};
    if (dev >= 0 && dev < 64 && cached[dev] != 0) {
        return cached[dev] > 0;
    }
    int ratio = 0;
    if (cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, dev) != cudaSuccess) {
        ratio = 32;
    }
    int use = (ratio >= 16) ? 1 : -1;
    if (dev >= 0 && dev < 64) cached[dev] = use;
    return use > 0;
#else
    return 1;
#endif
}

// =====================================================================
// Precomputed 5-double pair geometry, 3D PCA Morton + exponent keys,
// fused condense(absmax), and adaptive 2D (qd, q) active-pair compaction.
// =====================================================================

__global__ static void md_init_pair_pdata_kernel(
    double * __restrict__ all_pdata,
    const int * __restrict__ all_pairs,
    const int * __restrict__ bas,
    const double * __restrict__ env,
    int nbas,
    int n_tot)
{
    setup_context();
    int idx = blockIdx_x * 256 + threadIdx_x;
    if (idx >= n_tot) return;
    int pair = all_pairs[idx];
    int ish = pair / nbas;
    int jsh = pair % nbas;
    const int *bi = bas + ish * BAS_SLOTS;
    const int *bj = bas + jsh * BAS_SLOTS;
    double ai = env[bi[PTR_EXP]];
    double aj = env[bj[PTR_EXP]];
    const double *ri = env + bi[PTR_BAS_COORD];
    const double *rj = env + bj[PTR_BAS_COORD];
    double p = rsqrt(ai + aj);
    double p2 = p * p;
    double weight = aj * p2;
    double *dst = all_pdata + (size_t)idx * 5;
    dst[0] = ri[0] + weight * (rj[0] - ri[0]);
    dst[1] = ri[1] + weight * (rj[1] - ri[1]);
    dst[2] = ri[2] + weight * (rj[2] - ri[2]);
    dst[3] = p2;
    dst[4] = p2 * p;
}

__device__ static inline uint32_t md_expand_bits_10(uint32_t v)
{
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v <<  8)) & 0x0300F00Fu;
    v = (v | (v <<  4)) & 0x030C30C3u;
    v = (v | (v <<  2)) & 0x09249249u;
    return v;
}

__global__ static void md_morton_keys_kernel(
    uint32_t * __restrict__ keys,
    const double * __restrict__ all_pdata,
    const double * __restrict__ pca_rot, // 9 doubles (row-major 3x3)
    double mn0, double mn1, double mn2,
    double inv0, double inv1, double inv2,
    int n_tot)
{
    setup_context();
    int idx = blockIdx_x * 256 + threadIdx_x;
    if (idx >= n_tot) return;
    const double *p = all_pdata + (size_t)idx * 5;
    double x = p[0], y = p[1], z = p[2];
    double u0 = pca_rot[0]*x + pca_rot[1]*y + pca_rot[2]*z;
    double u1 = pca_rot[3]*x + pca_rot[4]*y + pca_rot[5]*z;
    double u2 = pca_rot[6]*x + pca_rot[7]*y + pca_rot[8]*z;
    double f0 = (u0 - mn0) * inv0;
    double f1 = (u1 - mn1) * inv1;
    double f2 = (u2 - mn2) * inv2;
    uint32_t q0 = (uint32_t)fmin(fmax(f0 * 1023.0, 0.0), 1023.0);
    uint32_t q1 = (uint32_t)fmin(fmax(f1 * 1023.0, 0.0), 1023.0);
    uint32_t q2 = (uint32_t)fmin(fmax(f2 * 1023.0, 0.0), 1023.0);
    uint32_t morton = (md_expand_bits_10(q0) << 2) | (md_expand_bits_10(q1) << 1) | md_expand_bits_10(q2);
    // 2-bit exponent band from inv_a = 1/(ai+aj): group tight vs diffuse shells
    float a = 1.f / (float)p[3];
    float lg = log2f(fmaxf(a, 1e-6f));
    uint32_t eband = (lg < -0.5f) ? 0u : ((lg < 2.5f) ? 1u : ((lg < 6.0f) ? 2u : 3u));
    keys[idx] = (eband << 30) | (morton & 0x3FFFFFFFu);
}

__global__ static void md_condense_log_absmax_f32_kernel(
    float * __restrict__ out,
    const double * __restrict__ dm,
    const int * __restrict__ ao_loc,
    int nbas,
    int nao)
{
    setup_context();
    int j = blockIdx_x * 16 + threadIdx_x;
    int i = blockIdx_y * 16 + threadIdx_y;
    if (i >= nbas || j >= nbas) return;
    int i0 = ao_loc[i], i1 = ao_loc[i + 1];
    int j0 = ao_loc[j], j1 = ao_loc[j + 1];
    double vmax = 0.0;
    for (int r = i0; r < i1; ++r) {
        const double *row = dm + (size_t)r * nao;
        for (int c = j0; c < j1; ++c) {
            double v = fabs(row[c]);
            if (v > vmax) vmax = v;
        }
    }
    out[(size_t)i * nbas + j] = (float)log(vmax + 1e-300);
}

__global__ static void md_eval_qd_blkmax_kernel(
    float * __restrict__ work_qd,
    float * __restrict__ work_blk_max,
    const int * __restrict__ all_pairs,
    const float * __restrict__ all_q,
    const float * __restrict__ dm_cond,
    int n_tot)
{
    setup_context();
    int tid = threadIdx_x;
    int idx = blockIdx_x * 256 + tid;
    float qd = -700.0f;
    if (idx < n_tot) {
        qd = all_q[idx] + dm_cond[all_pairs[idx]];
        work_qd[idx] = qd;
    }
    DECLARE_SHARED(float, smax, [256]);
    smax[tid] = qd;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    if (tid == 0) work_blk_max[blockIdx_x] = smax[0];
}

__global__ static void md_reduce_qd_global_kernel(
    float * __restrict__ work_blk_max,
    int n_max_blks)
{
    setup_context();
    int tid = threadIdx_x;
    float vmax = -700.0f;
    for (int i = tid; i < n_max_blks; i += 256) {
        vmax = fmaxf(vmax, work_blk_max[i]);
    }
    DECLARE_SHARED(float, smax, [256]);
    smax[tid] = vmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    if (tid == 0) work_blk_max[n_max_blks] = smax[0];
}

// Build 64-bit sort keys for active pairs:
//   bits [58..63]: bucket id (0..62), or 63 (UINT64_MAX) for dead pairs
//   bits [50..57]: dynamic q_bin  in [0, nbins-1] across [tgt_cut, global_q_max]
//   bits [42..49]: dynamic qd_bin in [0, nbins-1] across [src_cut, g_qd_max] (qd < src_cut -> nbins-1)
//   bits [ 0..31]: precomputed 3D PCA Morton + 2-bit exponent key
// Adaptive resolution per bucket (H15 + H23): 32x32 / 64x64 / 128x128.
__global__ static void md_build_2d_keys_kernel(
    uint64_t * __restrict__ keys,
    int * __restrict__ d_bucket_counts,
    const float * __restrict__ all_q,
    const float * __restrict__ work_qd,
    const uint32_t * __restrict__ all_morton,
    const uint8_t * __restrict__ all_binfo, // low 4 bits = bucket id, high 4 bits = bin shift (5/6/7 -> 32/64/128)
    const float * __restrict__ work_blk_max,
    int n_tot,
    int n_max_blks,
    float eff_cutoff,
    float global_q_max)
{
    setup_context();
    int tid = threadIdx_x;
    int idx = blockIdx_x * 256 + tid;
    float g_qd_max = work_blk_max[n_max_blks];
    float src_cut = eff_cutoff - global_q_max;
    float tgt_cut = eff_cutoff - g_qd_max;
    float inv_q_span = 1.0f / fmaxf(global_q_max - tgt_cut, 1.0f);
    float inv_qd_span = 1.0f / fmaxf(g_qd_max - src_cut, 1.0f);

    DECLARE_SHARED(int, s_cnt, [16]);
    if (tid < 16) s_cnt[tid] = 0;
    __syncthreads();

    if (idx < n_tot) {
        float q = all_q[idx];
        float qd = work_qd[idx];
        if (qd < src_cut && q < tgt_cut) {
            keys[idx] = ~0ULL;
        } else {
            uint8_t bi = all_binfo[idx];
            uint32_t b = bi & 0x0Fu;
            int nbins = 1 << (bi >> 4); // 32, 64, or 128
            int qb = (int)((global_q_max - q) * inv_q_span * (float)nbins);
            qb = (qb < 0) ? 0 : ((qb >= nbins) ? (nbins - 1) : qb);
            int qdb;
            if (qd < src_cut) {
                qdb = nbins - 1;
            } else {
                qdb = (int)((g_qd_max - qd) * inv_qd_span * (float)(nbins - 1));
                qdb = (qdb < 0) ? 0 : ((qdb >= nbins - 1) ? (nbins - 2) : qdb);
            }
            keys[idx] = ((uint64_t)b << 58) | ((uint64_t)(uint32_t)qb << 50)
                      | ((uint64_t)(uint32_t)qdb << 42) | (uint64_t)all_morton[idx];
            atomicAdd(&s_cnt[b], 1);
        }
    }
    __syncthreads();
    if (tid < 16 && s_cnt[tid] > 0) {
        atomicAdd(&d_bucket_counts[tid], s_cnt[tid]);
    }
}

__global__ static void md_scan_bucket_counts_kernel(
    int * __restrict__ d_meta_out,
    int * __restrict__ d_bucket_rt,
    int * __restrict__ out_loc,
    int * __restrict__ out_group_offsets,
    MDPairGroup * __restrict__ out_pair_groups,
    const int * __restrict__ d_bucket_counts,
    const int * __restrict__ bucket_meta, // [nf3, lij] per bucket
    int n_buckets)
{
    setup_context();
    if (threadIdx_x != 0) return;
    int p_off = 0, xyz_off = 0, hier_off = 0, blk32_off = 0, tile_off = 0;
    int max_pairs = 0, low_pairs = 0;
    for (int b = 0; b < n_buckets; ++b) {
        int m_b = d_bucket_counts[b];
        int nf3 = bucket_meta[2 * b + 0];
        int lij = bucket_meta[2 * b + 1];
        int n_blk32 = (m_b + 31) >> 5;
        int hier_len = n_blk32 * 63;
        int ntiles = (lij <= 6) ? ((m_b + 15) >> 4) : 0;

        d_bucket_rt[6 * b + 0] = m_b;
        d_bucket_rt[6 * b + 1] = p_off;
        d_bucket_rt[6 * b + 2] = hier_off;
        d_bucket_rt[6 * b + 3] = xyz_off;
        d_bucket_rt[6 * b + 4] = nf3;
        d_bucket_rt[6 * b + 5] = blk32_off;

        out_group_offsets[b] = p_off;
        out_pair_groups[b] = {p_off, hier_off, m_b, tile_off, lij, 0};

        d_meta_out[8 + 4 * b + 0] = m_b;
        d_meta_out[8 + 4 * b + 1] = p_off;
        d_meta_out[8 + 4 * b + 2] = hier_off;
        d_meta_out[8 + 4 * b + 3] = tile_off;

        if (lij <= 2) low_pairs += m_b;
        if (m_b > max_pairs) max_pairs = m_b;

        p_off += m_b;
        xyz_off += m_b * nf3;
        hier_off += hier_len;
        blk32_off += n_blk32;
        tile_off += ntiles;
    }
    out_group_offsets[n_buckets] = p_off;
    out_loc[p_off] = xyz_off;
    d_meta_out[0] = (p_off > 0) ? 1 : 0;
    d_meta_out[1] = p_off;
    d_meta_out[2] = xyz_off;
    d_meta_out[3] = blk32_off;
    d_meta_out[4] = tile_off;
    d_meta_out[5] = max_pairs;
    d_meta_out[6] = low_pairs;
    d_meta_out[7] = hier_off;
}

__global__ static void md_gather_1dm_sorted_kernel(
    int * __restrict__ out_pairs,
    int * __restrict__ out_loc,
    double * __restrict__ out_pdata,
    float * __restrict__ out_q_hier,
    float * __restrict__ out_qd_hier,
    const int64_t * __restrict__ sorted_idx,
    const int * __restrict__ all_pairs,
    const double * __restrict__ all_pdata,
    const float * __restrict__ all_q,
    const float * __restrict__ work_qd,
    const uint8_t * __restrict__ all_binfo,
    const int * __restrict__ d_meta_out,
    const int * __restrict__ d_bucket_rt)
{
    setup_context();
    int total_p = d_meta_out[1];
    int dst = blockIdx_x * 256 + threadIdx_x;
    if (dst >= total_p) return;
    int src = (int)sorted_idx[dst];
    int b = (int)(all_binfo[src] & 0x0Fu);
    int m_b = d_bucket_rt[6 * b + 0];
    int p_off = d_bucket_rt[6 * b + 1];
    int hier_off = d_bucket_rt[6 * b + 2];
    int xyz_off = d_bucket_rt[6 * b + 3];
    int nf3 = d_bucket_rt[6 * b + 4];
    int rel = dst - p_off;

    out_pairs[dst] = all_pairs[src];
    out_loc[dst] = xyz_off + rel * nf3;
    const double *psrc = all_pdata + (size_t)src * 5;
    double *pdst = out_pdata + (size_t)p_off * 5 + rel;
    pdst[(size_t)0 * m_b] = psrc[0];
    pdst[(size_t)1 * m_b] = psrc[1];
    pdst[(size_t)2 * m_b] = psrc[2];
    pdst[(size_t)3 * m_b] = psrc[3];
    pdst[(size_t)4 * m_b] = psrc[4];
    out_q_hier[hier_off + rel] = all_q[src];
    out_qd_hier[hier_off + rel] = work_qd[src];
}

__global__ static void md_build_1dm_pyramids_kernel(
    float * __restrict__ out_q_hier,
    float * __restrict__ out_qd_hier,
    const int * __restrict__ d_meta_out,
    const int * __restrict__ d_bucket_rt,
    int n_buckets)
{
    setup_context();
    int gblk = blockIdx_x;
    if (d_meta_out[0] == 0 || gblk >= d_meta_out[3]) return;
    int tid = threadIdx_x;

    int b = 0;
    for (int nb = 0; nb < n_buckets; ++nb) {
        int b_start = d_bucket_rt[6 * nb + 5];
        int m_nb = d_bucket_rt[6 * nb + 0];
        int n_blk32_nb = (m_nb + 31) >> 5;
        if (gblk >= b_start && gblk < b_start + n_blk32_nb) {
            b = nb;
            break;
        }
    }

    int m_b = d_bucket_rt[6 * b + 0];
    int hier_off = d_bucket_rt[6 * b + 2];
    int blk32_off = d_bucket_rt[6 * b + 5];
    int lblk = gblk - blk32_off;
    int size_aligned = (m_b + 31) & ~31;
    int elem = lblk * 32 + tid;

    float *q_base = out_q_hier + hier_off;
    float *qd_base = out_qd_hier + hier_off;

    float qv = -700.0f;
    float qdv = -700.0f;
    if (elem < m_b) {
        qv = q_base[elem];
        qdv = qd_base[elem];
    } else {
        q_base[elem] = -700.0f;
        qd_base[elem] = -700.0f;
    }

    DECLARE_SHARED(float, sq, [32]);
    DECLARE_SHARED(float, sqd, [32]);
    sq[tid] = qv;
    sqd[tid] = qdv;
    __syncthreads();

    int off2 = size_aligned;
    int off4 = off2 + (size_aligned >> 1);
    int off8 = off4 + (size_aligned >> 2);
    int off16 = off8 + (size_aligned >> 3);
    int off32 = off16 + (size_aligned >> 4);

    if (tid < 16) {
        sq[tid] = fmaxf(sq[2 * tid], sq[2 * tid + 1]);
        sqd[tid] = fmaxf(sqd[2 * tid], sqd[2 * tid + 1]);
        q_base[off2 + lblk * 16 + tid] = sq[tid];
        qd_base[off2 + lblk * 16 + tid] = sqd[tid];
    }
    __syncthreads();
    if (tid < 8) {
        sq[tid] = fmaxf(sq[2 * tid], sq[2 * tid + 1]);
        sqd[tid] = fmaxf(sqd[2 * tid], sqd[2 * tid + 1]);
        q_base[off4 + lblk * 8 + tid] = sq[tid];
        qd_base[off4 + lblk * 8 + tid] = sqd[tid];
    }
    __syncthreads();
    if (tid < 4) {
        sq[tid] = fmaxf(sq[2 * tid], sq[2 * tid + 1]);
        sqd[tid] = fmaxf(sqd[2 * tid], sqd[2 * tid + 1]);
        q_base[off8 + lblk * 4 + tid] = sq[tid];
        qd_base[off8 + lblk * 4 + tid] = sqd[tid];
    }
    __syncthreads();
    if (tid < 2) {
        sq[tid] = fmaxf(sq[2 * tid], sq[2 * tid + 1]);
        sqd[tid] = fmaxf(sqd[2 * tid], sqd[2 * tid + 1]);
        q_base[off16 + lblk * 2 + tid] = sq[tid];
        qd_base[off16 + lblk * 2 + tid] = sqd[tid];
    }
    __syncthreads();
    if (tid == 0) {
        q_base[off32 + lblk] = fmaxf(sq[0], sq[1]);
        qd_base[off32 + lblk] = fmaxf(sqd[0], sqd[1]);
    }
}

extern "C" {

int MD_init_pair_pdata(double *all_pdata, const int *all_pairs,
                       RysIntEnvVars *envs, int n_tot, cudaStream_t stream)
{
    if (n_tot <= 0) return 0;
    LAUNCH_KERNEL(md_init_pair_pdata_kernel, make_grid((n_tot + 255) / 256), make_block(256), 0, stream,
                  all_pdata, all_pairs, envs->bas, envs->env, envs->nbas, n_tot);
    return cudaGetLastError() != cudaSuccess;
}

int MD_morton_keys(uint32_t *keys, const double *all_pdata, const double *pca_rot,
                   double mn0, double mn1, double mn2,
                   double inv0, double inv1, double inv2,
                   int n_tot, cudaStream_t stream)
{
    if (n_tot <= 0) return 0;
    LAUNCH_KERNEL(md_morton_keys_kernel, make_grid((n_tot + 255) / 256), make_block(256), 0, stream,
                  keys, all_pdata, pca_rot, mn0, mn1, mn2, inv0, inv1, inv2, n_tot);
    return cudaGetLastError() != cudaSuccess;
}

int MD_condense_log_absmax_f32(float *out, const double *dm, const int *ao_loc,
                               int nbas, int nao, cudaStream_t stream)
{
    if (nbas <= 0) return 0;
    LAUNCH_KERNEL(md_condense_log_absmax_f32_kernel,
                  make_grid((nbas + 15) / 16, (nbas + 15) / 16),
                  make_block(16, 16), 0, stream,
                  out, dm, ao_loc, nbas, nao);
    return cudaGetLastError() != cudaSuccess;
}

int MD_prepare_1dm_keys(
    uint64_t *keys,
    int *d_bucket_counts,
    float *work_qd,
    float *work_blk_max,
    const int *all_pairs,
    const float *all_q,
    const uint32_t *all_morton,
    const uint8_t *all_binfo,
    const float *dm_cond,
    int n_tot,
    int n_max_blks,
    float eff_cutoff,
    float global_q_max,
    cudaStream_t stream)
{
    if (n_tot <= 0) return 0;
    cudaMemsetAsync(d_bucket_counts, 0, 16 * sizeof(int), stream);
    LAUNCH_KERNEL(md_eval_qd_blkmax_kernel, make_grid(n_max_blks), make_block(256), 0, stream,
                  work_qd, work_blk_max, all_pairs, all_q, dm_cond, n_tot);
    LAUNCH_KERNEL(md_reduce_qd_global_kernel, make_grid(1), make_block(256), 0, stream,
                  work_blk_max, n_max_blks);
    LAUNCH_KERNEL(md_build_2d_keys_kernel, make_grid(n_max_blks), make_block(256), 0, stream,
                  keys, d_bucket_counts, all_q, work_qd, all_morton, all_binfo,
                  work_blk_max, n_tot, n_max_blks, eff_cutoff, global_q_max);
    return cudaGetLastError() != cudaSuccess;
}

int MD_finalize_1dm_pairs(
    int *h_meta_out,
    int *d_meta_out,
    int *d_bucket_rt,
    int *out_pairs,
    int *out_loc,
    int *out_group_offsets,
    MDPairGroup *out_pair_groups,
    double *out_pdata,
    float *out_q_hier,
    float *out_qd_hier,
    const int64_t *sorted_idx,
    const int *all_pairs,
    const double *all_pdata,
    const float *all_q,
    const float *work_qd,
    const uint8_t *all_binfo,
    const int *d_bucket_counts,
    const int *bucket_meta,
    int n_tot,
    int n_buckets,
    int max_blk32,
    cudaStream_t stream)
{
    if (n_tot <= 0 || n_buckets <= 0) {
        for (int i = 0; i < 8; ++i) h_meta_out[i] = 0;
        return 0;
    }
    LAUNCH_KERNEL(md_scan_bucket_counts_kernel, make_grid(1), make_block(1), 0, stream,
                  d_meta_out, d_bucket_rt, out_loc, out_group_offsets, out_pair_groups,
                  d_bucket_counts, bucket_meta, n_buckets);
    LAUNCH_KERNEL(md_gather_1dm_sorted_kernel, make_grid((n_tot + 255) / 256), make_block(256), 0, stream,
                  out_pairs, out_loc, out_pdata, out_q_hier, out_qd_hier,
                  sorted_idx, all_pairs, all_pdata, all_q, work_qd, all_binfo,
                  d_meta_out, d_bucket_rt);
    LAUNCH_KERNEL(md_build_1dm_pyramids_kernel, make_grid(max_blk32), make_block(32), 0, stream,
                  out_q_hier, out_qd_hier, d_meta_out, d_bucket_rt, n_buckets);

    cudaError_t err = cudaMemcpyAsync(
        h_meta_out, d_meta_out, (size_t)(8 + 4 * n_buckets) * sizeof(int),
        cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(stream);
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in MD_finalize_1dm_pairs: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

}
