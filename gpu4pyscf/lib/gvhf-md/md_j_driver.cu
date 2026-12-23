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
#include <string.h>
#include <math.h>
#include "gvhf-rys/vhf.cuh"
#include "gvhf-md/md_j.cuh"

// Starting indices in the packed Rt2 tables in md_indices.cu. Each of
// the 9 x 9 order pairs (lij, lkl) in [0,8]^2 uses nf3(lij)*nf3(lkl)
// entries. The generic contraction uses row zero for the kl phase offsets.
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

int tile_maxima_offset(int npairs, int threads)
{
    // npairs is the unpadded bucket size. threads is the number of pairs
    // per tile along one axis (1, 2, 4, 8, 16 or 32). Return a float offset.
    // Skip levels finer than the requested tile width. Both q and qd
    // use this layout. The base alignment must match the 32-pair groups
    // in md_build_tile_maxima_kernel, even for a partial final group.
    int npairs_aligned = (npairs + (MD_J_QD_ALIGN - 1)) & ~(MD_J_QD_ALIGN - 1);
    int address = 0;
    for (int i = 1; i < threads; i *= 2) {
        address += npairs_aligned;
        npairs_aligned /= 2;
    }
    return address;
}

// Shell-pair ordering in _get_j_1dm_compact (scf/j_engine.py)
//
// The AO density matrix stays in place. We sort indices into the candidate
// shell-pair list so the J kernels can skip whole tiles of weak interactions.
// _VHFOpt caches the log Schwarz bound q and Morton key for each pair.
// Changing the density changes which pairs can contribute and which pairs
// are worth grouping together, even at fixed geometry.
//
// Before the sort
//   MD_condense_log_absmax_f32 reduces each AO block to one log maximum.
//   MD_prepare_pair_sort_keys adds it to q to get the source bound qd. A pair
//   with negligible density can still receive J from a strong source, so
//   we need the global maximum of qd before ruling it out as a target.
//   Once all blocks have contributed, build the keys and count survivors
//   per Hermite order. CuPy argsort(keys) puts discarded pairs at the end.
//
// After the sort
//   MD_compact_active_pairs scans the counts to locate each bucket, then
//   gathers the active prefix and computes geometry in that order. With
//   the bounds now contiguous, the final kernel computes q and qd maxima
//   for each tile width used by the contraction kernels.
//
// Separate launches on the same stream let each stage use results from
// all blocks of the preceding stage. The Et transform reads the original
// AO blocks through out_pairs and writes dm_xyz directly in contraction
// order. The reverse transform uses the same mapping to accumulate AO J.

// For a = ai + aj, store (Px, Py, Pz, 1/a, a^(-3/2)). Use stride 1 for
// a temporary Morton-key input and the active bucket size for the five
// component planes read by cache_pair_data.
__device__ static inline void compute_pair_data(double *out, size_t stride,
                                                const RysIntEnvVars &envs, int ij)
{
    const int *bi = envs.bas + (ij / envs.nbas) * BAS_SLOTS;
    const int *bj = envs.bas + (ij % envs.nbas) * BAS_SLOTS;
    double ai = envs.env[bi[PTR_EXP]];
    double aj = envs.env[bj[PTR_EXP]];
    const double *ri = envs.env + bi[PTR_BAS_COORD];
    const double *rj = envs.env + bj[PTR_BAS_COORD];
    double p = rsqrt(ai + aj);
    double p2 = p * p;
    double weight = aj * p2;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        out[d*stride] = ri[d] + weight * (rj[d] - ri[d]);
    }
    out[3*stride] = p2;
    out[4*stride] = p2 * p;
}

// Spread coordinate bit k to bit 3*k, leaving two slots for the other
// axes. The masks separate progressively smaller groups of bits until
// only positions 0, 3, ..., 27 remain. For example, 0b101 becomes 0b1000001.
__device__ static inline uint32_t md_expand_bits_10(uint32_t v)
{
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v <<  8)) & 0x0300F00Fu;
    v = (v | (v <<  4)) & 0x030C30C3u;
    v = (v | (v <<  2)) & 0x09249249u;
    return v;
}

/**
 * Use 10 bits per principal axis (0..1023) so the interleaved coordinates
 * fit in 30 bits. Nearby centers share high bits within a spatial cell.
 * Grouping similar centers and exponent sums tends to keep Boys arguments
 * in the same range across a warp, helping the warp-wide asymptotic path.
 * Only sorting uses these quantized coordinates.
 *
 * @param[out] keys       [n_tot] Exponent band in bits 30..31 and Morton code in bits 0..29.
 * @param[in]  all_pairs  [n_tot] Candidate shell pairs encoded as i*nbas+j.
 * @param[in]  envs       Basis data for the product center and exponent sum.
 * @param[in]  pca_rot    [3,3] Principal axes stored as rows.
 * @param[in]  mn0        Lower bound on the first projected coordinate in bohr.
 * @param[in]  mn1        Lower bound on the second projected coordinate in bohr.
 * @param[in]  mn2        Lower bound on the third projected coordinate in bohr.
 * @param[in]  inv0       Reciprocal span along the first axis in inverse bohr.
 * @param[in]  inv1       Reciprocal span along the second axis in inverse bohr.
 * @param[in]  inv2       Reciprocal span along the third axis in inverse bohr.
 * @param[in]  n_tot      Number of candidate pairs.
 */
__global__ static void md_morton_keys_kernel(
    uint32_t * __restrict__ keys,
    const int * __restrict__ all_pairs, RysIntEnvVars envs,
    const double * __restrict__ pca_rot,
    double mn0, double mn1, double mn2,
    double inv0, double inv1, double inv2,
    int n_tot)
{
    setup_context();
    int idx = blockIdx_x * 256 + threadIdx_x;
    if (idx >= n_tot) return;
    double p[5];
    compute_pair_data(p, 1, envs, all_pairs[idx]);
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
    // The top two bits group diffuse through tight pairs before spatial
    // ordering. These band boundaries have no effect on screening cutoffs.
    float a = 1.f / (float)p[3];
    float lg = log2f(fmaxf(a, 1e-6f));
    uint32_t eband = (lg < -0.5f) ? 0u : ((lg < 2.5f) ? 1u : ((lg < 6.0f) ? 2u : 3u));
    keys[idx] = (eband << 30) | (morton & 0x3FFFFFFFu);
}

/**
 * Screening needs one density bound per shell pair, indexed by i*nbas+j.
 * Take the log in FP64 so even a zero block has a finite value before
 * conversion to the FP32 log bounds used throughout pair selection.
 *
 * @param[out] out     [nbas,nbas] log(max(abs(Dij)) + 1e-300) per shell pair.
 * @param[in]  dm      [nao,nao] Row-major density in the sorted AO basis.
 * @param[in]  ao_loc  [nbas+1] AO offsets delimiting the shell blocks of dm.
 * @param[in]  nbas    Number of shells.
 * @param[in]  nao     Number of AOs and row stride of dm in doubles.
 */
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

/**
 * q is the log Schwarz bound. Adding the log density maximum gives qd,
 * the bound for using this pair as a source. Save the block maximum while
 * qd is live to avoid rereading the entire array for the global reduction.
 *
 * @param[out] work_qd       [n_tot] Log source bounds in candidate order.
 * @param[out] work_blk_max  One maximum per 256 candidates. The last slot is reserved for the next kernel.
 * @param[in]  all_pairs     [n_tot] Indices into the flattened dm_cond matrix.
 * @param[in]  all_q         [n_tot] Log Schwarz bounds in candidate order.
 * @param[in]  dm_cond       [nbas,nbas] Log density maxima from the shell block reduction.
 * @param[in]  n_tot         Number of candidate pairs.
 */
__global__ static void md_compute_qd_block_max_kernel(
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

/**
 * Reserve the extra slot after the block maxima for the global source
 * bound. The key builder uses it directly on device to screen targets.
 *
 * @param[in,out] work_blk_max  [n_max_blks+1] Read block maxima and write the global bound at index n_max_blks.
 * @param[in]     n_max_blks    Number of input maxima, excluding the output slot.
 */
__global__ static void md_reduce_qd_max_kernel(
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

/**
 * One composite uint64 key per candidate shell pair. Packing fields from
 * highest to lowest priority makes CuPy's ascending unsigned argsort
 * equivalent to sorting tuples (b, qb, qdb, eband, morton). The resulting
 * permutation both compacts active pairs and orders them for contraction.
 *
 * @verbatim
 * Bits    Field    Active values, in ascending sort order
 * 58..63  b        Index into sorted unique lij orders (0..15 from all_binfo)
 * 50..57  qb       Target log Schwarz bound q, strongest first
 * 42..49  qdb      Source bound qd = q + log(max|Dij|), strongest first
 * 32..41  unused   Always zero
 * 30..31  eband    Four exponent bands, diffuse to tight
 *  0..29  morton   Interleaved product-center coordinates, 10 bits per axis
 * @endverbatim
 *
 * b must dominate so each kernel receives a contiguous range with a single
 * Hermite component count. Within it, qb groups similar targets and qdb
 * groups similar sources within each target bin. A single strong pair can
 * otherwise raise a tile maximum enough to keep many weak interactions.
 * Bin the bounds instead of sorting exact floats so ties remain common.
 * The cached low 32 bits then group similar Gaussian widths and positions
 * for the warp-wide Boys fast path. Neither bound is sorted exactly, so
 * md_build_tile_maxima_kernel must compute both maxima for each tile.
 *
 * With the strongest possible partner, a pair can supply density when
 * qd >= src_cut and receive J when q >= tgt_cut. Keep either role.
 *
 * @verbatim
 * Source eligible   Target eligible   Key treatment
 * yes               either            qdb in [0, nbins-2]
 * no                yes               qdb = nbins-1 within its qb bin
 * no                no                UINT64_MAX, after all active buckets
 * @endverbatim
 *
 * @param[out]    keys             [n_tot] Composite keys in candidate order for ascending argsort.
 * @param[in,out] d_bucket_counts  [16] Zeroed by the caller, incremented once per active pair.
 * @param[in]     all_q            [n_tot] Log target bounds in candidate order.
 * @param[in]     work_qd          [n_tot] Log source bounds in candidate order.
 * @param[in]     all_morton       [n_tot] Cached low 32 bits of each key.
 * @param[in]     all_binfo        [n_tot] Low nibble holds b, high nibble holds log2(nbins).
 * @param[in]     work_blk_max     [n_max_blks+1] Last entry holds the global source bound.
 * @param[in]     n_tot            Number of candidate pairs.
 * @param[in]     n_max_blks       Index of the global maximum in work_blk_max.
 * @param[in]     eff_cutoff       Log threshold for a source and target bound summed together.
 * @param[in]     global_q_max     Largest log target bound across all candidates.
 */
__global__ static void md_build_pair_sort_keys_kernel(
    uint64_t * __restrict__ keys,
    int * __restrict__ d_bucket_counts,
    const float * __restrict__ all_q,
    const float * __restrict__ work_qd,
    const uint32_t * __restrict__ all_morton,
    const uint8_t * __restrict__ all_binfo,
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
            // _prepare_pair_buckets selects 16, 32 or 64 bins per axis.
            // Coarser bins leave more pairs to order spatially in small buckets.
            int nbins = 1 << (bi >> 4);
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

/**
 * Convert the active counts into starting offsets for each packed array.
 * A single thread scans at most 16 buckets, so the gather can write directly
 * to final positions without atomics or a host round trip. Empty buckets
 * retain their id and consume no space.
 *
 * @verbatim
 * Offset       Unit                              Consumer
 * p_off        active pairs                      Et group boundaries and J
 * xyz_off      Hermite coefficients              dm_xyz and vj_xyz
 * hier_off     floats in each of q and qd        tile screening
 * blk32_off    groups of 32 pairs                pyramid block lookup
 * tile_off     tiles of 16 pairs with lij <= 6   mixed-precision bounds
 * @endverbatim
 *
 * d_bucket_rt holds the six fields needed by the device kernels below.
 * d_meta_out starts with an eight-int header (has_work, pairs, coefficients,
 * groups of 32, precision tiles, largest bucket, pairs with lij <= 2,
 * hierarchy length). Python uses the following rows of four integers
 * (count, p_off, hier_off, tile_off) to build the launch list.
 *
 * @param[out] d_meta_out         [8+4*n_buckets] Header and per-bucket launch rows described above.
 * @param[out] d_bucket_rt        [n_buckets,6] Rows (count, p_off, hier_off, xyz_off, nf3, blk32_off).
 * @param[out] out_loc            Write only the final coefficient count at index sum(d_bucket_counts).
 * @param[out] out_group_offsets  [n_buckets+1] Pair offsets ending at the total active count.
 * @param[out] out_pair_groups    [n_buckets] Pair and tile ranges for mixed-precision bounds.
 * @param[in]  d_bucket_counts    [16] Active counts from the key builder.
 * @param[in]  bucket_meta        [n_buckets,2] Component count and Hermite order (nf3, lij).
 * @param[in]  n_buckets          Number of buckets, including those with no active pairs.
 */
__global__ static void md_scan_bucket_counts_kernel(
    int * __restrict__ d_meta_out,
    int * __restrict__ d_bucket_rt,
    int * __restrict__ out_loc,
    int * __restrict__ out_group_offsets,
    MDPairGroup * __restrict__ out_pair_groups,
    const int * __restrict__ d_bucket_counts,
    const int * __restrict__ bucket_meta,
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

/**
 * Apply the same permutation to pair ids, geometry and both screening
 * bounds. Recomputing geometry here avoids caching five doubles per
 * candidate. out_loc counts coefficients in pair order. The Et kernels
 * use the bucket's first offset and m_b as the component stride, so
 * component c of pair rel is stored at xyz_off + c*m_b + rel.
 *
 * @param[out] out_pairs    Active shell pair ids in contraction order.
 * @param[out] out_loc      Coefficient offsets for active pairs. The scan wrote the end offset.
 * @param[out] out_pdata    Five planes per bucket, starting at 5*p_off with stride m_b.
 * @param[out] out_q_hier   Per-pair log target bounds at the base of each hierarchy.
 * @param[out] out_qd_hier  Per-pair log source bounds at the base of each hierarchy.
 * @param[in]  sorted_idx   Sorted position to candidate index, used only for the active prefix.
 * @param[in]  all_pairs    Candidate shell pair ids encoded as i*nbas+j.
 * @param[in]  envs         Sorted basis data for recomputing pair geometry.
 * @param[in]  all_q        Log Schwarz bounds in candidate order.
 * @param[in]  work_qd      Density-weighted log bounds in candidate order.
 * @param[in]  all_binfo    Low nibble selects the bucket for each candidate.
 * @param[in]  d_meta_out   Entry 1 gives the length of the active prefix.
 * @param[in]  d_bucket_rt  Per-bucket offsets and strides from md_scan_bucket_counts_kernel.
 */
__global__ static void md_gather_active_pairs_kernel(
    int * __restrict__ out_pairs,
    int * __restrict__ out_loc,
    double * __restrict__ out_pdata,
    float * __restrict__ out_q_hier,
    float * __restrict__ out_qd_hier,
    const int64_t * __restrict__ sorted_idx,
    const int * __restrict__ all_pairs,
    RysIntEnvVars envs,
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

    int pair = all_pairs[src];
    out_pairs[dst] = pair;
    out_loc[dst] = xyz_off + rel * nf3;
    compute_pair_data(out_pdata + (size_t)p_off * 5 + rel, m_b, envs, pair);
    out_q_hier[hier_off + rel] = all_q[src];
    out_qd_hier[hier_off + rel] = work_qd[src];
}

/**
 * Build both sets of tile maxima once for all contraction tile widths.
 * Each bucket stores whole levels consecutively, from individual pairs
 * through groups of 32. Each padded group contributes 32+16+8+4+2+1 = 63
 * floats per hierarchy. tile_maxima_offset selects the requested level.
 *
 * @param[in,out] out_q_hier   Per-pair log target bounds, extended with padding and tile maxima.
 * @param[in,out] out_qd_hier  Per-pair log source bounds, extended with padding and tile maxima.
 * @param[in]     d_meta_out   Entry 0 flags work and entry 3 counts active groups of 32 pairs.
 * @param[in]     d_bucket_rt  Bucket counts and offsets mapping each block to its hierarchy.
 * @param[in]     n_buckets    Number of bucket descriptors to search.
 */
__global__ static void md_build_tile_maxima_kernel(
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

// Python owns the buffers. Arrays reside on the device except h_meta_out.
// envs is a host descriptor containing device pointers to basis data.
// The all_* arrays share the same n_tot candidate indices across J builds.

/**
 * Cache the density-independent low 32 bits of each pair's sort key.
 * The projection and quantization affect only the ordering of pairs.
 *
 * @param[out] keys       [n_tot] Exponent band and Morton code, reused as all_morton.
 * @param[in]  all_pairs  [n_tot] Shell pair ids encoded as i*nbas+j.
 * @param[in]  envs       Sorted basis exponents and coordinates.
 * @param[in]  pca_rot    [3,3] Row-major matrix with one principal axis per row.
 * @param[in]  mn0        Lower bound along the first axis in bohr.
 * @param[in]  mn1        Lower bound along the second axis in bohr.
 * @param[in]  mn2        Lower bound along the third axis in bohr.
 * @param[in]  inv0       Reciprocal span along the first axis in inverse bohr.
 * @param[in]  inv1       Reciprocal span along the second axis in inverse bohr.
 * @param[in]  inv2       Reciprocal span along the third axis in inverse bohr.
 * @param[in]  n_tot      Number of candidate pairs before density screening.
 * @param[in]  stream     CUDA stream for key generation.
 * @return Zero on success, nonzero on launch error.
 */
int MD_morton_keys(uint32_t *keys, const int *all_pairs, RysIntEnvVars *envs,
                   const double *pca_rot,
                   double mn0, double mn1, double mn2,
                   double inv0, double inv1, double inv2,
                   int n_tot, cudaStream_t stream)
{
    if (n_tot <= 0) return 0;
    LAUNCH_KERNEL(md_morton_keys_kernel, make_grid((n_tot + 255) / 256), make_block(256), 0, stream,
                  keys, all_pairs, *envs, pca_rot, mn0, mn1, mn2, inv0, inv1, inv2, n_tot);
    return cudaGetLastError() != cudaSuccess;
}

/**
 * Reduce each AO density block to one log bound for shell-pair screening.
 * Candidate k uses out[all_pairs[k]] in MD_prepare_pair_sort_keys.
 *
 * @param[out] out     [nbas,nbas] Natural log of the block maximum magnitude plus 1e-300.
 * @param[in]  dm      [nao,nao] Row-major density in the sorted AO basis.
 * @param[in]  ao_loc  [nbas+1] AO offsets delimiting each shell.
 * @param[in]  nbas    Number of shells in the sorted basis.
 * @param[in]  nao     Number of AOs in the sorted basis.
 * @param[in]  stream  CUDA stream for the reduction.
 * @return Zero on success, nonzero on launch error.
 */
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

/**
 * Screen candidates and build the composite keys described at
 * md_build_pair_sort_keys_kernel. Python sorts the indices on the same
 * stream. Keep work_qd and d_bucket_counts for MD_compact_active_pairs.
 *
 * @param[out] keys             [n_tot] Unsigned sort keys, UINT64_MAX for discarded pairs.
 * @param[out] d_bucket_counts  [16] Active pair counts indexed by Hermite bucket.
 * @param[out] work_qd          [n_tot] Density-weighted log bounds in candidate order.
 * @param[out] work_blk_max     [n_max_blks+1] Scratch for block maxima and the global maximum.
 * @param[in]  all_pairs        [n_tot] Shell pair ids indexing the flattened dm_cond.
 * @param[in]  all_q            [n_tot] Log Schwarz bounds in candidate order.
 * @param[in]  all_morton       [n_tot] Cached keys from MD_morton_keys.
 * @param[in]  all_binfo        [n_tot] Bucket id in the low nibble, log2(nbins) in the high nibble.
 * @param[in]  dm_cond          [nbas,nbas] Log density bounds from MD_condense_log_absmax_f32.
 * @param[in]  n_tot            Number of candidate pairs before density screening.
 * @param[in]  n_max_blks       Number of reduction blocks, ceil(n_tot/256).
 * @param[in]  eff_cutoff       Natural log of the effective screening threshold.
 * @param[in]  global_q_max     Maximum of all_q over all candidates.
 * @param[in]  stream           CUDA stream shared with the subsequent argsort.
 * @return Zero on success, nonzero on launch error.
 */
int MD_prepare_pair_sort_keys(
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
    LAUNCH_KERNEL(md_compute_qd_block_max_kernel, make_grid(n_max_blks), make_block(256), 0, stream,
                  work_qd, work_blk_max, all_pairs, all_q, dm_cond, n_tot);
    LAUNCH_KERNEL(md_reduce_qd_max_kernel, make_grid(1), make_block(256), 0, stream,
                  work_blk_max, n_max_blks);
    LAUNCH_KERNEL(md_build_pair_sort_keys_kernel, make_grid(n_max_blks), make_block(256), 0, stream,
                  keys, d_bucket_counts, all_q, work_qd, all_morton, all_binfo,
                  work_blk_max, n_tot, n_max_blks, eff_cutoff, global_q_max);
    return cudaGetLastError() != cudaSuccess;
}

/**
 * Pack surviving pairs by Hermite order so the Et transforms and MD_build_j
 * can read contiguous tiles without following the sort permutation.
 *
 * Only the first n = sum(d_bucket_counts) sorted indices survive. Counts
 * [2, 0, 1] and sorted_idx [3, 0, 2, 1] select candidates 3, 0 and 2.
 * out_group_offsets becomes [0, 2, 2, 3], preserving the empty bucket.
 *
 * Shapes below give buffer capacities. B = n_buckets and H = 63*max_blk32.
 * See md_scan_bucket_counts_kernel for the metadata fields.
 *
 * @param[out] h_meta_out         [8+4*B] Host copy of counts and offsets, ready on return.
 * @param[out] d_meta_out         [8+4*B] Device metadata shared by gather and tile reduction.
 * @param[out] d_bucket_rt        [B,6] Scratch for per-bucket counts, strides and offsets.
 * @param[out] out_pairs          [n_tot] First n shell pair ids in contraction order.
 * @param[out] out_loc            [n_tot+1] Cumulative Hermite counts through out_loc[n].
 * @param[out] out_group_offsets  [B+1] Bucket boundaries in out_pairs, ending at n.
 * @param[out] out_pair_groups    [B] MDPairGroup descriptors for mixed-precision bounds.
 * @param[out] out_pdata          [5*n_tot] Five FP64 geometry planes per active bucket.
 * @param[out] out_q_hier         [H] Log Schwarz bounds and their tile maxima.
 * @param[out] out_qd_hier        [H] Density-weighted log bounds and their tile maxima.
 * @param[in]  sorted_idx         [n_tot] argsort(keys), mapping sorted positions to candidates.
 * @param[in]  all_pairs          [n_tot] Original shell pair ids encoded as i*nbas+j.
 * @param[in]  envs               Sorted basis data for recomputing active pair geometry.
 * @param[in]  all_q              [n_tot] Log Schwarz bounds in candidate order.
 * @param[in]  work_qd            [n_tot] Log source bounds from MD_prepare_pair_sort_keys.
 * @param[in]  all_binfo          [n_tot] Low nibble selects the candidate's bucket.
 * @param[in]  d_bucket_counts    [16] Active counts from MD_prepare_pair_sort_keys.
 * @param[in]  bucket_meta        [B,2] Hermite component count and order (nf3, lij).
 * @param[in]  n_tot              Number of candidates including discarded pairs.
 * @param[in]  n_buckets          Number of Hermite orders including empty buckets.
 * @param[in]  max_blk32          Sum of ceil(candidate count/32) over buckets before screening.
 * @param[in]  stream             CUDA stream synchronized after copying metadata to the host.
 * @return Zero on success, nonzero on CUDA error. With no candidates
 *         or buckets only the eight host header entries are cleared.
 */
int MD_compact_active_pairs(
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
    RysIntEnvVars *envs,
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
    LAUNCH_KERNEL(md_gather_active_pairs_kernel, make_grid((n_tot + 255) / 256), make_block(256), 0, stream,
                  out_pairs, out_loc, out_pdata, out_q_hier, out_qd_hier,
                  sorted_idx, all_pairs, *envs, all_q, work_qd, all_binfo,
                  d_meta_out, d_bucket_rt);
    LAUNCH_KERNEL(md_build_tile_maxima_kernel, make_grid(max_blk32), make_block(32), 0, stream,
                  out_q_hier, out_qd_hier, d_meta_out, d_bucket_rt, n_buckets);

    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(h_meta_out, d_meta_out, (size_t)(8 + 4 * n_buckets) * sizeof(int),
                              cudaMemcpyDeviceToHost, stream);
    }
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(stream);
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in MD_compact_active_pairs: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

}
