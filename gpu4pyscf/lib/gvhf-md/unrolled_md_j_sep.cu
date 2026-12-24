#include "gvhf-md/md_j_1dm_sep.cuh"

/**
 * At M = LIJ + LKL = 9, the full Hermite tensor would require nf3(9) = 220 doubles per thread.
 * contract_slice_f64 applies the x and y recurrences to the Boys values, then contracts each
 * R[P,Q,:] before advancing Q. Separate passes for Jkl and Jij trade repeated recurrence work for
 * fewer live accumulators. Each thread handles one ij pair and one kl pair at a time.
 *
 * @param[in,out] jk         Density and Boys inputs with J accumulated into jk.vj.
 * @param[in]     bounds     Active pair ranges, geometry, tile maxima and log cutoff.
 * @param[in]     q_cond_ij  Per-pair ij log bounds for the path without tile maxima.
 * @param[in]     q_cond_kl  Per-pair kl log bounds for the path without tile maxima.
 * @param[in]     bounds_ij,bounds_kl  Optional ij and kl precision bounds. Skip tiles owned by FP32.
 * @param[in]     rt_tilex   Number of 16-pair ij tiles sharing one kl batch.
 */
template<int LIJ, int LKL, int TILEY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(255) static
#else
__global__ static
#endif
void md_j_sep_f64_kernel(MDMatrix jk, MDBoundsInfo bounds,
                         float *q_cond_ij, float *q_cond_kl, int rt_tilex,
                         const float *bounds_ij = nullptr, const float *bounds_kl = nullptr)
{
    static_assert(TILEY <= 32, "TILEY must fit in 32-bit ballot mask");
    static_assert(LIJ + LKL < 10, "md_j_sep_f64_kernel supports M < 10");
    setup_context();
    constexpr int M = LIJ + LKL;
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int KL = TILEY * N;
    constexpr int VJ_STRIDE = KL + 1;
    constexpr HermiteComponents<LKL> kl_comp;

    int tx = threadIdx_x;
    int ty = threadIdx_y;
    int tid = tx + N * ty;
    int ij_cta0 = blockIdx_x * rt_tilex * N;
    int kl_block = blockIdx_y + gridDim_y * blockIdx_z;
    int kl0 = kl_block * KL;
    if (kl0 >= bounds.npairs_kl || ij_cta0 >= bounds.npairs_ij) return;
    bool same = LIJ == LKL && bounds.pair_ij_mapping == bounds.pair_kl_mapping;
    int ij_cta_last = (blockIdx_x * rt_tilex + rt_tilex - 1) * N;
    if (same && ij_cta_last < kl0) return;
    if (!bounds.q_tile_ij_max && rt_tilex == 1 && q_cond_ij[ij_cta0] + q_cond_kl[kl0] < bounds.cutoff) {
        return;
    }

    DYNAMIC_SHARED_PTR(double, shm);
    double2 *Rq2 = reinterpret_cast<double2 *>(shm);
    double *sh_w_kl = shm + 4 * KL;
    double *dkl_sh = sh_w_kl + KL;
    double *vj_kl_sh = dkl_sh + nf3(LKL) * KL;
    double *meta_base = vj_kl_sh + nf3(LKL) * VJ_STRIDE;
    uint32_t *sh_kl_mask = reinterpret_cast<uint32_t *>(meta_base);
    uint32_t *sh_vkl_mask = sh_kl_mask + 32;
    uint32_t *sh_vij_mask = sh_vkl_mask + 32;
    uint32_t *sh_ctrl = sh_vij_mask + 32;
    float *sh_q_kl = reinterpret_cast<float *>(meta_base + 50);
    float *sh_qd_kl = sh_q_kl + 32;
    double *Rp = meta_base + 88;
    double *scratch = Rp + 5 * N;

    // Borrow Rq2 until the barrier after screening releases it for geometry.
    float *sh_q_kl_scaled = reinterpret_cast<float *>(shm);
    float *sh_qd_kl_fp32 = sh_q_kl_scaled + 32;
    if (tid < 96) sh_kl_mask[tid] = 0u;
    if (tid < 4) sh_ctrl[tid] = 0u;
    if (tid < TILEY) {
        int start = kl0 + tid * N;
        bool v = start < bounds.npairs_kl;
        if (bounds_ij && v) {
            int tile = kl_block * TILEY + tid;
            sh_q_kl_scaled[tid] = bounds_kl[3*tile];
            sh_qd_kl_fp32[tid] = bounds_kl[3*tile+1];
        }
        sh_q_kl[tid] = v ? (bounds.q_tile_kl_max ? bounds.q_tile_kl_max[kl_block * TILEY + tid] : q_cond_kl[start]) : -700.f;
        sh_qd_kl[tid] = v ? bounds.qd_kl_max[kl_block * TILEY + tid] : -700.f;
    }
    __syncthreads();

    // A tile survives if either log bound reaches cutoff. For surviving
    // tiles, keep the weaker direction within 1.5 log units of cutoff
    // (about 0.22 times the linear threshold). Without tile maxima both
    // directions run. Bit b in each row selects kl batch b for that ij tile.
    //
    // Bound                  Mask          Contraction
    // a = qd_ij + q_kl       sh_vkl_mask   Dij -> Jkl
    // b = qd_kl + q_ij       sh_vij_mask   Dkl -> Jij
    float dir_cut = bounds.q_tile_ij_max ? (bounds.cutoff - 1.5f) : -1e30f;
    {
        int warp = tid / WARP_SIZE;
        int lane = tid % WARP_SIZE;
        uint32_t my_row_bits = 0u;
        uint32_t my_union_kl = 0u;
        uint32_t my_union_vkl = 0u;
        for (int ti = warp; ti < rt_tilex; ti += (N * N) / WARP_SIZE) {
            int tile_ij = blockIdx_x * rt_tilex + ti;
            int ij_start = tile_ij * N;
            if (ij_start >= bounds.npairs_ij) break;
            float qij = bounds.q_tile_ij_max ? bounds.q_tile_ij_max[tile_ij] : q_cond_ij[ij_start];
            float qdij = bounds.qd_ij_max[tile_ij];
            int kl_start = kl0 + lane * N;
            bool keep = (lane < TILEY) && (kl_start < bounds.npairs_kl) && !(same && ij_start < kl_start);
            bool kv = false, iv = false;
            if (keep) {
                float a = qdij + sh_q_kl[lane];
                float b = sh_qd_kl[lane] + qij;
                keep = !(a < bounds.cutoff && b < bounds.cutoff);
                // Skip this tile pair here if FP32 handles both J updates.
                if (keep && bounds_ij) {
                    float q_ij_scaled = bounds_ij[3*tile_ij];
                    float qd_ij_fp32 = bounds_ij[3*tile_ij+1];
                    keep = !(q_ij_scaled * sh_qd_kl_fp32[lane] < 1.f &&
                             sh_q_kl_scaled[lane] * qd_ij_fp32 < 1.f);
                }
                if (keep) {
                    kv = (a >= dir_cut);
                    iv = (b >= dir_cut);
                    if (!kv && !iv) { kv = true; iv = true; }
                }
            }
            uint32_t kmask = (uint32_t)__ballot_sync(~lane_mask_t(0), keep);
            uint32_t vkl_m = (uint32_t)__ballot_sync(~lane_mask_t(0), kv);
            uint32_t vij_m = (uint32_t)__ballot_sync(~lane_mask_t(0), iv);
            if (lane == 0 && kmask != 0u) {
                sh_kl_mask[ti] = kmask;
                sh_vkl_mask[ti] = vkl_m;
                sh_vij_mask[ti] = vij_m;
                my_row_bits |= (1u << ti);
                my_union_kl |= kmask;
                my_union_vkl |= vkl_m;
            }
        }
        if (lane == 0 && my_row_bits != 0u) {
            atomicOr(&sh_ctrl[0], my_row_bits);
            atomicOr(&sh_ctrl[1], my_union_kl);
            atomicOr(&sh_ctrl[2], my_union_vkl);
        }
    }
    __syncthreads();
    uint32_t row_mask = sh_ctrl[0];
    if (!row_mask) return;
    uint32_t union_kl = sh_ctrl[1];
    uint32_t union_vkl = sh_ctrl[2];

    // Stage kl data once for all active ij rows. Differentiating Pij - Pkl
    // gives a minus sign per kl derivative. Apply this phase to Dkl here
    // for pass 2 and to Jkl in pass1_slice_sep1d_f64 for pass 1.
    int kl_base = bounds.pair_kl_loc[0];
    for (int i = tid; i < KL; i += N * N) {
        if (union_kl & (1u << (i / N))) {
            int idx_kl = kl0 + i;
            bool valid_kl = idx_kl < bounds.npairs_kl;
            double v[5];
            cache_pair_data(v, 1, bounds.pdata_kl, bounds.npairs_kl, idx_kl, 1e4);
            Rq2[2 * i + 0] = make_double2(v[0], v[1]);
            Rq2[2 * i + 1] = make_double2(v[2], v[3]);
            double w_kl = MD_PI_32 * v[4];
            sh_w_kl[i] = w_kl;
            int kl_loc = kl_base + (valid_kl ? idx_kl : kl0);
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) {
                Component b = kl_comp.xyz[k];
                double dk = valid_kl ? (w_kl * jk.dm[kl_loc + k * bounds.npairs_kl]) : 0.;
                dkl_sh[k * KL + i] = ((b.x + b.y + b.z) & 1) ? -dk : dk;
                vj_kl_sh[k * VJ_STRIDE + i] = 0.;
            }
        }
    }
    __syncthreads();

    int ij_base = bounds.pair_ij_loc[0];

    for (int ti = 0; ti < rt_tilex; ++ti) {
        if (!(row_mask & (1u << ti))) continue;
        int ij0 = ij_cta0 + ti * N;
        int task_ij = ij0 + tx;
        bool valid_ij = task_ij < bounds.npairs_ij;
        uint32_t vkl_m_ti = sh_vkl_mask[ti];
        uint32_t vij_m_ti = sh_vij_mask[ti];

        if (ty == 0) {
            cache_pair_data(Rp + tx, N, bounds.pdata_ij, bounds.npairs_ij, task_ij, 1e4);
            Rp[tx + 4 * N] *= MD_PI_32;
        }
        __syncthreads();

        double *dij_sh = scratch;
        for (int idx = tid; idx < nf3(LIJ) * N; idx += N * N) {
            int c = idx / N;
            int p = idx % N;
            int p_ij = ij0 + p;
            dij_sh[idx] = (vkl_m_ti != 0u && p_ij < bounds.npairs_ij) ? (Rp[p + 4 * N] * jk.dm[ij_base + p_ij + c * bounds.npairs_ij]) : 0.;
        }
        __syncthreads();

        // Pass 1 reduces Dij -> Jkl into shared memory across ij rows.
        // For LKL=4, split the 35 outputs by x order (0, 1, 2..4) to limit
        // register pressure. All three slices reuse the same Boys values.
        {
            uint32_t active = vkl_m_ti;
#pragma unroll 1
            for (int batch = 0; batch < TILEY && active; ++batch, active >>= 1) {
                if (!(active & 1u)) continue;
                int task_kl = kl0 + batch * N + ty;
                int j = batch * N + ty;
                double2 q01 = Rq2[2 * j + 0];
                double2 q23 = Rq2[2 * j + 1];
                double sym_fac = (valid_ij && task_kl < bounds.npairs_kl) ? 1.0 : 0.0;
                if (same) {
                    if (task_ij == task_kl) sym_fac *= .5;
                    else if (task_ij < task_kl) sym_fac = 0.;
                }
                double x = Rp[tx] - q01.x;
                double y = Rp[tx + N] - q01.y;
                double z = Rp[tx + 2 * N] - q23.x;
                double f[M + 1];
                boys_unrolled_wscaled<M>(jk.boys, f, Rp[tx + 3 * N], q23.y, x * x + y * y + z * z, sym_fac);
                if constexpr (LKL == 4) {
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, LKL, 0, 15>(
                        vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, LKL, 15, 10>(
                        vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, LKL, 25, 10>(
                        vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                } else {
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, LKL, 0, nf3(LKL)>(
                        vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                }
            }
        }
        __syncthreads();

        // Pass 2 accumulates Dkl -> Jij over all active kl batches for one
        // output slice at a time. Each slice recomputes the Boys values.
        // static_for makes the slice length and output offsets compile-time
        // constants so vij can be held in registers.
        //
        // md_j_unrolled_sep instantiates only LIJ=5 and 6. At fixed x order
        // t there are (LIJ-t+1)*(LIJ-t+2)/2 possible (u,v) components.
        // The cuts are exclusive end offsets after the initial zero. Limit
        // each slice to 21 doubles, splitting the 28 terms at t=0 for LIJ=6.
        //
        // LIJ   t in successive slices     Slice lengths        Total
        //   5   0, 1, 2..5                 21,15,20                56
        //   6   0, 0, 1, 2, 3..6           13,15,21,15,20          84
        constexpr int cuts5[] = {0, 21, 36, 56};
        constexpr int cuts6[] = {0, 13, 28, 49, 64, 84};
        md_sep1d::static_for<0, LIJ == 5 ? 3 : 5>([&](auto slice) {
            constexpr int i = decltype(slice)::value;
            constexpr int start = LIJ == 5 ? cuts5[i] : cuts6[i];
            constexpr int end = LIJ == 5 ? cuts5[i+1] : cuts6[i+1];
            constexpr int len = end - start;
            double vij[len] = {};
            uint32_t active = vij_m_ti;
#pragma unroll 1
            for (int batch = 0; batch < TILEY && active; ++batch, active >>= 1) {
                if (!(active & 1u)) continue;
                int task_kl = kl0 + batch * N + ty;
                int j = batch * N + ty;
                double2 q01 = Rq2[2 * j + 0];
                double2 q23 = Rq2[2 * j + 1];
                double sym_fac = (valid_ij && task_kl < bounds.npairs_kl) ? 1.0 : 0.0;
                if (same) {
                    if (task_ij == task_kl) sym_fac *= .5;
                    else if (task_ij < task_kl) sym_fac = 0.;
                }
                double x = Rp[tx] - q01.x;
                double y = Rp[tx + N] - q01.y;
                double z = Rp[tx + 2 * N] - q23.x;
                double f[M + 1];
                boys_unrolled_wscaled<M>(jk.boys, f, Rp[tx + 3 * N], q23.y, x * x + y * y + z * z, sym_fac);
                md_sep1d::contract_slice_f64<LKL, LIJ, start>(
                    vij, dkl_sh + j, KL, f, x, y, z);
            }
            double w_ij = Rp[tx + 4 * N];
#pragma unroll
            for (int c = 0; c < len; ++c) vij[c] *= w_ij;
            md_sep1d::flush_vij_slice_f64<len>(jk, bounds, scratch, vij, ij0, start, tx, ty, vij_m_ti != 0u);
        });
        __syncthreads();
    }

    for (int j = tid; j < KL; j += N * N) {
        if ((union_vkl & (1u << (j / N))) && (kl0 + j < bounds.npairs_kl)) {
            int kl_loc = kl_base + kl0 + j;
            double w_kl = sh_w_kl[j];
#pragma unroll
            for (int c = 0; c < nf3(LKL); ++c) {
                double val = vj_kl_sh[c * VJ_STRIDE + j] * w_kl;
                if (val != 0.) {
                    atomicAdd(jk.vj + kl_loc + c * bounds.npairs_kl, val);
                }
            }
        }
    }
}

/**
 * Launch the two-pass FP64 kernel for one high-order bucket pair. The input staging area becomes
 * reduction scratch after the first pass.
 *
 * @param[in,out] jk         Density and Boys inputs with J accumulated into jk.vj.
 * @param[in]     bounds     Active pair ranges, geometry, tile maxima and log cutoff.
 * @param[in]     q_cond_ij  Per-pair ij log bounds for the path without tile maxima.
 * @param[in]     q_cond_kl  Per-pair kl log bounds for the path without tile maxima.
 * @param[in]     bounds_ij,bounds_kl  Precision bounds for the FP32 grid, or null for pure FP64.
 * @param[in]     stream     CUDA stream for asynchronous launches.
 * @return One to tell the dispatcher that this task was submitted.
 */
template<int LIJ, int LKL, int TILEY>
static int launch_md_j_sep(MDMatrix *jk, MDBoundsInfo *bounds,
                           float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                           const float *bounds_ij, const float *bounds_kl)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int kl = TILEY * N;
    constexpr int vj_stride = kl + 1;
    // Shared memory in doubles. Keep kl geometry and weight (5 per pair),
    // Dkl and padded Jkl across ij rows. Rp (5 per ij pair) must survive
    // both passes. The 88 metadata slots include 3*32 mask words and 4
    // control words (50 doubles), 2*32 float bounds (32 doubles) and 6 padding.
    constexpr int persist = 5 * kl + nf3(LKL) * kl + nf3(LKL) * vj_stride + 88 + 5 * N;
    // The barrier after pass 1 releases Dij (nf3(LIJ) components for N
    // pairs). flush_vij_slice_f64 reuses that space to transpose up to
    // four N x N planes per reduction, so only the larger allocation is needed.
    constexpr int scratch = (nf3(LIJ) * N > 4 * N * N) ? (nf3(LIJ) * N) : (4 * N * N);
    constexpr int bytes = (persist + scratch) * sizeof(double);
    static_assert(bytes <= 48 * 1024, "FP64 sep kernel exceeds 48KB default shared memory");

    // Reuse kl data for up to eight 16-pair ij tiles. As in launch_md_j,
    // halve reuse on small grids to target 864 blocks (8 per SM on the
    // 108-SM A100 used for tuning). Without tile maxima use one ij tile.
    int rt_tilex = 1;
    if (bounds->q_tile_ij_max) {
        int ntiles_ij = (bounds->npairs_ij + 15) >> 4;
        int ny = (bounds->npairs_kl + kl - 1) / kl;
        bool same = (LIJ == LKL) && (bounds->pair_ij_mapping == bounds->pair_kl_mapping);
        int tx = 8 > ntiles_ij ? (ntiles_ij > 0 ? ntiles_ij : 1) : 8;
        while (tx > 1) {
            long long ctas = (long long)((ntiles_ij + tx - 1) / tx) * ny;
            if (same) ctas = (ctas + 1) >> 1;
            if (ctas >= 864) break;
            tx >>= 1;
        }
        rt_tilex = tx < 1 ? 1 : tx;
    }
    int bsize_ij = rt_tilex * N;
    auto blocks = md_j_grid((bounds->npairs_ij + bsize_ij - 1) / bsize_ij, (bounds->npairs_kl + kl - 1) / kl);
    auto threads = make_block(N, N);
    LAUNCH_KERNEL((md_j_sep_f64_kernel<LIJ, LKL, TILEY>), blocks, threads, bytes, stream,
                  *jk, *bounds, q_cond_ij, q_cond_kl, rt_tilex, bounds_ij, bounds_kl);
    return 1;
}

/**
 * Handle the high-order Coulomb cases that use separable Hermite slices. Other cases continue
 * through md_j_unrolled.
 *
 * @param[in,out] jk         Density and Boys inputs with J accumulated into jk.vj.
 * @param[in]     bounds     Active pair ranges, geometry, tile maxima and log cutoff.
 * @param[in]     q_cond_ij  Per-pair ij log bounds for the path without tile maxima.
 * @param[in]     q_cond_kl  Per-pair kl log bounds for the path without tile maxima.
 * @param[in]     bounds_ij,bounds_kl  Precision bounds for the FP32 grid, or null for pure FP64.
 * @param[in]     stream     CUDA stream for asynchronous launches.
 * @return One when dispatched, zero to continue FP64 dispatch.
 */
int md_j_unrolled_sep(MDMatrix *jk, MDBoundsInfo *bounds,
                      float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                      const float *bounds_ij, const float *bounds_kl)
{
    if (jk->omega != 0) return 0;
#define LAUNCH_SEP(I, K, T) case I*11+K: return launch_md_j_sep<I, K, T>(jk, bounds, q_cond_ij, q_cond_kl, stream, bounds_ij, bounds_kl)
    switch (bounds->lij * 11 + bounds->lkl) {
    LAUNCH_SEP(5, 2, 4);
    LAUNCH_SEP(5, 3, 4);
    LAUNCH_SEP(5, 4, 2);
    LAUNCH_SEP(6, 2, 4);
    LAUNCH_SEP(6, 3, 4);
    default: return 0;
    }
#undef LAUNCH_SEP
}
