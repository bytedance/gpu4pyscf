#include "gvhf-md/unrolled_md_j.cuh"

// Multi-tile 1-DM FP64 MD kernel (omega == 0 only, M < 10):
// - H28: Rp (px, py, pz, pp2) kept in registers on low/mid-L kernels, Rq loaded via double2 LDS.128
// - H30: Pair weights w_ij = pi^(3/2)*p3_ij and w_kl = pi^(3/2)*p3_kl factored into dm and vj
// - H31: Independent one-way directional tile gating (sh_vkl_mask / sh_vij_mask) across all pairs
template<int LIJ, int LKL, int TILEY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(((LIJ <= 2 && LKL <= 2) || (LIJ == 3 && LKL == 0)) ? 128 : 255) static
#else
__global__ static
#endif
void md_j_unrolled_kernel(RysIntEnvVars envs, MDMatrix jk, MDBoundsInfo bounds,
                          float *q_cond_ij, float *q_cond_kl,
                          const float *wi, const float *wk,
                          const double *gi, const double *gk, int rt_tilex)
{
    static_assert(TILEY <= 32, "TILEY must fit in 32-bit ballot mask");
    static_assert(LIJ + LKL < 10, "md_j_unrolled_kernel supports M < 10");
    setup_context();
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int KL = TILEY * N;
    constexpr int VJ_STRIDE = KL + 1;
    constexpr bool traces = LIJ >= 3 && LIJ <= 4 && LKL >= 2;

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
    // H30: Rq2 needs only 4*KL doubles (qx, qy, qz, q2); sh_w_kl[KL] holds pi^(3/2)*q3 for epilogue.
    double2 *Rq2 = reinterpret_cast<double2 *>(shm);
    double *sh_w_kl = shm + 4 * KL;
    double *dkl_sh = sh_w_kl + KL;
    double *vj_kl_sh = dkl_sh + nf3(LKL) * KL;
    double *tr_k = vj_kl_sh + nf3(LKL) * VJ_STRIDE;
    double *meta_base = tr_k + (traces && LKL == 3 ? 3 * KL : 0);
    uint32_t *sh_kl_mask = reinterpret_cast<uint32_t *>(meta_base);       // 32 uint32s = 16 doubles
    uint32_t *sh_vkl_mask = sh_kl_mask + 32;                              // 32 uint32s = 16 doubles
    uint32_t *sh_vij_mask = sh_vkl_mask + 32;                             // 32 uint32s = 16 doubles
    uint32_t *sh_ctrl = sh_vij_mask + 32;                                 // [0]=row_mask, [1]=union_kl, [2]=union_vkl
    float *sh_q_kl = reinterpret_cast<float *>(meta_base + 50);           // 32 floats
    float *sh_qd_kl = sh_q_kl + 32;                                       // 32 floats
    float *sh_wk0 = sh_qd_kl + 32;                                        // 32 floats
    float *sh_wk1 = sh_wk0 + 32;                                          // 32 floats (ends at meta_base + 114)
    double *scratch = meta_base + 120;

    if (tid < 96) sh_kl_mask[tid] = 0u;
    if (tid < 4) sh_ctrl[tid] = 0u;
    if (tid < TILEY) {
        int start = kl0 + tid * N;
        bool v = start < bounds.npairs_kl;
        sh_q_kl[tid] = v ? (bounds.q_tile_kl_max ? bounds.q_tile_kl_max[kl_block * TILEY + tid] : q_cond_kl[start]) : -700.f;
        sh_qd_kl[tid] = v ? bounds.qd_kl_max[kl_block * TILEY + tid] : -700.f;
        if (wi) {
            sh_wk0[tid] = v ? wk[(kl_block * TILEY + tid) * 3 + 0] : 0.f;
            sh_wk1[tid] = v ? wk[(kl_block * TILEY + tid) * 3 + 1] : 0.f;
        }
    }
    __syncthreads();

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
            float wi0 = wi ? wi[tile_ij * 3 + 0] : 0.f;
            float wi1 = wi ? wi[tile_ij * 3 + 1] : 0.f;
            int kl_start = kl0 + lane * N;
            bool keep = (lane < TILEY) && (kl_start < bounds.npairs_kl) && !(same && ij_start < kl_start);
            bool kv = false, iv = false;
            if (keep) {
                float a = qdij + sh_q_kl[lane];
                float b = sh_qd_kl[lane] + qij;
                keep = !(a < bounds.cutoff && b < bounds.cutoff);
                if (keep && wi) {
                    if (wi0 * sh_wk1[lane] < 1.f && sh_wk0[lane] * wi1 < 1.f) keep = false;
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

    int kl_base = bounds.pair_kl_loc[0];
    for (int i = tid; i < KL; i += N * N) {
        if (union_kl & (1u << (i / N))) {
            int idx_kl = kl0 + i;
            bool valid_kl = idx_kl < bounds.npairs_kl;
            double v0, v1, v2, v3, v4;
            if (bounds.pdata_kl) {
                if (valid_kl) {
                    v0 = bounds.pdata_kl[(size_t)0 * bounds.npairs_kl + idx_kl];
                    v1 = bounds.pdata_kl[(size_t)1 * bounds.npairs_kl + idx_kl];
                    v2 = bounds.pdata_kl[(size_t)2 * bounds.npairs_kl + idx_kl];
                    v3 = bounds.pdata_kl[(size_t)3 * bounds.npairs_kl + idx_kl];
                    v4 = bounds.pdata_kl[(size_t)4 * bounds.npairs_kl + idx_kl];
                } else {
                    v0 = v1 = v2 = 1e4; v3 = 1.; v4 = 0.;
                }
            } else if (gk) {
                const double *src = gk + idx_kl / 16 * 80 + idx_kl % 16;
                v0 = src[0]; v1 = src[16]; v2 = src[32]; v3 = src[48]; v4 = valid_kl ? src[64] : 0.;
            } else {
                double tmp[5];
                cache_pair_data(tmp, 1, envs, bounds.pair_kl_mapping, idx_kl, bounds.npairs_kl);
                v0 = tmp[0]; v1 = tmp[1]; v2 = tmp[2]; v3 = tmp[3]; v4 = valid_kl ? tmp[4] : 0.;
            }
            Rq2[2 * i + 0] = make_double2(v0, v1);
            Rq2[2 * i + 1] = make_double2(v2, v3);
            double w_kl = valid_kl ? (MD_PI_32 * v4) : 0.;
            sh_w_kl[i] = w_kl;
            int kl_loc = kl_base + (valid_kl ? idx_kl : kl0);
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) {
                dkl_sh[k * KL + i] = valid_kl ? (w_kl * jk.dm[kl_loc + k * bounds.npairs_kl]) : 0.;
                vj_kl_sh[k * VJ_STRIDE + i] = 0.;
            }
            if constexpr (traces && LKL == 3) {
                cubic_trace(tr_k + i, dkl_sh + i, KL, KL);
            }
        }
    }
    __syncthreads();

    int ij_base = bounds.pair_ij_loc[0];
    constexpr bool cache_dij_reg = (LIJ <= 1);
    constexpr bool reg_rp = (LIJ <= 2 && LKL <= 2) || (LIJ == 3 && LKL >= 1 && LKL <= 2);

    for (int ti = 0; ti < rt_tilex; ++ti) {
        if (!(row_mask & (1u << ti))) continue;
        int ij0 = ij_cta0 + ti * N;
        int task_ij = ij0 + tx;
        bool valid_ij = task_ij < bounds.npairs_ij;
        int ij_loc = ij_base + (valid_ij ? task_ij : ij0);
        uint32_t vkl_m_ti = sh_vkl_mask[ti];
        uint32_t vij_m_ti = sh_vij_mask[ti];

        double *Rp = scratch;
        double *tr_i = Rp + 5 * N;
        double *dij_sh = tr_i + (traces && LIJ == 3 ? 3 * N : 0);

        if (ty == 0) {
            if (bounds.pdata_ij) {
                if (valid_ij) {
#pragma unroll
                    for (int s = 0; s < 5; ++s) Rp[tx + s * N] = bounds.pdata_ij[(size_t)s * bounds.npairs_ij + task_ij];
                } else {
                    Rp[tx] = Rp[tx + N] = Rp[tx + 2 * N] = 1e4;
                    Rp[tx + 3 * N] = 1.;
                    Rp[tx + 4 * N] = 0.;
                }
            } else if (gi) {
                const double *src = gi + task_ij / 16 * 80 + task_ij % 16;
#pragma unroll
                for (int s = 0; s < 5; ++s) Rp[tx + s * N] = src[s * 16];
                if (!valid_ij) Rp[tx + 4 * N] = 0.;
            } else {
                cache_pair_data(Rp + tx, N, envs, bounds.pair_ij_mapping, task_ij, bounds.npairs_ij);
                if (!valid_ij) Rp[tx + 4 * N] = 0.;
            }
            Rp[tx + 4 * N] *= MD_PI_32;
        }
        __syncthreads();

        double w_ij = Rp[tx + 4 * N];
        if constexpr (!cache_dij_reg) {
            if (vkl_m_ti != 0u) {
                for (int idx = tid; idx < nf3(LIJ) * N; idx += N * N) {
                    int c = idx / N;
                    int p = idx % N;
                    int p_ij = ij0 + p;
                    dij_sh[idx] = (p_ij < bounds.npairs_ij) ? (Rp[p + 4 * N] * jk.dm[ij_base + p_ij + c * bounds.npairs_ij]) : 0.;
                }
            }
            __syncthreads();
            if constexpr (traces && LIJ == 3) {
                if (vkl_m_ti != 0u) {
                    if (ty == 0) cubic_trace(tr_i + tx, dij_sh + tx, N, N);
                    __syncthreads();
                }
            }
        }

        double dij0[cache_dij_reg ? nf3(LIJ) : 1];
        if constexpr (cache_dij_reg) {
            if (vkl_m_ti != 0u) {
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) dij0[i] = valid_ij ? (w_ij * jk.dm[ij_loc + i * bounds.npairs_ij]) : 0.;
            }
        }
        double rp0 = 0., rp1 = 0., rp2 = 0., rp3 = 0.;
        if constexpr (reg_rp) {
            rp0 = Rp[tx]; rp1 = Rp[tx + N]; rp2 = Rp[tx + 2 * N]; rp3 = Rp[tx + 3 * N];
        }

        double vj_ij[nf3(LIJ)] = {};
        uint32_t active = sh_kl_mask[ti];
#pragma unroll 1
        for (int batch = 0; batch < TILEY && active; ++batch, active >>= 1) {
            if (!(active & 1u)) continue;
            bool do_vkl = (vkl_m_ti >> batch) & 1u;
            bool do_vij = (vij_m_ti >> batch) & 1u;
            int task_kl = kl0 + batch * N + ty;
            int j = batch * N + ty;
            double2 q01 = Rq2[2 * j + 0];
            double2 q23 = Rq2[2 * j + 1];
            double px = reg_rp ? rp0 : Rp[tx];
            double py = reg_rp ? rp1 : Rp[tx + N];
            double pz = reg_rp ? rp2 : Rp[tx + 2 * N];
            double pp2 = reg_rp ? rp3 : Rp[tx + 3 * N];
            double sym_fac = (valid_ij && task_kl < bounds.npairs_kl) ? 1.0 : 0.0;
            if (same) {
                if (task_ij == task_kl) sym_fac *= .5;
                else if (task_ij < task_kl) sym_fac = 0.;
            }
            double x = px - q01.x;
            double y = py - q01.y;
            double z = pz - q23.x;
            double vj_kl[(nf3(LKL) + 3) / 4 * 4] = {};
            contract_fp64_wscaled<LIJ, LKL, KL>(
                jk, vj_ij, vj_kl,
                pp2, q23.y, x, y, z, sym_fac, tr_i + tx, tr_k + j,
                cache_dij_reg ? dij0 : (dij_sh + tx), cache_dij_reg ? 1 : N,
                dkl_sh + j, KL, do_vij, do_vkl);
            if (do_vkl) {
                reduce_kl_shm<LKL, double>(vj_kl_sh, j, VJ_STRIDE, vj_kl);
            }
        }
        if (vij_m_ti != 0u) {
#pragma unroll
            for (int c = 0; c < nf3(LIJ); ++c) vj_ij[c] *= w_ij;
            reduce_ij<LIJ, 4>(jk, bounds, scratch, vj_ij, ij0, tx, ty);
        }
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

template<int LIJ, int LKL, int TILEY>
static int launch_md_j(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                       float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                       const float *wi, const float *wk,
                       const double *gi, const double *gk)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int kl = TILEY * N;
    constexpr int vj_stride = kl + 1;
    constexpr bool traces = LIJ >= 3 && LIJ <= 4 && LKL >= 2;
    constexpr int persist = 5 * kl + nf3(LKL) * kl + nf3(LKL) * vj_stride
                          + (traces && LKL == 3 ? 3 * kl : 0) + 120;
    constexpr int stage_ij = 5 * N + (traces && LIJ == 3 ? 3 * N : 0) + (LIJ <= 1 ? 0 : nf3(LIJ) * N);
    constexpr int red_ij = (ij_reduction_width[LIJ] <= 4 ? ij_reduction_width[LIJ] : 4) * N * N;
    constexpr int scratch = stage_ij > red_ij ? stage_ij : red_ij;
    constexpr int bytes = (persist + scratch) * sizeof(double);
    static_assert(bytes <= 48 * 1024, "FP64 unrolled kernel exceeds 48KB default shared memory");

    auto pick_tx = [&](int max_t) {
        if (!bounds->q_tile_ij_max || max_t <= 1) return 1;
        int ntiles_ij = (bounds->npairs_ij + 15) >> 4;
        int ny = (bounds->npairs_kl + kl - 1) / kl;
        int tx = max_t > ntiles_ij ? (ntiles_ij > 0 ? ntiles_ij : 1) : max_t;
        bool s = (LIJ == LKL) && (bounds->pair_ij_mapping == bounds->pair_kl_mapping);
        while (tx > 1) {
            long long ctas = (long long)((ntiles_ij + tx - 1) / tx) * ny;
            if (s) ctas = (ctas + 1) >> 1;
            if (ctas >= 864) break;
            tx >>= 1;
        }
        return tx < 1 ? 1 : tx;
    };
    constexpr int max_tx = (TILEY == 1) ? 1 : ((TILEY <= 4 || LIJ >= 5) ? 8 : 32);
    int rt_tilex = pick_tx(max_tx);
    int bsize_ij = rt_tilex * N;
    auto blocks = md_j_grid((bounds->npairs_ij + bsize_ij - 1) / bsize_ij, (bounds->npairs_kl + kl - 1) / kl);
    auto threads = make_block(N, N);
    LAUNCH_KERNEL((md_j_unrolled_kernel<LIJ, LKL, TILEY>), blocks, threads, bytes, stream,
                  *envs, *jk, *bounds, q_cond_ij, q_cond_kl, wi, wk, gi, gk, rt_tilex);
    return 1;
}

int md_j_unrolled_sep(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                      float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                      const float *wi = nullptr, const float *wk = nullptr,
                      const double *gi = nullptr, const double *gk = nullptr);

int md_j_unrolled(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                  const float *wi, const float *wk,
                  const double *gi, const double *gk)
{
    if (jk->omega != 0) return 0;
    if (md_j_unrolled_sep(envs, jk, bounds, q_cond_ij, q_cond_kl, stream, wi, wk, gi, gk)) {
        return 1;
    }
#define LAUNCH(I, K, T) case I*11+K: return launch_md_j<I, K, T>(envs, jk, bounds, q_cond_ij, q_cond_kl, stream, wi, wk, gi, gk)
    switch (bounds->lij*11 + bounds->lkl) {
    LAUNCH(0, 0, 30);
    LAUNCH(1, 0, 23);
    LAUNCH(1, 1, 10);
    LAUNCH(2, 0, 16);
    LAUNCH(2, 1, 20);
    LAUNCH(2, 2, 11);
    LAUNCH(3, 0, 30);
    LAUNCH(3, 1, 20);
    LAUNCH(3, 2, 11);
    LAUNCH(3, 3, 4);
    LAUNCH(3, 4, 1);
    LAUNCH(4, 0, 30);
    LAUNCH(4, 1, 18);
    LAUNCH(4, 2, 4);
    LAUNCH(4, 3, 4);
    LAUNCH(4, 4, 1);
    LAUNCH(5, 0, 26);
    LAUNCH(5, 1, 4);
    LAUNCH(6, 0, 4);
    LAUNCH(6, 1, 1);
    default: return 0;
    }
#undef LAUNCH
}
