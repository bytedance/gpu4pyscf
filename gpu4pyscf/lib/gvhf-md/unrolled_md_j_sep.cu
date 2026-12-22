#include "gvhf-md/md_j_1dm_sep.cuh"

// Zero-spill 1D-Hermite separable FP64 kernels for high-L s,p,d,f pairs:
// covers (5,2..5) and (6,2..6) including (6,4), (5,5), (6,5), (6,6) up to M=12,
// with independent directional Pass 1 (ij->kl) and Pass 2 (kl->ij) tile masks (H31).
template<int LIJ, int LKL, int TILEY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(168) static
#else
__global__ static
#endif
void md_j_sep_f64_kernel(RysIntEnvVars envs, MDMatrix jk, MDBoundsInfo bounds,
                         float *q_cond_ij, float *q_cond_kl,
                         const float *wi, const float *wk,
                         const double *gi, const double *gk, int rt_tilex)
{
    static_assert(TILEY <= 32, "TILEY must fit in 32-bit ballot mask");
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
    double *dkl_sh = shm + 6 * KL;
    double *vj_kl_sh = dkl_sh + nf3(LKL) * KL;
    double *meta_base = vj_kl_sh + nf3(LKL) * VJ_STRIDE;
    uint32_t *sh_kl_mask = reinterpret_cast<uint32_t *>(meta_base);
    uint32_t *sh_vkl_mask = sh_kl_mask + 32;
    uint32_t *sh_vij_mask = sh_vkl_mask + 32;
    uint32_t *sh_ctrl = sh_vij_mask + 32;
    float *sh_q_kl = reinterpret_cast<float *>(meta_base + 50);
    float *sh_qd_kl = sh_q_kl + 32;
    float *sh_wk0 = sh_qd_kl + 32;
    float *sh_wk1 = sh_wk0 + 32;
    double *Rp = meta_base + 120;
    double *scratch = Rp + 5 * N;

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
                    v0 = v1 = v2 = 2e5; v3 = 1.; v4 = 0.;
                }
            } else if (gk) {
                const double *src = gk + idx_kl / 16 * 80 + idx_kl % 16;
                v0 = src[0]; v1 = src[16]; v2 = src[32]; v3 = src[48]; v4 = src[64];
            } else {
                double tmp[5];
                cache_pair_data(tmp, 1, envs, bounds.pair_kl_mapping, idx_kl, bounds.npairs_kl);
                v0 = tmp[0]; v1 = tmp[1]; v2 = tmp[2]; v3 = tmp[3]; v4 = tmp[4];
            }
            Rq2[3 * i + 0] = make_double2(v0, v1);
            Rq2[3 * i + 1] = make_double2(v2, v3);
            Rq2[3 * i + 2] = make_double2(v4, 0.);
            int kl_loc = kl_base + (valid_kl ? idx_kl : kl0);
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) {
                Component b = kl_comp.xyz[k];
                double dk = valid_kl ? jk.dm[kl_loc + k * bounds.npairs_kl] : 0.;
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
            if (bounds.pdata_ij) {
                if (valid_ij) {
#pragma unroll
                    for (int s = 0; s < 5; ++s) Rp[tx + s * N] = bounds.pdata_ij[(size_t)s * bounds.npairs_ij + task_ij];
                } else {
                    Rp[tx] = Rp[tx + N] = Rp[tx + 2 * N] = 2e5;
                    Rp[tx + 3 * N] = 1.;
                    Rp[tx + 4 * N] = 0.;
                }
            } else if (gi) {
                const double *src = gi + task_ij / 16 * 80 + task_ij % 16;
#pragma unroll
                for (int s = 0; s < 5; ++s) Rp[tx + s * N] = src[s * 16];
            } else {
                cache_pair_data(Rp + tx, N, envs, bounds.pair_ij_mapping, task_ij, bounds.npairs_ij);
            }
            Rp[tx + 4 * N] *= PI_FAC;
        }
        double *dij_sh = scratch;
        for (int idx = tid; idx < nf3(LIJ) * N; idx += N * N) {
            int c = idx / N;
            int p = idx % N;
            int p_ij = ij0 + p;
            dij_sh[idx] = (vkl_m_ti != 0u && p_ij < bounds.npairs_ij) ? jk.dm[ij_base + p_ij + c * bounds.npairs_ij] : 0.;
        }
        __syncthreads();

        {
            uint32_t active = vkl_m_ti;
#pragma unroll 1
            for (int batch = 0; batch < TILEY && active; ++batch, active >>= 1) {
                if (!(active & 1u)) continue;
                int task_kl = kl0 + batch * N + ty;
                int j = batch * N + ty;
                double2 q01 = Rq2[3 * j + 0];
                double2 q23 = Rq2[3 * j + 1];
                double q4 = Rq2[3 * j + 2].x;
                double fac = Rp[tx + 4 * N] * q4;
                if (same) {
                    if (task_ij == task_kl) fac *= .5;
                    else if (task_ij < task_kl) fac = 0.;
                }
                double x = Rp[tx] - q01.x;
                double y = Rp[tx + N] - q01.y;
                double z = Rp[tx + 2 * N] - q23.x;
                double f[M + 1];
                md_sep1d::boys_omega0_f64<M>(jk.boys, f, Rp[tx + 3 * N], q23.y, x * x + y * y + z * z, fac);
                if constexpr (LKL == 2) {
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 2, 0, 2,  0, 10>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                } else if constexpr (LKL == 3) {
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 3, 0, 3,  0, 20>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                } else if constexpr (LKL == 4) {
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 4, 0, 0,  0, 15>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 4, 1, 4, 15, 20>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                } else if constexpr (LKL == 5) {
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 5, 0, 0,  0, 21>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 5, 1, 1, 21, 15>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 5, 2, 5, 36, 20>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                } else if constexpr (LKL == 6) {
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 6, 0, 0,  0, 13>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 6, 0, 0, 13, 15>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 6, 1, 1, 28, 21>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 6, 2, 2, 49, 15>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                    md_sep1d::pass1_slice_sep1d_f64<LIJ, 6, 3, 6, 64, 20>(vj_kl_sh, j, VJ_STRIDE, dij_sh + tx, N, f, x, y, z, tx);
                }
            }
        }
        __syncthreads();

        auto run_pass2 = [&](auto tmin_ic, auto tmax_ic, auto istart_ic, auto ilen_ic) {
            constexpr int T_MIN_S = decltype(tmin_ic)::value;
            constexpr int T_MAX_S = decltype(tmax_ic)::value;
            constexpr int I_START_S = decltype(istart_ic)::value;
            constexpr int I_LEN_S = decltype(ilen_ic)::value;
            double vij[I_LEN_S] = {};
            uint32_t active = vij_m_ti;
#pragma unroll 1
            for (int batch = 0; batch < TILEY && active; ++batch, active >>= 1) {
                if (!(active & 1u)) continue;
                int task_kl = kl0 + batch * N + ty;
                int j = batch * N + ty;
                double2 q01 = Rq2[3 * j + 0];
                double2 q23 = Rq2[3 * j + 1];
                double q4 = Rq2[3 * j + 2].x;
                double fac = Rp[tx + 4 * N] * q4;
                if (same) {
                    if (task_ij == task_kl) fac *= .5;
                    else if (task_ij < task_kl) fac = 0.;
                }
                double x = Rp[tx] - q01.x;
                double y = Rp[tx + N] - q01.y;
                double z = Rp[tx + 2 * N] - q23.x;
                double f[M + 1];
                md_sep1d::boys_omega0_f64<M>(jk.boys, f, Rp[tx + 3 * N], q23.y, x * x + y * y + z * z, fac);
                md_sep1d::pass2_slice_sep1d_f64<LIJ, LKL, T_MIN_S, T_MAX_S, I_START_S, I_LEN_S>(
                    vij, dkl_sh + j, KL, f, x, y, z);
            }
            md_sep1d::flush_vij_slice_f64<I_LEN_S>(jk, bounds, scratch, vij, ij0, I_START_S, tx, ty, vij_m_ti != 0u);
        };

        if constexpr (LIJ == 5) {
            run_pass2(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::integral_constant<int,  0>{}, std::integral_constant<int, 21>{});
            run_pass2(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 21>{}, std::integral_constant<int, 15>{});
            run_pass2(std::integral_constant<int, 2>{}, std::integral_constant<int, 5>{}, std::integral_constant<int, 36>{}, std::integral_constant<int, 20>{});
        } else if constexpr (LIJ == 6) {
            run_pass2(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::integral_constant<int,  0>{}, std::integral_constant<int, 13>{});
            run_pass2(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 13>{}, std::integral_constant<int, 15>{});
            run_pass2(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 28>{}, std::integral_constant<int, 21>{});
            run_pass2(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 49>{}, std::integral_constant<int, 15>{});
            run_pass2(std::integral_constant<int, 3>{}, std::integral_constant<int, 6>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 20>{});
        }
        __syncthreads();
    }

    for (int j = tid; j < KL; j += N * N) {
        if ((union_vkl & (1u << (j / N))) && (kl0 + j < bounds.npairs_kl)) {
            int kl_loc = kl_base + kl0 + j;
#pragma unroll
            for (int c = 0; c < nf3(LKL); ++c) {
                double val = vj_kl_sh[c * VJ_STRIDE + j];
                if (val != 0.) {
                    atomicAdd(jk.vj + kl_loc + c * bounds.npairs_kl, val);
                }
            }
        }
    }
}

template<int LIJ, int LKL, int TILEY>
static int launch_md_j_sep(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                           float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                           const float *wi, const float *wk,
                           const double *gi, const double *gk)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int kl = TILEY * N;
    constexpr int vj_stride = kl + 1;
    constexpr int persist = 6 * kl + nf3(LKL) * kl + nf3(LKL) * vj_stride + 120 + 5 * N;
    constexpr int scratch = (nf3(LIJ) * N > 4 * N * N) ? (nf3(LIJ) * N) : (4 * N * N);
    constexpr int bytes = (persist + scratch) * sizeof(double);
    static_assert(bytes <= 48 * 1024, "FP64 sep kernel exceeds 48KB default shared memory");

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
                  *envs, *jk, *bounds, q_cond_ij, q_cond_kl, wi, wk, gi, gk, rt_tilex);
    return 1;
}

int md_j_unrolled_sep(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                      float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                      const float *wi, const float *wk,
                      const double *gi, const double *gk)
{
    if (jk->omega != 0) return 0;
#define LAUNCH_SEP(I, K, T) case I*11+K: return launch_md_j_sep<I, K, T>(envs, jk, bounds, q_cond_ij, q_cond_kl, stream, wi, wk, gi, gk)
    switch (bounds->lij * 11 + bounds->lkl) {
    LAUNCH_SEP(5, 2, 4);
    LAUNCH_SEP(5, 3, 4);
    LAUNCH_SEP(5, 4, 2);
    LAUNCH_SEP(5, 5, 2);
    LAUNCH_SEP(6, 2, 4);
    LAUNCH_SEP(6, 3, 4);
    LAUNCH_SEP(6, 4, 2);
    LAUNCH_SEP(6, 5, 2);
    LAUNCH_SEP(6, 6, 1);
    default: return 0;
    }
#undef LAUNCH_SEP
}
