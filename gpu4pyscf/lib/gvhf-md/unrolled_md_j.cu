#include "gvhf-md/unrolled_md_j.cuh"

// With 65536 registers per SM on A100/H100, 128 per thread leaves room
// for two 256-thread blocks if shared memory permits. Higher orders have
// more live intermediates, so allow the hardware limit of 255 to avoid
// forcing spills just to fit a second block.
template<int LIJ, int LKL, int TILEY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__((LIJ + LKL <= 3) ? 128 : 255) static
#else
__global__ static
#endif
void md_j_unrolled_kernel(RysIntEnvVars envs, MDMatrix jk, MDBoundsInfo bounds,
                          float *q_cond_ij, float *q_cond_kl,
                          const float *wi, const float *wk,
                          const double *gi, const double *gk)
{
    setup_context();
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int KL = TILEY*N;
    int tx = threadIdx_x;
    int ty = threadIdx_y;
    int tid = tx + N*ty;
    int ij0 = blockIdx_x * N;
    int kl_block = blockIdx_y + gridDim_y * blockIdx_z;
    int kl0 = kl_block * KL;
    if (kl0 >= bounds.npairs_kl) return;
    bool same = LIJ == LKL && bounds.pair_ij_mapping == bounds.pair_kl_mapping;
    if (same && ij0 < kl0) return;
    if (!bounds.q_tile_ij_max && q_cond_ij[ij0] + q_cond_kl[kl0] < bounds.cutoff) {
        return;
    }

    // Each warp evaluates the same list of kl batches. Screen before
    // staging the centers so small density updates can skip entire blocks.
    using Mask = std::conditional_t<(TILEY <= WARP_SIZE), lane_mask_t, uint64_t>;
    Mask active = 0;
#pragma unroll
    for (int off = 0; off < TILEY; off += WARP_SIZE) {
        int batch = off + tid % WARP_SIZE;
        int start = kl0 + batch*N;
        bool keep = batch < TILEY && start < bounds.npairs_kl && !(same && ij0 < start);
        if (keep) {
            float qij = bounds.q_tile_ij_max ? bounds.q_tile_ij_max[blockIdx_x] : q_cond_ij[ij0];
            float qkl = bounds.q_tile_kl_max ? bounds.q_tile_kl_max[kl_block*TILEY+batch] : q_cond_kl[start];
            float a = bounds.qd_ij_max[blockIdx_x] + qkl;
            float b = bounds.qd_kl_max[kl_block*TILEY+batch] + qij;
            keep = !(a < bounds.cutoff && b < bounds.cutoff);
            if (keep && wi) {
                const float *ij = wi + blockIdx_x*3;
                const float *kl = wk + (kl_block*TILEY+batch)*3;
                if (ij[0]*kl[1] < 1.f && kl[0]*ij[1] < 1.f) keep = false;
            }
        }
        lane_mask_t mask = __ballot_sync(~lane_mask_t(0), keep);
        active |= (Mask)mask << off;
    }
    if (!active) return;

    // H28: Pack Rq as 6 doubles (3 x double2 -> vectorized LDS.128 loads) per kl pair.
    DYNAMIC_SHARED_PTR(double, Rq);
    double2 *Rq2 = reinterpret_cast<double2 *>(Rq);
    double *Rp = Rq + 6*KL;
    constexpr bool traces = LIJ >= 3 && LIJ <= 4 && LKL >= 2;
    double *tr_i = Rp + 5*N;
    double *tr_k = tr_i + (traces && LIJ == 3 ? 3*N : 0);
    int task_ij = ij0 + tx;
    bool valid_ij = task_ij < bounds.npairs_ij;
    int ij_loc = bounds.pair_ij_loc[0] + (valid_ij ? task_ij : ij0);
    for (int i = tid; i < KL; i += N*N) {
        if (active & (Mask(1) << (i/N))) {
            int idx_kl = kl0 + i;
            double v0, v1, v2, v3, v4;
            if (bounds.pdata_kl) {
                if (idx_kl < bounds.npairs_kl) {
                    v0 = bounds.pdata_kl[(size_t)0 * bounds.npairs_kl + idx_kl];
                    v1 = bounds.pdata_kl[(size_t)1 * bounds.npairs_kl + idx_kl];
                    v2 = bounds.pdata_kl[(size_t)2 * bounds.npairs_kl + idx_kl];
                    v3 = bounds.pdata_kl[(size_t)3 * bounds.npairs_kl + idx_kl];
                    v4 = bounds.pdata_kl[(size_t)4 * bounds.npairs_kl + idx_kl];
                } else {
                    v0 = v1 = v2 = 2e5; v3 = 1.; v4 = 0.;
                }
            } else if (gk) {
                const double *src = gk + idx_kl/16*80 + idx_kl%16;
                v0 = src[0]; v1 = src[16]; v2 = src[32]; v3 = src[48]; v4 = src[64];
            } else {
                double tmp[5];
                cache_pair_data(tmp, 1, envs, bounds.pair_kl_mapping, idx_kl, bounds.npairs_kl);
                v0 = tmp[0]; v1 = tmp[1]; v2 = tmp[2]; v3 = tmp[3]; v4 = tmp[4];
            }
            Rq2[3*i + 0] = make_double2(v0, v1);
            Rq2[3*i + 1] = make_double2(v2, v3);
            Rq2[3*i + 2] = make_double2(v4, 0.);
            if constexpr (traces && LKL == 3) {
                int loc = bounds.pair_kl_loc[0] + (idx_kl < bounds.npairs_kl ? idx_kl : kl0);
                cubic_trace(tr_k+i, jk.dm+loc, KL, bounds.npairs_kl);
            }
        }
    }
    if (ty == 0) {
        if constexpr (traces && LIJ == 3) cubic_trace(tr_i+tx, jk.dm+ij_loc, N, bounds.npairs_ij);
        if (bounds.pdata_ij) {
            if (valid_ij) {
#pragma unroll
                for (int s = 0; s < 5; ++s) Rp[tx + s*N] = bounds.pdata_ij[(size_t)s * bounds.npairs_ij + task_ij];
            } else {
                Rp[tx] = Rp[tx + N] = Rp[tx + 2*N] = 2e5;
                Rp[tx + 3*N] = 1.;
                Rp[tx + 4*N] = 0.;
            }
        } else if (gi) {
            const double *src = gi + task_ij/16*80 + task_ij%16;
#pragma unroll
            for (int s = 0; s < 5; ++s) Rp[tx + s*N] = src[s*16];
        } else {
            cache_pair_data(Rp+tx, N, envs, bounds.pair_ij_mapping, task_ij, bounds.npairs_ij);
        }
        Rp[tx+4*N] *= PI_FAC;
    }
    double vj_ij[nf3(LIJ)] = {};
    // Register-cache dm_ij for LIJ <= 1 (1 or 4 doubles) to keep (2,1) <= 128 regs (2 blocks/SM).
    constexpr bool cache_dij = (LIJ <= 1);
    double dij0[cache_dij ? nf3(LIJ) : 1];
    if constexpr (cache_dij) {
#pragma unroll
        for (int i = 0; i < nf3(LIJ); ++i) dij0[i] = jk.dm[ij_loc + i*bounds.npairs_ij];
    }
    constexpr bool pack_kl = (LKL == 0);
    constexpr int row_width = 4;
    double rows[pack_kl ? row_width : 1] = {};
    int row = 0, dst = -1;
    __syncthreads();
    // H28: Keep Rp in registers across all kl batches for LIJ <= 2.
    constexpr bool reg_rp = (LIJ <= 2);
    double rp0 = 0., rp1 = 0., rp2 = 0., rp3 = 0., rp4 = 0.;
    if constexpr (reg_rp) {
        rp0 = Rp[tx]; rp1 = Rp[tx+N]; rp2 = Rp[tx+2*N]; rp3 = Rp[tx+3*N]; rp4 = Rp[tx+4*N];
    }
    // A second level of unrolling duplicates the entire angular kernel
    // for each surviving batch and can spill the per-thread sums.
#pragma unroll 1
    for (int batch = 0; batch < TILEY && active; ++batch, active >>= 1) {
        if (!(active & 1)) continue;
        int start = kl0 + batch*N;
        int task_kl = start + ty;
        bool valid_kl = task_kl < bounds.npairs_kl;
        int kl_loc = bounds.pair_kl_loc[0] + (valid_kl ? task_kl : kl0);
        int j = batch*N + ty;
        double2 q01 = Rq2[3*j + 0];
        double2 q23 = Rq2[3*j + 1];
        double q4 = Rq2[3*j + 2].x;
        double px = reg_rp ? rp0 : Rp[tx];
        double py = reg_rp ? rp1 : Rp[tx+N];
        double pz = reg_rp ? rp2 : Rp[tx+2*N];
        double pp2 = reg_rp ? rp3 : Rp[tx+3*N];
        double pp3 = reg_rp ? rp4 : Rp[tx+4*N];
        double fac = pp3 * q4;
        if (same) {
            if (task_ij == task_kl) fac *= .5;
            else if (task_ij < task_kl) fac = 0.;
        }
        double x = px - q01.x;
        double y = py - q01.y;
        double z = pz - q23.x;
        double vj_kl[(nf3(LKL)+3)/4*4] = {};
        contract_fp64<LIJ, LKL, KL>(jk, vj_ij, vj_kl, ij_loc, kl_loc,
                pp2, q23.y, x, y, z, fac, tr_i+tx, tr_k+j, bounds,
                cache_dij ? dij0 : nullptr);
        if constexpr (pack_kl) {
            constexpr int components = LKL == 1 ? 4 : 1;
            constexpr int vectors = row_width / components;
#pragma unroll
            for (int k = 0; k < vectors; ++k) {
                if (row == k) {
#pragma unroll
                    for (int v = 0; v < components; ++v)
                        rows[k*components+v] = vj_kl[v];
                }
            }
            if (tx / (N/vectors) == row) {
                int k = tx / (N/row_width) % components;
                dst = valid_kl ? kl_loc + k*bounds.npairs_kl : -1;
            }
            if (++row == vectors || active == 1) {
                reduce_row<row_width>(jk.vj+(dst >= 0 ? dst : 0), rows, row_width, dst >= 0, 0);
                row = 0;
                dst = -1;
            }
        } else {
            reduce_kl<LKL>(jk.vj+kl_loc, vj_kl, valid_kl, bounds.npairs_kl);
        }
    }
    reduce_ij<LIJ>(jk, bounds, Rq, vj_ij, ij0, tx, ty);
}

template<int LIJ, int LKL, int TILEY>
static int launch_md_j(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                       float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                       const float *wi, const float *wk,
                       const double *gi, const double *gk)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int kl = TILEY*N;
    // Six doubles per kl pair (3 x double2 for LDS.128) + five doubles per ij pair.
    constexpr int cache = 6*kl + 5*N;
    // After contraction, reduce_ij reuses the pair cache to transpose
    // one N x N array of doubles per component in the reduction group.
    constexpr int reduction = ij_reduction_width[LIJ]*N*N;
    // Cache the three traces sum_j D_ijj of a cubic source tensor once
    // per pair so all partners can reuse them in polynomial contractions.
    // LIJ + LKL     Extra doubles
    // 3+2, 3+4      3*N       (ij)
    // 3+3           3*(N+kl)  (both)
    // 4+3           3*kl      (kl)
    // other         0
    constexpr int trace_len = LIJ >= 3 && LIJ <= 4 && LKL >= 2
            ? ((LIJ == 3 ? 3*N : 0) + (LKL == 3 ? 3*kl : 0)) : 0;
    // Contraction and reduction share storage, so reserve the larger footprint.
    constexpr int bytes = (cache + trace_len > reduction ? cache + trace_len : reduction) * sizeof(double);
    auto blocks = md_j_grid((bounds->npairs_ij + N-1)/N, (bounds->npairs_kl + kl-1)/kl);
    auto threads = make_block(N, N);
    LAUNCH_KERNEL((md_j_unrolled_kernel<LIJ, LKL, TILEY>), blocks, threads, bytes, stream,
                  *envs, *jk, *bounds, q_cond_ij, q_cond_kl, wi, wk, gi, gk);
    return 1;
}

int md_j_unrolled(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                  const float *wi, const float *wk,
                  const double *gi, const double *gk)
{
#define LAUNCH(I, K, T) case I*11+K: return launch_md_j<I, K, T>(envs, jk, bounds, q_cond_ij, q_cond_kl, stream, wi, wk, gi, gk)
    switch (bounds->lij*11 + bounds->lkl) {
    // LAUNCH(I,K,T) processes one tile of 16 ij pairs of order I against
    // T successive tiles of 16 kl pairs of order K. T is tuned per case.
    // Larger T reuses ij data longer but leaves fewer independent blocks.
    LAUNCH(0, 0, 30);
    LAUNCH(1, 0, 23);
    LAUNCH(1, 1, 10);
    LAUNCH(2, 0, 16);
    LAUNCH(2, 1, 30);
    LAUNCH(2, 2, 14);
    LAUNCH(3, 0, 30);
    LAUNCH(3, 1, 24);
    LAUNCH(3, 2, 11);
    LAUNCH(3, 3, 4);
    LAUNCH(3, 4, 1);
    LAUNCH(4, 0, 36);
    LAUNCH(4, 1, 18);
    LAUNCH(4, 2, 4);
    LAUNCH(4, 3, 4);
    LAUNCH(4, 4, 1);
    LAUNCH(5, 0, 26);
    LAUNCH(5, 1, 4);
    LAUNCH(5, 2, 1);
    LAUNCH(5, 3, 1);
    LAUNCH(5, 4, 1);
    LAUNCH(6, 0, 4);
    LAUNCH(6, 1, 1);
    LAUNCH(6, 2, 1);
    LAUNCH(6, 3, 1);
    default: return 0;
    }
#undef LAUNCH
}
