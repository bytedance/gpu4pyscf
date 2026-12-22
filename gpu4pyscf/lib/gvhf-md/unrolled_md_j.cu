#include "gvhf-md/unrolled_md_j.cuh"

// With 65536 registers per SM on A100/H100, 128 per thread leaves room
// for two 256-thread blocks if shared memory permits. Higher orders have
// more live intermediates, so allow the hardware limit of 255 to avoid
// forcing spills just to fit a second block.
template<int LIJ, int LKL, int TILEY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(LIJ + LKL <= 2 ? 128 : 255) static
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

    DYNAMIC_SHARED_PTR(double, Rq);
    double *Rp = Rq + 5*KL;
    constexpr bool traces = LIJ >= 3 && LIJ <= 4 && LKL >= 2;
    double *tr_i = Rp + 5*N;
    double *tr_k = tr_i + (traces && LIJ == 3 ? 3*N : 0);
    int task_ij = ij0 + tx;
    bool valid_ij = task_ij < bounds.npairs_ij;
    int ij_loc = bounds.pair_ij_loc[0] + (valid_ij ? task_ij : ij0);
    for (int i = tid; i < KL; i += N*N) {
        if (active & (Mask(1) << (i/N))) {
            int idx_kl = kl0 + i;
            if (bounds.pdata_kl) {
                if (idx_kl < bounds.npairs_kl) {
#pragma unroll
                    for (int s = 0; s < 5; ++s) Rq[i + s*KL] = bounds.pdata_kl[(size_t)s * bounds.npairs_kl + idx_kl];
                } else {
                    Rq[i] = Rq[i + KL] = Rq[i + 2*KL] = 2e5;
                    Rq[i + 3*KL] = 1.;
                    Rq[i + 4*KL] = 0.;
                }
            } else if (gk) {
                const double *src = gk + idx_kl/16*80 + idx_kl%16;
#pragma unroll
                for (int s = 0; s < 5; ++s) Rq[i + s*KL] = src[s*16];
            } else {
                cache_pair_data(Rq+i, KL, envs, bounds.pair_kl_mapping, idx_kl, bounds.npairs_kl);
            }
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
    __syncthreads();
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
        double fac = Rp[tx+4*N] * Rq[j+4*KL];
        if (same) {
            if (task_ij == task_kl) fac *= .5;
            else if (task_ij < task_kl) fac = 0.;
        }
        double x = Rp[tx] - Rq[j];
        double y = Rp[tx+N] - Rq[j+KL];
        double z = Rp[tx+2*N] - Rq[j+2*KL];
        double vj_kl[(nf3(LKL)+3)/4*4] = {};
        contract_fp64<LIJ, LKL, KL>(jk, vj_ij, vj_kl, ij_loc, kl_loc,
                Rp[tx+3*N], Rq[j+3*KL], x, y, z, fac, tr_i+tx, tr_k+j, bounds);
        reduce_kl<LKL>(jk.vj+kl_loc, vj_kl, valid_kl, bounds.npairs_kl);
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
    // Five doubles per pair store the product center (x,y,z), 1/p and
    // p^(-3/2), with PI_FAC folded into the last slot on the ij side.
    constexpr int cache = 5*(kl+N);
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
    LAUNCH(3, 0, 46);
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
