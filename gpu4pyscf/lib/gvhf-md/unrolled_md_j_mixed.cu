#include <algorithm>
#include "gvhf-md/boys_mixed.cuh"

// Plain FP32 needs scaling only for orders 7-9. Leave two more bits
// of exponent range at order 9 to avoid overflow.
__host__ __device__ static constexpr int fp32_boys_shift(int order)
{
    if (order == 9) return 22;
    if (order >= 7) return 24;
    return 0;
}

template<int M>
__device__ static inline void boys_fp32(const BoysTaylor &table, float *f, float p2, float q2,
                                        float rr, float fac)
{
    float st = rsqrtf(fmaxf(p2 + q2, rr*(1.f/float(MD_J_BOYS_T_CAP))));
    float theta = st*st;
    float t = rr*theta;
    // The shared Boys table trades 32 intervals per unit instead of 16
    // for one fewer FP64 Horner step (degree six instead of seven).
    // Expanding at the midpoint i/32 + 1/64 limits |h| to 1/64, keeping
    // degree-six relative truncation below 4.7e-17. On the same grid,
    // cubic truncation here is below 2.6e-9, well under FP32 roundoff.
    int i = (int)(32*t);
    float h = (i*0.03125f + 0.015625f) - t;
    auto c = table.low[i];
    float v = c.f + h*(c.df + h*(c.ddf + h*table.tail[i].c[0]));
    float e = c.e * (1.f + h*(1.f + h*(.5f + h*(1.f/6.f))));
    f[M] = v;
#pragma unroll
    for (int n = M-1; n >= 0; --n) {
        v = (t*v + e) * (1.f / (n + .5f));
        f[n] = v;
    }
    // At orders seven through nine the far tail can be subnormal.
    // Keep the small values scaled until the local sum is complete.
    constexpr float scale = float(1U << fp32_boys_shift(M));
    fac *= st * scale;
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        f[n] *= fac;
        if (n < M && n < 8) fac *= -2.f * theta;
    }
    // At maximum theta the ninth power can overflow by itself.
    // Form it after including F_9(t), which is at most 1/19.
    if (M == 9) f[M] *= -2.f * theta;
}

template<int LIJ, int LKL>
__device__ static inline double widen_contraction(ffloat sum)
{
    constexpr int M = LIJ + LKL;
    constexpr int shift = ffloat_boys_shift(M);
    // For direct Hermite contractions with at least ten components on
    // both sides (5+2 and 5+3), widening each word separately was faster.
    // Polynomial contractions and shorter dots use the bitwise conversion.
    if constexpr (!use_polynomial<LIJ, LKL> && LIJ >= 2 && LKL >= 2)
        return widen_float<shift>(sum.hi) + widen_float<shift>(sum.lo);
    return widen_pair<shift>(sum);
}

// The first bra pair supplies a common origin for the entire CTA.
// Preserve the small displacement of nearly coincident products by
// packing both words of each coordinate into one shared-memory slot.
__device__ static inline void stage_single(double *r, int stride, const double *data,
                                          int i, const double *origin, double scale)
{
    const double *src = data + i/16*80 + i%16;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        ffloat x = double_to_ffloat_fast(src[d*16] - origin[d*16]);
        r[d*stride] = __hiloint2double(__float_as_int(x.hi), __float_as_int(x.lo));
    }
    float p2 = double_to_ffloat_fast(src[3*16]).hi;
    float p3 = double_to_ffloat_fast(src[4*16] * scale).hi;
    r[3*stride] = __hiloint2double(__float_as_int(p2), __float_as_int(p3));
}

__device__ static inline float center_difference(double p, double q)
{
    float hi = __int_as_float(__double2hiint(p)) - __int_as_float(__double2hiint(q));
    float lo = __int_as_float(__double2loint(p)) - __int_as_float(__double2loint(q));
    return hi + lo;
}

// The precision pass already visits each pair once. Reuse its
// center and inverse powers in every active block of the mixed kernel.
__device__ static inline void stage_pair(double *out, int stride, int i, const double *data)
{
    const double *src = data + i/16*80 + i%16;
#pragma unroll
    for (int j = 0; j < 5; ++j) out[j*stride] = src[j*16];
}

__device__ static inline void stage_powers(double *r, int stride)
{
    ffloat u = double_to_ffloat_fast(r[3*stride]);
    ffloat v = double_to_ffloat_fast(r[4*stride]);
    r[5*stride] = __hiloint2double(__float_as_int(u.hi), __float_as_int(v.hi));
    r[6*stride] = __hiloint2double(__float_as_int(u.lo), __float_as_int(v.lo));
}

__device__ static inline void get_powers(double *r, int stride, ffloat &u, ffloat &v)
{
    double a = r[5*stride], b = r[6*stride];
    u = {__int_as_float(__double2hiint(a)), __int_as_float(__double2hiint(b))};
    v = {__int_as_float(__double2loint(a)), __int_as_float(__double2loint(b))};
}

// The ffloat error model covers pair orders through 5 and total
// order through 8. Among the unrolled cases, only LIJ can exceed 5.
// Eligible batches still need to pass the precision test in both directions.
//
// LIJ   Eligible LKL   Excluded LKL   Reason for exclusion
// ----  -------------  -------------  --------------------
// 0-4   all launched   none
// 5     0-3            4              total order 9
// 6     none           0-3            ij pair order 6
template<int LIJ, int LKL>
static constexpr bool supports_ffloat = LIJ <= 5 && LIJ+LKL <= 8;

// Shared memory per shell pair in the FP32_ONLY=false launch (8 bytes per slot).
// ffloat batches reuse the FP64 center. Cache the split inverse powers once
// per pair so each quartet can reuse them without repeating the conversion.
//
// Slots 0-4 hold the product center (x, y, z), 1/p and scale * p^(-3/2).
//
// supports_ffloat        Slot 5                   Slot 6                  Total slots
// --------------------   -----------------------  ----------------------  -----------
// false                  not allocated            not allocated                5
// true                   high FP32 words of 3, 4  low FP32 words of 3, 4       7
template<int LIJ, int LKL>
static constexpr int fp64_pair_slots = supports_ffloat<LIJ, LKL> ? 7 : 5;

// Register limits per thread. A cap of 128 leaves room for two 256-thread
// blocks per SM on A100/H100. Plain FP32 reaches that limit later because
// its intermediates are narrower. Allow up to 255 to reduce spilling.
//
// LIJ+LKL   FP32_ONLY=false   FP32_ONLY=true
// -------   ---------------   --------------
// 0-2             128              128
// 3-4             255              128
// 5-9             255              255
__host__ __device__ static constexpr int register_limit(int order, bool fp32_only)
{
    if (order <= 2) return 128;
    if (fp32_only && order <= 4) return 128;
    return 255;
}

template<int LIJ, int LKL, int TILEY, bool FP32_ONLY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(register_limit(LIJ + LKL, FP32_ONLY)) static
#else
__global__ static
#endif
void md_j_mixed_unrolled_kernel(MDMatrix jk, MDBoundsInfo bounds,
                          float *q_cond_ij, float *q_cond_kl,
                          const float *dm32, const float *wi, const float *wk,
                          const double *gi, const double *gk)
{
    setup_context();
    constexpr int M = LIJ + LKL;
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int KL = TILEY*N;
    constexpr HermiteComponents<LIJ> ij;
    constexpr HermiteComponents<LKL> kl;
    int tx = threadIdx_x;
    int ty = threadIdx_y;
    int tid = tx + N*ty;
    int ij0 = blockIdx_x * N;
    int kl_block = blockIdx_y + gridDim_y * blockIdx_z;
    int kl0 = kl_block * KL;
    if (kl0 >= bounds.npairs_kl) return;
    bool same = LIJ == LKL && bounds.pair_ij_mapping == bounds.pair_kl_mapping;
    if (q_cond_ij[ij0] + q_cond_kl[kl0] < bounds.cutoff || (same && ij0 < kl0)) {
        return;
    }

    // Each warp evaluates the same list of kl batches. Screen before
    // staging the centers so small density updates can skip entire blocks.
    constexpr bool enable_ffloat = !FP32_ONLY && supports_ffloat<LIJ, LKL>;
    using Mask = std::conditional_t<(TILEY <= WARP_SIZE), lane_mask_t, uint64_t>;
    // Each bit represents one kl batch. The two launches partition the
    // surviving batches so each is contracted once, in both directions.
    //
    // active   FP32_ONLY   ffloat_mask        Action for this batch
    // ------   ---------   ----------------   ---------------------
    // 0        either      any                Skip in this launch
    // 1        true        any                Plain FP32
    // 1        false       1                  ffloat
    // 1        false       0                  FP64
    Mask active = 0, ffloat_mask = 0;
#pragma unroll
    for (int off = 0; off < TILEY; off += WARP_SIZE) {
        int batch = off + tid % WARP_SIZE;
        int start = kl0 + batch*N;
        bool keep = batch < TILEY && start < bounds.npairs_kl && !(same && ij0 < start);
        bool use_fp32 = false, use_ffloat = false;
        if (keep) {
            float a = bounds.qd_ij_max[blockIdx_x] + q_cond_kl[start];
            float b = bounds.qd_kl_max[kl_block*TILEY+batch] + q_cond_ij[ij0];
            keep = !(a < bounds.cutoff && b < bounds.cutoff);
            // Each product tests the cumulative roundoff in one J block
            // relative to its tolerance. The same precision must suit both.
            const float *ij = wi + blockIdx_x*3;
            const float *kl = wk + (kl_block*TILEY+batch)*3;
            use_fp32 = ij[0]*kl[1] < 1.f && kl[0]*ij[1] < 1.f;
            if constexpr (enable_ffloat) {
                use_ffloat = ij[0]*kl[2] < 1.f && kl[0]*ij[2] < 1.f;
            }
        }
        if (enable_ffloat)
            ffloat_mask |= (Mask)__ballot_sync(~lane_mask_t(0), use_ffloat) << off;
        keep &= (FP32_ONLY == use_fp32);
        lane_mask_t mask = __ballot_sync(~lane_mask_t(0), keep);
        active |= (Mask)mask << off;
    }
    if (!active) return;

    // The per-pair strides must match the shared memory in launch_md_j.
    DYNAMIC_SHARED_PTR(double, Rq);
    constexpr int slots = FP32_ONLY ? 4 : fp64_pair_slots<LIJ, LKL>;
    double *Rp = Rq + slots*KL;
    // The FP64 cubic source needs its Laplacian on every reuse of the
    // same pair. Only populate these slots when an FP64 batch survives.
    constexpr bool traces = !FP32_ONLY && use_polynomial<LIJ, LKL>;
    double *tr_i = Rp + slots*N;
    double *tr_k = tr_i;
    if constexpr (traces && LIJ == 3) tr_k += 3*N;
    int task_ij = ij0 + tx;
    bool valid_ij = task_ij < bounds.npairs_ij;
    int ij_loc = bounds.pair_ij_loc[0] + (valid_ij ? task_ij : ij0);
    for (int i = tid; i < KL; i += N*N) {
        if (active & (Mask(1) << (i/N))) {
            if constexpr (FP32_ONLY) {
                stage_single(Rq+i, KL, gk, kl0+i, gi+ij0*5, 1.);
            } else {
                stage_pair(Rq+i, KL, kl0+i, gk);
                if (enable_ffloat) stage_powers(Rq+i, KL);
            }
            if constexpr (traces && LKL == 3) {
                if (!(ffloat_mask & (Mask(1) << (i/N)))) {
                    int loc = bounds.pair_kl_loc[0] + (kl0+i < bounds.npairs_kl ? kl0+i : kl0);
                    cubic_trace(tr_k+i, jk.dm+loc, KL, bounds.npairs_kl);
                }
            }
        }
    }
    if (ty == 0) {
        if constexpr (traces && LIJ == 3) {
            if (active & ~ffloat_mask) cubic_trace(tr_i+tx, jk.dm+ij_loc, N, bounds.npairs_ij);
        }
        if constexpr (FP32_ONLY) {
            stage_single(Rp+tx, N, gi, task_ij, gi+ij0*5, PI_FAC);
        } else {
            stage_pair(Rp+tx, N, task_ij, gi);
            Rp[tx+4*N] *= PI_FAC;
            if (enable_ffloat) stage_powers(Rp+tx, N);
        }
    }
    const ffloat *dens = reinterpret_cast<const ffloat *>(dm32);
    // Keep the ij density across kl batches for up to 10 FP32 coefficients
    // (order 2). Larger arrays increase register pressure.
    constexpr bool reuse = FP32_ONLY && LIJ <= 2;
    float dij0[reuse ? nf3(LIJ) : 1];
    if constexpr (reuse) {
#pragma unroll
        for (int i = 0; i < nf3(LIJ); ++i)
            dij0[i] = dens[ij_loc+i*bounds.npairs_ij].hi;
    }
    double vj_ij[nf3(LIJ)] = {};
    // Pack short kl vectors across batches to keep more shuffle lanes busy.
    // Each lane retains the output address for the component it owns.
    //
    // LKL   When to pack          Components x batches   row_width
    // ---   -------------------   ---------------------   ---------
    // 0     Both launches                1 x 4                4
    // 1     FP32_ONLY or LIJ<=2          4 x 2                8
    // All other cases go directly to reduce_kl, one batch at a time.
    constexpr int row_width = LKL == 1 ? 8 : 4;
    double rows[row_width] = {};
    int row = 0, dst = -1;
    __syncthreads();
    // A second level of unrolling duplicates the entire angular kernel
    // for each surviving batch and can spill the per-thread sums.
#pragma unroll 1
    for (int batch = 0; batch < TILEY && active; ++batch, active >>= 1, ffloat_mask >>= 1) {
        if (!(active & 1)) continue;
        int start = kl0 + batch*N;
        int task_kl = start + ty;
        bool valid_kl = task_kl < bounds.npairs_kl;
        int kl_loc = bounds.pair_kl_loc[0] + (valid_kl ? task_kl : kl0);
        int j = batch*N + ty;
        // When both sides use the same pair list, each quartet updates
        // both outputs. Apply the same symmetry factor in all precisions.
        //
        // Pair indices       Factor   Reason
        // ----------------   ------   ---------------------------------
        // task_ij < task_kl     0     Handled by the transposed quartet
        // task_ij = task_kl    1/2    Both updates reach the same pair
        // task_ij > task_kl     1     Keep both updates
        double fac = 0.;
        float fp32_fac = 0.f;
        if constexpr (FP32_ONLY) {
            fp32_fac = __int_as_float(__double2loint(Rp[tx+3*N])) *
                       __int_as_float(__double2loint(Rq[j+3*KL]));
            if (same && task_ij <= task_kl) fp32_fac *= task_ij < task_kl ? 0.f : .5f;
        } else if (!enable_ffloat || !(ffloat_mask & 1)) {
            fac = Rp[tx+4*N] * Rq[j+4*KL];
            if (same) {
                if (task_ij == task_kl) fac *= .5;
                else if (task_ij < task_kl) fac = 0.;
            }
        }
        double x = Rp[tx] - Rq[j];
        double y = Rp[tx+N] - Rq[j+KL];
        double z = Rp[tx+2*N] - Rq[j+2*KL];
        double vj_kl[(nf3(LKL)+3)/4*4] = {};
        // For short dots, forming the source polynomial can cost more than
        // it saves. The crossover depends on the arithmetic used for the dot.
        // Hermite forms R first. Polynomial contracts the source density first.
        //
        // LIJ    LKL    Plain FP32   ffloat        FP64
        // ----   ----   ----------   -----------   ----------
        // 1-2    1      Hermite      Hermite       Polynomial
        // 2      2      Hermite      Polynomial    Polynomial
        // 3-4    2-4    Polynomial   Polynomial    Polynomial
        // All other     Hermite      Hermite       Hermite
        // The ffloat column applies only where supports_ffloat is true.
        constexpr bool polynomial = use_polynomial<LIJ, LKL>;
        if constexpr (FP32_ONLY) {
            float xx = center_difference(Rp[tx], Rq[j]);
            float yy = center_difference(Rp[tx+N], Rq[j+KL]);
            float zz = center_difference(Rp[tx+2*N], Rq[j+2*KL]);
            float ff[M+1];
            float p2 = __int_as_float(__double2hiint(Rp[tx+3*N]));
            float q2 = __int_as_float(__double2hiint(Rq[j+3*KL]));
            boys_fp32<M>(jk.boys[M], ff, p2, q2, xx*xx+yy*yy+zz*zz, fp32_fac);
            float vij[nf3(LIJ)] = {}, vkl[nf3(LKL)] = {};
            if constexpr (polynomial && LIJ >= 3 && LKL >= 2) {
                float dij[nf3(LIJ)], dkl[nf3(LKL)];
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) dij[i] = dens[ij_loc+i*bounds.npairs_ij].hi;
#pragma unroll
                for (int k = 0; k < nf3(LKL); ++k) dkl[k] = dens[kl_loc+k*bounds.npairs_kl].hi;
                contract_polynomial<LKL, LIJ>(vij, dkl, ff, -xx, -yy, -zz);
                contract_polynomial<LIJ, LKL>(vkl, dij, ff, xx, yy, zz);
            } else {
                float rf[nf3(M)];
                hermite_R<M>(rf, ff, xx, yy, zz);
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) {
                    Component a = ij.xyz[i];
#pragma unroll
                    for (int k = 0; k < nf3(LKL); ++k) {
                        Component b = kl.xyz[k];
                        float s = rf[addr<M>(a.x+b.x, a.y+b.y, a.z+b.z)];
                        if ((b.x + b.y + b.z) & 1) s = -s;
                        vkl[k] += s * (reuse ? dij0[i] : dens[ij_loc+i*bounds.npairs_ij].hi);
                        vij[i] += s * dens[kl_loc+k*bounds.npairs_kl].hi;
                    }
                }
            }
            constexpr int shift = fp32_boys_shift(M);
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) vj_ij[i] += widen_float<shift>(vij[i]);
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) vj_kl[k] = widen_float<shift>(vkl[k]);
        } else if (enable_ffloat && (ffloat_mask & 1)) {
            ffloat fs[M+1];
            ffloat xx = double_to_ffloat_fast(x), yy = double_to_ffloat_fast(y), zz = double_to_ffloat_fast(z);
            ffloat a, b, p, q;
            get_powers(Rp+tx, N, a, p);
            get_powers(Rq+j, KL, b, q);
            ffloat scale = ffloat_mul_normalized(p, q);
            float weight = ffloat_boys_scale<M>;
            if (same && task_ij <= task_kl) weight *= task_ij < task_kl ? 0.f : .5f;
            scale = {scale.hi*weight, scale.lo*weight};
            boys_ffloat<M>(jk.boys[M], fs, ffloat_add(a, b), ffloat_norm2(xx,yy,zz), scale);
            ffloat vij[nf3(LIJ)] = {}, vkl[nf3(LKL)] = {};
            ffloat dij[nf3(LIJ)], dkl[nf3(LKL)];
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) dij[i] = dens[ij_loc+i*bounds.npairs_ij];
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) dkl[k] = dens[kl_loc+k*bounds.npairs_kl];
            // With a linear kl pair, each ij output needs only four terms.
            // Polynomial setup cost outweighed the savings for 3+1 and 4+1.
            if constexpr (polynomial && LKL >= 2) {
                contract_polynomial<LKL, LIJ>(vij, dkl, fs, -xx, -yy, -zz);
                contract_polynomial<LIJ, LKL>(vkl, dij, fs, xx, yy, zz);
            } else {
                ffloat rs[nf3(M)];
                hermite_R<M>(rs, fs, xx, yy, zz);
                contract_hermite<LIJ, LKL>(vij, vkl, rs, dij, dkl);
            }
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) vj_ij[i] += widen_contraction<LIJ, LKL>(vij[i]);
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) vj_kl[k] = widen_contraction<LIJ, LKL>(vkl[k]);
        } else {
            contract_fp64<LIJ, LKL, KL>(jk, vj_ij, vj_kl, ij_loc, kl_loc,
                    Rp[tx+3*N], Rq[j+3*KL], x, y, z, fac, tr_i+tx, tr_k+j, bounds);
        }
        // Buffering eight doubles for LKL=1 competes with the larger
        // ffloat/FP64 ij accumulators above order 2. Reduce those batches
        // individually, as we do for longer kl vectors.
        if (LKL == 0 || (LKL == 1 && (FP32_ONLY || LIJ <= 2))) {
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
            // active shifts right after each batch. A mask of 1 means
            // this is the last live batch, so flush even a partial row.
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

// Reuse ij data across many cheap low-order batches and distribute
// expensive high-order batches over more blocks. Each batch has 16 kl pairs.
//
// LIJ+LKL   Batches per block   Max kl pairs per block
// -------   -----------------   ----------------------
// 0-3              32                    512
// 4-5              16                    256
// 6-7               8                    128
// 8-9               4                     64
static constexpr int fp32_kl_batches(int order)
{
    if (order <= 3) return 32;
    if (order <= 5) return 16;
    if (order <= 7) return 8;
    return 4;
}

// Both launches screen the same N x N batches of shell pairs. Each surviving
// batch belongs to exactly one launch. Separating plain FP32 lets it use
// fewer registers and a different number of kl batches per block.
template<int LIJ, int LKL, int TILEY>
static int launch_md_j(MDMatrix *jk, MDBoundsInfo *bounds,
                       float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                       const float *dm32, const float *wi, const float *wk,
                       const double *gi, const double *gk)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int kl = TILEY*N;
    // First launch (FP32_ONLY=false). Each pair has five FP64 slots.
    // ffloat reuses the center and caches the split inverse powers.
    // P is the Gaussian product center, p the sum of the two exponents.
    // In both launches, scale is PI_FAC for ij and 1 for kl.
    //
    // Slot   Contents per pair                       Required by
    // ----   -------------------------------------   -----------
    // 0-2    P.x, P.y, P.z                           Both paths
    // 3      1/p                                     FP64
    // 4      scale * p^(-3/2)                        FP64
    // 5      High FP32 words of slots 3 and 4        ffloat
    // 6      Low FP32 words of slots 3 and 4         ffloat
    constexpr int cache = fp64_pair_slots<LIJ, LKL>*(kl+N);
    // FP64 polynomial contraction reuses the three components of sum_j D_ijj
    // across quartets. Reserve three extra doubles per cubic pair.
    // LIJ + LKL     ij side     kl side
    // ---------     -------     -------
    // 3+2, 3+4      3*N         0
    // 3+3           3*N         3*kl
    // 4+3           0           3*kl
    // Other         0           0
    constexpr int ij_trace = use_polynomial<LIJ, LKL> && LIJ == 3 ? 3*N : 0;
    constexpr int kl_trace = use_polynomial<LIJ, LKL> && LKL == 3 ? 3*kl : 0;

    // bytes is the dynamic shared memory per block. During contraction the
    // pair cache and both traces coexist. Once all threads finish using them,
    // reduce_ij reuses the same memory to transpose one N x N array per
    // component. Allocate the larger workspace, converting doubles to bytes.
    constexpr int reduction = ij_reduction_width[LIJ]*N*N;
    constexpr int bytes = std::max(cache + ij_trace + kl_trace, reduction) * sizeof(double);
    auto blocks = md_j_grid((bounds->npairs_ij + N-1)/N, (bounds->npairs_kl + kl-1)/kl);
    auto threads = make_block(N, N);
    LAUNCH_KERNEL((md_j_mixed_unrolled_kernel<LIJ, LKL, TILEY, false>), blocks, threads, bytes, stream,
                  *jk, *bounds, q_cond_ij, q_cond_kl, dm32, wi, wk, gi, gk);

    // Second launch (FP32_ONLY=true) uses its own tuned kl batch count.
    constexpr int tile = fp32_kl_batches(LIJ + LKL);
    constexpr int width = tile*N;
    blocks = md_j_grid((bounds->npairs_ij + N-1)/N, (bounds->npairs_kl + width-1)/width);
    // stage_single stores coordinates relative to the first ij center.
    // Keeping both words preserves small differences between centers.
    //
    // Slot   Upper FP32 word        Lower FP32 word
    // ----   --------------------   --------------------
    // 0      Relative P.x, high     Relative P.x, low
    // 1      Relative P.y, high     Relative P.y, low
    // 2      Relative P.z, high     Relative P.z, low
    // 3      1/p                    scale * p^(-3/2)
    // The FP32 launch reuses the packed cache for the same reduction.
    constexpr int packed = 4*(width+N);
    constexpr int short_bytes = std::max(packed, reduction) * sizeof(double);
    LAUNCH_KERNEL((md_j_mixed_unrolled_kernel<LIJ, LKL, tile, true>), blocks, threads, short_bytes, stream,
                  *jk, *bounds, q_cond_ij, q_cond_kl, dm32, wi, wk, gi, gk);
    return 1;
}

int md_j_mixed_unrolled(MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                  const float *dm32, const float *wi, const float *wk,
                  const double *gi, const double *gk)
{
    // A stride of 11 gives each supported (LIJ,LKL) a unique switch key.
    // T is the tuned kl batch count for the ffloat/FP64 launch only.
    // Unlisted orders fall back to the general kernel in MD_build_j_mixed.
#define LAUNCH(I, K, T) case I*11+K: return launch_md_j<I, K, T>(jk, bounds, q_cond_ij, q_cond_kl, stream, dm32, wi, wk, gi, gk)
    switch (bounds->lij*11 + bounds->lkl) {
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

// tile_bounds stores q_cond, FP32 qd and ffloat qd for each tile.
// Bound one direction of a tile by max(target) * sum(source).
// inv_sqrt_2p scales a derivative and pair_scale splits the prefactor between pairs.
// These bounds include the absolute Hermite terms up to combined order 9.
__global__ static
void md_j_pair_norm(double *tile_bounds, RysIntEnvVars envs, int *pair_mapping,
                    const int *pair_loc, const double *dm_xyz, const double *scaled_ao_norm,
                    const MDPairGroup *pair_groups, ffloat *dm_ffloat, double *pair_data)
{
    setup_context();
    const MDPairGroup &group = pair_groups[blockIdx_y];
    int npairs = group.count, li = group.li, lj = group.lj;
    int pair_idx = global_x;
    if (pair_idx >= ((npairs+15) & ~15) || li+lj > 6) return;
    pair_mapping += group.pair0;
    pair_loc += group.pair0;
    tile_bounds += group.tile0*3;
    pair_data += group.tile0*80;
    cache_pair_data(pair_data + pair_idx/16*80 + pair_idx%16, 16,
                    envs, pair_mapping, pair_idx, npairs);
    double q_cond = 0., qd = 0.;
    if (pair_idx < npairs) {
        int shell_pair = pair_mapping[pair_idx];
        int ish = shell_pair / envs.nbas, jsh = shell_pair % envs.nbas;
        const int *bas_i = envs.bas + ish*BAS_SLOTS;
        const int *bas_j = envs.bas + jsh*BAS_SLOTS;
        const double *env = envs.env;
        double ai = env[bas_i[PTR_EXP]], aj = env[bas_j[PTR_EXP]], p = ai + aj;
        double max_dist = 0., dist2 = 0.;
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            double delta = env[bas_i[PTR_BAS_COORD]+axis] - env[bas_j[PTR_BAS_COORD]+axis];
            dist2 += delta*delta;
            max_dist = fmax(max_dist, fabs(delta));
        }
        // Precision selection needs the magnitudes of the Hermite terms
        // before cancellation. A small final AO integral can still contain
        // large terms whose rounding errors survive the cancellation.
        // g[i] and g[j] split the bound on a Coulomb derivative of order
        // i+j between the two shell pairs. This lets us compute q_cond for
        // the target and density-weighted qd for the source independently,
        // then test their product before evaluating the quartet.
        //
        // After scaling a derivative by sqrt(2p), the residual factor
        // includes (q/(p+q))^(i/2+1/4) (p/(p+q))^(j/2+1/4) sqrt(2).
        // Maximize over p/q. For n=i+j, r=n-2k also maximize over x>=0:
        // integral_0^1 t^n exp(-(xt)^2/2) sum_k n!(xt)^r/(r!2^k k!) dt.
        // g[i]*g[j] bounds the product of both maxima for i,j <= 6 and i+j <= 9.
        constexpr double g1 = .445, g2 = .582, g3 = 1.10, g4 = 2.57;
        constexpr double g5 = 7., g6 = 20.;
        double pair_scale = sqrt(PI_FAC / sqrt(2.)) * rsqrt(sqrt(p)) / p;
        double inv_sqrt_2p = rsqrt(2.*p);
        // Maximum Cartesian offsets of the Gaussian product center P from i and j.
        double max_pi = aj/p*max_dist, max_pj = ai/p*max_dist;
        double coeff = fabs(env[bas_i[PTR_COEFF]] * env[bas_j[PTR_COEFF]]);
        q_cond = pair_scale * coeff * exp(-ai*aj/p * dist2);
        if (ish == jsh) q_cond *= .5;
        // Expand (max_pi + inv_sqrt_2p*t)^li (max_pj + inv_sqrt_2p*t)^lj.
        // Each power of t contributes a derivative or pairs with another
        // power in the same term.
        double poly[7] = {1.};
#pragma unroll
        for (int power = 0; power < 6; ++power) {
            if (power < li+lj) {
                double shift = power < li ? max_pi : max_pj;
#pragma unroll
                for (int degree = power+1; degree > 0; --degree)
                    poly[degree] = poly[degree]*shift + poly[degree-1]*inv_sqrt_2p;
                poly[0] *= shift;
            }
        }
        q_cond *= poly[0] + poly[1]*g1 + poly[2]*(1.+g2) + poly[3]*(3.*g1+g3)
                + poly[4]*(3.+6.*g2+g4) + poly[5]*(15.*g1+10.*g3+g5)
                + poly[6]*(15.+45.*g2+15.*g4+g6);
        // The transformed source already includes the E coefficients.
        double deriv_bound[7] = {1., g1/inv_sqrt_2p, 2.*g2*p, 2.*g3*p/inv_sqrt_2p,
                                 4.*g4*p*p, 4.*g5*p*p/inv_sqrt_2p, 8.*g6*p*p*p};
        int dm_offset = pair_loc[0]+pair_idx;
        for (int tx = 0; tx <= li+lj; ++tx)
        for (int txy = tx; txy <= li+lj; ++txy)
        for (int order = txy; order <= li+lj; ++order) {
            double dm_coeff = dm_xyz[dm_offset];
            dm_ffloat[dm_offset] = double_to_ffloat(dm_coeff);
            dm_offset += npairs;
            qd += fabs(dm_coeff) * deriv_bound[order];
        }
        qd *= pair_scale;
        // Bound the dynamic range of every unscaled FP32 intermediate.
        // Reject the entire tile if the bound is inconclusive.
        if (!(p >= 0x1p-8 && p <= 0x1p16 && // Limit inverse powers of p and high-order Hermite terms.
              q_cond <= 0x1p20 &&           // Cap the target pair magnitude before AO reconstruction.
              qd <= 0x1p20)) {              // Cap the density-weighted source before contraction.
            q_cond = qd = INFINITY;         // Force FP64 for the tile in both contraction directions.
        }
        q_cond *= scaled_ao_norm[ish] * scaled_ao_norm[jsh];
    }
    lane_mask_t mask = (lane_mask_t)0xffffU << (threadIdx_x % WARP_SIZE / 16 * 16);
#pragma unroll
    for (int stride = 8; stride; stride >>= 1) {
        q_cond = fmax(q_cond, __shfl_down_sync(mask, q_cond, stride, 16));
        qd += __shfl_down_sync(mask, qd, stride, 16);
    }
    if (pair_idx % 16 == 0) {
        // Sum absolute roundoff contributions, allowing errors of either
        // sign to reinforce one another. For N independent, unbiased errors
        // of equal RMS size e, a statistical estimate would scale as sqrt(N)*e
        // instead of N*e (e.g. 16*e vs 256*e). Recurrence errors can be
        // correlated, so we keep the absolute sum without an extra margin.
        constexpr double fp32_roundoff = 0x1p-24;
        // For source order j = li+lj, take the maximum over supported target
        // orders i of E[i,j] = 15*(i+j) + 16.5 + binom(j+3, 3) in units of u.
        // The binomial term counts source Hermite components. The other
        // terms cover Boys evaluation, prefactors and Hermite recurrence.
        // For j = 1 the largest i is 6, so fp32_coeff[1] = E[6,1] = 125.5.
        constexpr double fp32_coeff[] = {107.5, 125.5, 146.5, 171.5, 186.5, 207.5, 235.5};
        // ffloat uses the absolute sum of residual errors in units of
        // u^2, maximized over i <= 5 and i+j <= 8. Order 6 never uses this path.
        // Keep the existing estimates where they cover sequential ffloat
        // addition. For a product with low word bounded by L*u times the
        // absolute term, the next addition costs (2*L+1)*u^2 and raises L
        // by one. The 56-term order-5 dot at i=3 starts at L=26 and costs
        // 719 + 55*(2*26+55) = 6604 including recurrence and product errors.
        constexpr double ffloat_coeff[] = {382.54, 604.97, 1078., 2068., 3896.225, 6604.};
        tile_bounds[pair_idx/16*3] = q_cond;
        tile_bounds[pair_idx/16*3+1] = qd * (fp32_coeff[li+lj] * fp32_roundoff);
        tile_bounds[pair_idx/16*3+2] = li+lj <= 5
                ? qd * (ffloat_coeff[li+lj] * fp32_roundoff*fp32_roundoff) : 0.;
    }
}

extern "C" int MD_j_pair_norm(double *tile_bounds, RysIntEnvVars *envs, int *pair_mapping,
                              const int *pair_loc, const double *dm_xyz, const double *scaled_ao_norm,
                              const MDPairGroup *pair_groups, int n_groups, int max_pairs,
                              cudaStream_t stream, ffloat *dm_ffloat, double *pair_data)
{
    auto blocks = make_grid((max_pairs+255)/256, n_groups);
    auto threads = make_block(256);
    LAUNCH_KERNEL(md_j_pair_norm, blocks, threads, 0, stream,
                  tile_bounds, *envs, pair_mapping, pair_loc, dm_xyz, scaled_ao_norm,
                  pair_groups, dm_ffloat, pair_data);
    return cudaGetLastError() != cudaSuccess;
}

// Inclusive prefix sum over the first N lanes. Lane i < N returns
// x[0] + ... + x[i], so lane N-1 holds the total. All lanes must call
// the shuffle even when only the first N results are used.
// Example for N = 8. A dash marks an unused reduction result.
//   input                1   2   3   4   5   6   7   8
//   warp_prefix_cumsum   1   3   6  10  15  21  28  36
//   reduce               36   -   -   -   -   -   -   -
// md_j_fp32_bounds_kernel first scans tile qd values within each warp,
// then scans the warp totals to include all preceding warps in the block.
template<int N>
__device__ static inline
double warp_prefix_cumsum(double x, int lane)
{
    setup_context();
#pragma unroll
    for (int offset = 1; offset < N; offset *= 2) {
        double prev = __shfl_up_sync(~lane_mask_t(0), x, offset);
        if (lane >= offset) x += prev;
    }
    return x;
}

constexpr int PRECISION_SCAN_THREADS = 256;

// Inclusive block scan of both qd columns with shared synchronization.
// Every thread calls this once per chunk. Replace its inputs with cumulative
// sums including earlier chunks, then advance both totals for the next call.
// Example for one qd column with four values per chunk:
//   input       prior total    cumulative sums    new total
//   1  2  3  4       0           1   3   6  10        10
//   5  6  7  8      10          15  21  28  36        36
__device__ static inline
void block_cumsum(double &fp32, double &ffloat_qd, double &fp32_total, double &ffloat_total)
{
    setup_context();
    constexpr int nwarps = PRECISION_SCAN_THREADS / WARP_SIZE;
    DECLARE_SHARED(double, fp32_warp_totals, [nwarps]);
    DECLARE_SHARED(double, ffloat_warp_totals, [nwarps]);
    int lane = threadIdx_x % WARP_SIZE;
    int warp = threadIdx_x / WARP_SIZE;
    fp32 = warp_prefix_cumsum<WARP_SIZE>(fp32, lane);
    ffloat_qd = warp_prefix_cumsum<WARP_SIZE>(ffloat_qd, lane);
    if (lane == WARP_SIZE-1) {
        fp32_warp_totals[warp] = fp32;
        ffloat_warp_totals[warp] = ffloat_qd;
    }
    __syncthreads();
    // Each warp scans the per-warp totals to avoid another block barrier.
    double fp32_sum = 0;
    double ffloat_sum = 0;
    if (lane < nwarps) {
        fp32_sum = fp32_warp_totals[lane];
        ffloat_sum = ffloat_warp_totals[lane];
    }
    fp32_sum = warp_prefix_cumsum<nwarps>(fp32_sum, lane);
    ffloat_sum = warp_prefix_cumsum<nwarps>(ffloat_sum, lane);
    if (warp > 0) {
        fp32 += __shfl_sync(~lane_mask_t(0), fp32_sum, warp-1);
        ffloat_qd += __shfl_sync(~lane_mask_t(0), ffloat_sum, warp-1);
    }
    fp32 = fp32_total + fp32;
    ffloat_qd = ffloat_total + ffloat_qd;
    fp32_total += __shfl_sync(~lane_mask_t(0), fp32_sum, nwarps-1);
    ffloat_total += __shfl_sync(~lane_mask_t(0), ffloat_sum, nwarps-1);
    __syncthreads();
}

// For J_ij = sum_kl (ij|kl) D_kl, use the Hermite equivalents of the
// Schwarz screening bounds. q_cond bounds the AO pair magnitude and qd
// includes the density magnitude and the rounding error for each precision.
//
// bounds[ntiles][3] in original tile order, one row per 16 shell pairs:
//   [0] q_cond scaled by the J error tolerance
//   [1] cumulative qd for FP32
//   [2] cumulative qd for ffloat, scaled to share column 0
//
// Scan both qd columns together in increasing FP32 qd order. Each prefix
// includes the current tile and all earlier tiles. One block carries both
// running totals across chunks and uses the final ffloat sum for column 0.
//
// Keep bounds linear because errors from many source tiles add to one J_ij.
// This lets us sum qd directly and use the result without a log conversion.
// For ij <- kl, test ij[0]*kl[1] < 1 for FP32 or ij[0]*kl[2] < 1 for ffloat.
// The reverse direction kl <- ij must pass the same test.
__global__ static
void md_j_fp32_bounds_kernel(float *bounds, const double *tile_bounds,
                             const int64_t *sorted_tile_ids, int ntiles)
{
    setup_context();
    // Target q_cond already includes 1/j_tol. Express tolerances as
    // fractions of j_tol, with the remaining 20% reserved for screening.
    constexpr double fp32_tol = 0.10;
    constexpr double ffloat_tol = 0.70;
    constexpr double roundoff_tol = fp32_tol + ffloat_tol;

    double fp32_total = 0.;
    double ffloat_total = 0.;
    for (int start = 0; start < ntiles; start += PRECISION_SCAN_THREADS) {
        int pos = start + threadIdx_x;
        int offset = 0;
        double fp32 = 0;
        double ffloat_qd = 0;
        if (pos < ntiles) {
            offset = 3*sorted_tile_ids[pos];
            fp32 = tile_bounds[offset+1];
            ffloat_qd = tile_bounds[offset+2];
        }
        block_cumsum(fp32, ffloat_qd, fp32_total, ffloat_total);
        if (pos < ntiles) {
            // Scale the ffloat prefix so both tests share the q_cond column.
            bounds[offset+1] = fp32;
            bounds[offset+2] = ffloat_qd * (fp32_tol / ffloat_tol);
        }
    }

    // If even the full ffloat sum fits, add its unused tolerance to FP32.
    // In that case relaxing the shared target cannot exceed ffloat_tol.
    for (int tile = threadIdx_x; tile < ntiles; tile += PRECISION_SCAN_THREADS) {
        double target_q_cond = tile_bounds[3*tile];
        double ffloat_error = target_q_cond * ffloat_total;
        double adjusted_fp32_tol = roundoff_tol - fmin(ffloat_tol, ffloat_error);
        bounds[3*tile] = target_q_cond / adjusted_fp32_tol;
    }
}

extern "C" int MD_j_precision_bounds(float *out, const double *tile_bounds,
                                     const int64_t *sorted_tile_ids, int count, cudaStream_t stream)
{
    auto blocks = make_grid(1);
    auto threads = make_block(PRECISION_SCAN_THREADS);
    LAUNCH_KERNEL(md_j_fp32_bounds_kernel, blocks, threads, 0, stream,
                  out, tile_bounds, sorted_tile_ids, count);
    return cudaGetLastError() != cudaSuccess;
}
