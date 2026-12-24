#include <algorithm>
#include "gvhf-md/boys_mixed.cuh"
#include "gvhf-md/md_j_1dm_sep.cuh"

/**
 * Reserve exponent range for high-order FP32 radial terms.
 *
 * @param[in] order  Combined Hermite order, 0 through 9.
 * @return Power-of-two shift removed when the partial J is widened.
 */
__host__ __device__ static constexpr int fp32_boys_shift(int order)
{
    if (order == 9) return 22;
    if (order >= 7) return 24;
    return 0;
}

/**
 * Generate the radial sequence for tiles admitted to the FP32 grid.
 *
 * @param[in]  table  Interpolation table for order M.
 * @param[out] f      M+1 scaled radial seeds.
 * @param[in]  p2     Reciprocal ij exponent sum.
 * @param[in]  q2     Reciprocal kl exponent sum.
 * @param[in]  rr     Squared distance between Gaussian product centers.
 * @param[in]  fac    Multiplicative prefactor for the radial sequence.
 */
template<int M>
__device__ __forceinline__ static void boys_fp32(const BoysTaylor &table, float *f, float p2, float q2,
                                                 float rr, float fac)
{
    // Warp-uniform asymptotic far-field fast-path (err < 1e-8, well below FP32 eps).
    // Guard rr > 1e-2 for M >= 5 to prevent FP32 overflow in inv_rr^M * scale.
    // All admitted FP32 tiles satisfy 2^-8 <= p <= 2^16, so p2+q2 >= 3e-5 >> FLT_MIN
    // and rr << FLT_MAX, allowing single-instruction rsqrt.approx.ftz.f32 (MUFU.RSQ).
    constexpr float T_ASYMP_F32[10] = {
        17.f, 20.f, 23.f, 25.f, 28.f, 30.f, 32.f, 34.f, 36.f, 38.f
    };
    if (__all_sync(~lane_mask_t(0), rr > T_ASYMP_F32[M] * (p2 + q2) && (M <= 4 || rr > 1e-2f))) {
        constexpr float scale = float(1U << fp32_boys_shift(M));
        float inv_r;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_r) : "f"(rr));
#else
        inv_r = rsqrtf(rr);
#endif
        float inv_rr = inv_r * inv_r;
        float val = (fac * (0.886226925452758f * scale)) * inv_r;
        f[0] = val;
#pragma unroll
        for (int n = 1; n <= M; ++n) {
            val *= -(float)(2*n - 1) * inv_rr;
            f[n] = val;
        }
        return;
    }
    float arg = fmaxf(p2 + q2, rr*(1.f/float(MD_J_BOYS_T_CAP)));
    float st;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(st) : "f"(arg));
#else
    st = rsqrtf(arg);
#endif
    float theta = st*st;
    float t = rr*theta;
    // The shared Boys table trades 32 intervals per unit instead of 16
    // for one fewer FP64 Horner step (degree six instead of seven).
    // Expanding at the midpoint i/32 + 1/64 limits |h| to 1/64, keeping
    // degree-six relative truncation below 4.7e-17. On the same grid,
    // cubic truncation here is below 2.6e-9, well under FP32 roundoff.
    int i = (int)(32*t);
    float h = (i*0.03125f + 0.015625f) - t;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
    float4 c = __ldg(reinterpret_cast<const float4 *>(&table.low[i]));
    float c3 = __ldg(&table.tail[i].c[0]);
    float v = c.x + h*(c.y + h*(c.z + h*c3));
    float e = c.w * (1.f + h*(1.f + h*(.5f + h*(1.f/6.f))));
#else
    auto c = table.low[i];
    float v = c.f + h*(c.df + h*(c.ddf + h*table.tail[i].c[0]));
    float e = c.e * (1.f + h*(1.f + h*(.5f + h*(1.f/6.f))));
#endif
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

/**
 * Undo the order-dependent Boys scaling at the end of an ffloat dot product.
 *
 * @param[in] sum  High and low FP32 words of the scaled sum.
 * @return Unscaled FP64 contribution.
 */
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

/**
 * Store coordinates relative to the block origin to retain precision when nearby centers have
 * large absolute coordinates.
 *
 * @param[out] r       Four slots for three split coordinates and two packed powers.
 * @param[in]  stride  Spacing between slots in doubles.
 * @param[in]  pdata   [5,npairs] FP64 geometry for one Hermite bucket.
 * @param[in]  npairs  Number of valid pairs in the bucket.
 * @param[in]  i       Pair index. Padded lanes receive zero weight.
 * @param[in]  ox      Block origin along x.
 * @param[in]  oy      Block origin along y.
 * @param[in]  oz      Block origin along z.
 * @param[in]  scale   Multiplier folded into the pair weight.
 * @param[in]  uweak   Use only the high word for weak interactions.
 */
__device__ static inline void cache_pair_data_mixed(double *r, int stride, const double *pdata,
                                               int npairs, int i,
                                               double ox, double oy, double oz, double scale,
                                               bool uweak = false)
{
    double o[3] = {ox, oy, oz};
    double v[5];
    cache_pair_data(v, 1, pdata, npairs, i, 1e4);
    if (uweak || i >= npairs) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            float hi = (float)(v[d] - o[d]);
            r[d*stride] = __hiloint2double(__float_as_int(hi), 0);
        }
        float p2 = (float)v[3];
        float p3 = (float)(v[4] * scale);
        r[3*stride] = __hiloint2double(__float_as_int(p2), __float_as_int(p3));
        return;
    }
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        ffloat x = double_to_ffloat_fast(v[d] - o[d]);
        r[d*stride] = __hiloint2double(__float_as_int(x.hi), __float_as_int(x.lo));
    }
    float p2 = double_to_ffloat_fast(v[3]).hi;
    float p3 = double_to_ffloat_fast(v[4] * scale).hi;
    r[3*stride] = __hiloint2double(__float_as_int(p2), __float_as_int(p3));
}

/**
 * Subtract high and low words separately to retain the low-word correction.
 *
 * @param[in] p  Packed ij coordinate relative to the common origin.
 * @param[in] q  Packed kl coordinate relative to the same origin.
 * @return FP32 displacement along one axis.
 */
__device__ static inline float center_difference(double p, double q)
{
    float hi = __int_as_float(__double2hiint(p)) - __int_as_float(__double2hiint(q));
    float lo = __int_as_float(__double2loint(p)) - __int_as_float(__double2loint(q));
    return hi + lo;
}

/**
 * Cache split powers alongside the FP64 pair data so the fallback can use either precision.
 *
 * @param[in,out] r       Slots 3 and 4 supply the powers. Slots 5 and 6 receive their high and low
 *                        words.
 * @param[in]     stride  Pair plane spacing in doubles.
 */
__device__ static inline void stage_powers(double *r, int stride)
{
    ffloat u = double_to_ffloat_fast(r[3*stride]);
    ffloat v = double_to_ffloat_fast(r[4*stride]);
    r[5*stride] = __hiloint2double(__float_as_int(u.hi), __float_as_int(v.hi));
    r[6*stride] = __hiloint2double(__float_as_int(u.lo), __float_as_int(v.lo));
}

/**
 * Recover the two split powers written by stage_powers.
 *
 * @param[in]  r       Staged pair geometry with the two extra packed slots.
 * @param[in]  stride  Pair plane spacing in doubles.
 * @param[out] u       Reciprocal pair exponent sum.
 * @param[out] v       Pair weight including any prefactor applied before staging.
 */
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

/**
 * Cap registers per thread according to the arithmetic and angular orders.
 *
 * A cap of 128 lets two 256-thread blocks fit in 65536 registers. For the fallback grid this
 * applies through total order 2. FP32 extends it through order 4 and to orders 5 and 6 when
 * neither pair exceeds order 3. Other cases allow 255 to reduce spilling.
 *
 * @param[in] lij        Sum of the two ij angular momenta.
 * @param[in] lkl        Sum of the two kl angular momenta.
 * @param[in] fp32_only  True for the FP32 grid, false for the ffloat and FP64 grid.
 * @return Register cap passed to __maxnreg__.
 */
__host__ __device__ static constexpr int register_limit(int lij, int lkl, bool fp32_only)
{
    int order = lij + lkl;
    if (order <= 2) return 128;
    if (fp32_only && (order <= 4 || (lij <= 3 && lkl <= 3))) return 128;
    return 255;
}

/**
 * Process tiles that meet both directional FP32 error tests. Reuse the kl data and partial J
 * across the active ij rows of a block.
 *
 * @param[in,out] jk         Density and Boys inputs with J accumulated into jk.vj.
 * @param[in]     bounds     Active pair ranges, geometry, tile maxima and log cutoff.
 * @param[in]     q_cond_ij  Per-pair ij log bounds for the path without tile maxima.
 * @param[in]     q_cond_kl  Per-pair kl log bounds for the path without tile maxima.
 * @param[in]     dm32       Hermite density stored as interleaved high and low FP32 words.
 * @param[in]     bounds_ij  [ij tiles,3] Target and cumulative FP32 and ffloat source bounds.
 * @param[in]     bounds_kl  [kl tiles,3] Same columns as bounds_ij for the kl bucket.
 * @param[in]     rt_tilex   Number of 16-pair ij tiles sharing one kl batch.
 */
template<int LIJ, int LKL, int TILEY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(register_limit(LIJ, LKL, true)) static
#else
__global__ static
#endif
void md_j_fp32_multi_kernel(MDMatrix jk, MDBoundsInfo bounds,
                            float *q_cond_ij, float *q_cond_kl,
                            const float *dm32, const float *bounds_ij, const float *bounds_kl, int rt_tilex)
{
    static_assert(TILEY <= 32, "TILEY must fit in 32-bit ballot mask");
    setup_context();
    constexpr int M = LIJ + LKL;
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int KL = TILEY * N;
    constexpr int VJ_STRIDE = (KL & ~31) + 34; // % 32 == 2 -> zero 4B bank conflicts across full 32-lane warp
    constexpr int shift_f32 = fp32_boys_shift(M);
    constexpr HermiteComponents<LIJ> ij;
    constexpr HermiteComponents<LKL> kl;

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

    DYNAMIC_SHARED_PTR(double, shm_d);
    // Persistent CTA layout:
    //   Rq2      : 4*KL doubles (2*KL double2s)
    //   meta     : 120 doubles (50 for masks and control, 3 for the origin,
    //              64 for four 32-float bound arrays, 3 for padding)
    //   dkl_sh   : nf3(LKL)*KL floats
    //   vj_kl_sh : nf3(LKL)*VJ_STRIDE floats
    double2 *Rq2 = reinterpret_cast<double2 *>(shm_d);
    double *meta_base = shm_d + 4 * KL;
    uint32_t *sh_kl_mask = reinterpret_cast<uint32_t *>(meta_base);       // 32 uint32s = 16 doubles
    uint32_t *sh_vkl_mask = sh_kl_mask + 32;                              // 32 uint32s = 16 doubles
    uint32_t *sh_vij_mask = sh_vkl_mask + 32;                             // 32 uint32s = 16 doubles
    uint32_t *sh_ctrl = sh_vij_mask + 32;                                 // [0]=row, [1]=ukl, [2]=uvkl, [3]=need_hilo
    double *sh_origin = meta_base + 50;                                   // 3 doubles
    float *sh_q_kl = reinterpret_cast<float *>(meta_base + 54);           // 32 floats
    float *sh_qd_kl = sh_q_kl + 32;                                       // 32 floats
    float *sh_q_kl_scaled = sh_qd_kl + 32;                                // 32 floats
    float *sh_qd_kl_fp32 = sh_q_kl_scaled + 32;                           // 32 floats (ends at meta_base + 118)
    float *f_persist = reinterpret_cast<float *>(meta_base + 120);
    float *dkl_sh = f_persist;
    float *vj_kl_sh = dkl_sh + nf3(LKL) * KL;
    constexpr int f_persist_doubles = (nf3(LKL) * (KL + VJ_STRIDE) + 1) / 2;
    double *scratch_d = meta_base + 120 + f_persist_doubles;

    if (tid < 96) sh_kl_mask[tid] = 0u;
    if (tid < 4) sh_ctrl[tid] = 0u;
    if (tid < TILEY) {
        int start = kl0 + tid * N;
        bool v = start < bounds.npairs_kl;
        sh_q_kl[tid] = v ? (bounds.q_tile_kl_max ? bounds.q_tile_kl_max[kl_block * TILEY + tid] : q_cond_kl[start]) : -700.f;
        sh_qd_kl[tid] = v ? bounds.qd_kl_max[kl_block * TILEY + tid] : -700.f;
        sh_q_kl_scaled[tid] = v ? bounds_kl[(kl_block * TILEY + tid) * 3 + 0] : 0.f;
        sh_qd_kl_fp32[tid] = v ? bounds_kl[(kl_block * TILEY + tid) * 3 + 1] : 0.f;
    }
    if (tid == 0) {
        sh_origin[0] = bounds.pdata_kl[(size_t)0 * bounds.npairs_kl + kl0];
        sh_origin[1] = bounds.pdata_kl[(size_t)1 * bounds.npairs_kl + kl0];
        sh_origin[2] = bounds.pdata_kl[(size_t)2 * bounds.npairs_kl + kl0];
    }
    __syncthreads();

    float dir_cut = bounds.q_tile_ij_max ? (bounds.cutoff - 1.5f) : -1e30f;
    {
        int warp = tid / WARP_SIZE;
        int lane = tid % WARP_SIZE;
        uint32_t my_row_bits = 0u;
        uint32_t my_union_kl = 0u;
        uint32_t my_union_vkl = 0u;
        uint32_t my_need_hilo = 0u;
        for (int ti = warp; ti < rt_tilex; ti += (N * N) / WARP_SIZE) {
            int tile_ij = blockIdx_x * rt_tilex + ti;
            int ij_start = tile_ij * N;
            if (ij_start >= bounds.npairs_ij) break;
            float qij = bounds.q_tile_ij_max ? bounds.q_tile_ij_max[tile_ij] : q_cond_ij[ij_start];
            float qdij = bounds.qd_ij_max[tile_ij];
            // md_j_fp32_bounds_kernel stores three weights per tile. Each tile
            // serves as both a J output (target) and a density input (source).
            //
            // Column   ij             kl             Meaning
            //   0      q_ij_scaled    q_kl_scaled    Target bound / roundoff tolerance
            //   1      qd_ij_fp32     qd_kl_fp32     Root sum of squared FP32 errors
            //   2      qd_ij_ffloat   qd_kl_ffloat   Root sum of squared ffloat errors
            //
            // Each cumulative estimate includes all sources through this tile
            // in increasing FP32 error order. Shared memory caches the kl
            // weights for reuse across ij tiles. Only the fallback reads column 2.
            float q_ij_scaled = bounds_ij[tile_ij * 3 + 0];
            float qd_ij_fp32 = bounds_ij[tile_ij * 3 + 1];
            int kl_start = kl0 + lane * N;
            bool keep = (lane < TILEY) && (kl_start < bounds.npairs_kl) && !(same && ij_start < kl_start);
            bool kv = false, iv = false, hilo = false;
            if (keep) {
                float a = qdij + sh_q_kl[lane];
                float b = sh_qd_kl[lane] + qij;
                // Both J updates must fit their FP32 budgets (product < 1).
                float fp32_error_ij = q_ij_scaled * sh_qd_kl_fp32[lane];  // D(kl) contributes to J(ij)
                float fp32_error_kl = sh_q_kl_scaled[lane] * qd_ij_fp32;  // D(ij) contributes to J(kl)
                keep = !(a < bounds.cutoff && b < bounds.cutoff) &&
                       (fp32_error_ij < 1.f && fp32_error_kl < 1.f);
                if (keep) {
                    kv = (a >= dir_cut);
                    iv = (b >= dir_cut);
                    if (!kv && !iv) { kv = true; iv = true; }
                    // 10x margin below FP32 error bound suffices for ultra-weak fast-path.
                    hilo = (fp32_error_ij >= 0.1f || fp32_error_kl >= 0.1f);
                }
            }
            uint32_t kmask = (uint32_t)__ballot_sync(~lane_mask_t(0), keep);
            uint32_t vkl_m = (uint32_t)__ballot_sync(~lane_mask_t(0), kv);
            uint32_t vij_m = (uint32_t)__ballot_sync(~lane_mask_t(0), iv);
            uint32_t hilo_m = (uint32_t)__ballot_sync(~lane_mask_t(0), hilo);
            if (lane == 0 && kmask != 0u) {
                sh_kl_mask[ti] = kmask;
                sh_vkl_mask[ti] = vkl_m;
                sh_vij_mask[ti] = vij_m;
                my_row_bits |= (1u << ti);
                my_union_kl |= kmask;
                my_union_vkl |= vkl_m;
                if (hilo_m != 0u) my_need_hilo = 1u;
            }
        }
        if (lane == 0 && my_row_bits != 0u) {
            atomicOr(&sh_ctrl[0], my_row_bits);
            atomicOr(&sh_ctrl[1], my_union_kl);
            atomicOr(&sh_ctrl[2], my_union_vkl);
            if (my_need_hilo) atomicOr(&sh_ctrl[3], 1u);
        }
    }
    __syncthreads();
    uint32_t row_mask = sh_ctrl[0];
    if (!row_mask) return;
    uint32_t union_kl = sh_ctrl[1];
    uint32_t union_vkl = sh_ctrl[2];
    bool cta_uweak = sh_ctrl[3] == 0u;

    double ox = sh_origin[0];
    double oy = sh_origin[1];
    double oz = sh_origin[2];
    const ffloat *dens = reinterpret_cast<const ffloat *>(dm32);
    int kl_base = bounds.pair_kl_loc[0];

    for (int i = tid; i < KL; i += N * N) {
        if (union_kl & (1u << (i / N))) {
            int idx_kl = kl0 + i;
            bool valid_kl = idx_kl < bounds.npairs_kl;
            {
                double tmp[4];
                cache_pair_data_mixed(tmp, 1, bounds.pdata_kl, bounds.npairs_kl, idx_kl, ox, oy, oz, 1., cta_uweak);
                Rq2[2 * i + 0] = make_double2(tmp[0], tmp[1]);
                Rq2[2 * i + 1] = make_double2(tmp[2], tmp[3]);
            }
            int kl_loc = kl_base + (valid_kl ? idx_kl : kl0);
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) {
                dkl_sh[k * KL + i] = valid_kl ? dens[kl_loc + k * bounds.npairs_kl].hi : 0.f;
                vj_kl_sh[k * VJ_STRIDE + i] = 0.f;
            }
        }
    }
    __syncthreads();

    int ij_base = bounds.pair_ij_loc[0];
    constexpr bool reuse = (LIJ <= 3);
    constexpr bool polynomial = use_polynomial<LIJ, LKL>;
    constexpr bool fp32_poly = (polynomial && LIJ >= 2 && LKL >= 1) || (LIJ == 3 && LKL == 1);

    for (int ti = 0; ti < rt_tilex; ++ti) {
        if (!(row_mask & (1u << ti))) continue;
        int ij0 = ij_cta0 + ti * N;
        int task_ij = ij0 + tx;
        bool valid_ij = task_ij < bounds.npairs_ij;
        int ij_loc = ij_base + (valid_ij ? task_ij : ij0);
        uint32_t vkl_m_ti = sh_vkl_mask[ti];
        uint32_t vij_m_ti = sh_vij_mask[ti];

        double *Rp = scratch_d;
        float *dij_sh = reinterpret_cast<float *>(Rp + 4 * N);
        if (ty == 0) {
            cache_pair_data_mixed(Rp + tx, N, bounds.pdata_ij, bounds.npairs_ij, task_ij, ox, oy, oz, PI_FAC, cta_uweak);
        }
        if constexpr (!reuse) {
            if (vkl_m_ti != 0u) {
                for (int idx = tid; idx < nf3(LIJ) * N; idx += N * N) {
                    int c = idx / N;
                    int p = idx % N;
                    int p_ij = ij0 + p;
                    dij_sh[idx] = (p_ij < bounds.npairs_ij) ? dens[ij_base + p_ij + c * bounds.npairs_ij].hi : 0.f;
                }
            }
        }
        __syncthreads();

        float dij0[reuse ? nf3(LIJ) : 1];
        if constexpr (reuse) {
            if (vkl_m_ti != 0u) {
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i)
                    dij0[i] = valid_ij ? dens[ij_loc + i * bounds.npairs_ij].hi : 0.f;
            }
        }
        double rp_x = Rp[tx];
        double rp_y = Rp[tx + N];
        double rp_z = Rp[tx + 2 * N];
        double rp3 = Rp[tx + 3 * N];
        float rp_p2 = __int_as_float(__double2hiint(rp3));
        float rp_p3 = __int_as_float(__double2loint(rp3));

        if constexpr (LIJ >= 5 && LKL >= 3) {
            {
                uint32_t act1 = vkl_m_ti;
#pragma unroll 1
                for (int batch = 0; batch < TILEY && act1; ++batch, act1 >>= 1) {
                    if (!(act1 & 1u)) continue;
                    int task_kl = kl0 + batch * N + ty;
                    int j = batch * N + ty;
                    double2 q01 = Rq2[2 * j + 0]; double2 q23 = Rq2[2 * j + 1];
                    float fp32_fac = rp_p3 * __int_as_float(__double2loint(q23.y));
                    float xx = center_difference(rp_x, q01.x);
                    float yy = center_difference(rp_y, q01.y);
                    float zz = center_difference(rp_z, q23.x);
                    float q2 = __int_as_float(__double2hiint(q23.y));
                    if (same && task_ij <= task_kl) fp32_fac *= task_ij < task_kl ? 0.f : .5f;
                    float ff[M + 1];
                    boys_fp32<M>(jk.boys[M], ff, rp_p2, q2, xx * xx + yy * yy + zz * zz, fp32_fac);
                    if (ff[0] == 0.f) { xx = 0.f; yy = 0.f; zz = 0.f; }
                    float vkl[(nf3(LKL) + 3) / 4 * 4] = {};
                    if constexpr (LKL == 3) {
                        md_sep1d::pass1_slice_sep1d_f32<LIJ, 3, 0, 3,  0, 20>(vkl +  0, dij_sh + tx, N, ff, xx, yy, zz);
                    } else {
                        md_sep1d::pass1_slice_sep1d_f32<LIJ, 4, 0, 0,  0, 15>(vkl +  0, dij_sh + tx, N, ff, xx, yy, zz);
                        md_sep1d::pass1_slice_sep1d_f32<LIJ, 4, 1, 4, 15, 20>(vkl + 15, dij_sh + tx, N, ff, xx, yy, zz);
                    }
                    reduce_kl_shm<LKL, float>(vj_kl_sh, j, VJ_STRIDE, vkl);
                }
            }
            __syncthreads();
            float *sbuf = reinterpret_cast<float *>(scratch_d);
            bool valid_out = (vij_m_ti != 0u) && (ij0 + ty < bounds.npairs_ij);
            int loc = ij_base + ((ij0 + ty < bounds.npairs_ij) ? ij0 + ty : ij0);
#define RUN_P2_F32(T_MIN_S, T_MAX_S, I_START_S, I_LEN_S) do { \
                float vij_s[I_LEN_S] = {}; \
                uint32_t act2 = vij_m_ti; \
                _Pragma("unroll 1") \
                for (int batch = 0; batch < TILEY && act2; ++batch, act2 >>= 1) { \
                    if (!(act2 & 1u)) continue; \
                    int task_kl = kl0 + batch * N + ty; \
                    int j = batch * N + ty; \
                    double2 q01 = Rq2[2 * j + 0]; double2 q23 = Rq2[2 * j + 1]; \
                    float fp32_fac = rp_p3 * __int_as_float(__double2loint(q23.y)); \
                    float xx = center_difference(rp_x, q01.x); \
                    float yy = center_difference(rp_y, q01.y); \
                    float zz = center_difference(rp_z, q23.x); \
                    float q2 = __int_as_float(__double2hiint(q23.y)); \
                    if (same && task_ij <= task_kl) fp32_fac *= task_ij < task_kl ? 0.f : .5f; \
                    float ff[M + 1]; \
                    boys_fp32<M>(jk.boys[M], ff, rp_p2, q2, xx * xx + yy * yy + zz * zz, fp32_fac); \
                    if (ff[0] == 0.f) { xx = 0.f; yy = 0.f; zz = 0.f; } \
                    md_sep1d::pass2_slice_sep1d_f32<LIJ, LKL, T_MIN_S, T_MAX_S, I_START_S, I_LEN_S>( \
                        vij_s, dkl_sh + j, KL, ff, xx, yy, zz); \
                } \
                constexpr int B = 8; \
                _Pragma("unroll") \
                for (int i = 0; i < I_LEN_S; i += B) { \
                    __syncthreads(); \
                    _Pragma("unroll") \
                    for (int rj = 0; rj < B && i + rj < I_LEN_S; ++rj) { \
                        sbuf[ty * N + (tx ^ ty) + rj * N * N] = vij_s[i + rj]; \
                    } \
                    __syncthreads(); \
                    float v[B] = {}; \
                    _Pragma("unroll") \
                    for (int rj = 0; rj < B && i + rj < I_LEN_S; ++rj) { \
                        v[rj] = sbuf[tx * N + (tx ^ ty) + rj * N * N]; \
                    } \
                    reduce_row_f32<B, shift_f32>(jk.vj + loc + (I_START_S + i) * bounds.npairs_ij, v, I_LEN_S - i, valid_out, bounds.npairs_ij); \
                } \
            } while (0)
            if constexpr (LIJ == 5) {
                RUN_P2_F32(0, 0,  0, 21);
                RUN_P2_F32(1, 5, 21, 35);
            } else {
                RUN_P2_F32(0, 0,  0, 28);
                RUN_P2_F32(1, 1, 28, 21);
                RUN_P2_F32(2, 6, 49, 35);
            }
#undef RUN_P2_F32
        } else {
            float vj_ij_f[nf3(LIJ)] = {};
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
                float fp32_fac = rp_p3 * __int_as_float(__double2loint(q23.y));
                float xx = center_difference(rp_x, q01.x);
                float yy = center_difference(rp_y, q01.y);
                float zz = center_difference(rp_z, q23.x);
                float q2 = __int_as_float(__double2hiint(q23.y));
                if (same && task_ij <= task_kl) fp32_fac *= task_ij < task_kl ? 0.f : .5f;
                float ff[M + 1];
                boys_fp32<M>(jk.boys[M], ff, rp_p2, q2, xx * xx + yy * yy + zz * zz, fp32_fac);
                if (ff[0] == 0.f) { xx = 0.f; yy = 0.f; zz = 0.f; }
                float vkl[(nf3(LKL) + 3) / 4 * 4] = {};
                if constexpr (fp32_poly) {
                    if (do_vij) {
                        float dkl_reg[nf3(LKL)];
#pragma unroll
                        for (int k = 0; k < nf3(LKL); ++k) dkl_reg[k] = dkl_sh[k * KL + j];
                        contract_polynomial<LKL, LIJ>(vj_ij_f, dkl_reg, ff, -xx, -yy, -zz);
                    }
                    if (do_vkl) {
                        if constexpr (reuse) {
                            contract_polynomial<LIJ, LKL>(vkl, dij0, ff, xx, yy, zz);
                        } else {
                            float dij_reg[nf3(LIJ)];
#pragma unroll
                            for (int i = 0; i < nf3(LIJ); ++i) dij_reg[i] = dij_sh[i * N + tx];
                            contract_polynomial<LIJ, LKL>(vkl, dij_reg, ff, xx, yy, zz);
                        }
                    }
                } else if constexpr (LIJ >= 5) {
                    md_sep1d::contract_sep1d_f32<LIJ, LKL>(
                        vj_ij_f, vkl, ff, xx, yy, zz, dij_sh + tx, N, dkl_sh + j, KL, do_vij, do_vkl);
                } else {
                    float rf[nf3(M)];
                    hermite_R<M>(rf, ff, xx, yy, zz);
                    if (do_vij && do_vkl) {
                        float dkl_reg[nf3(LKL)];
#pragma unroll
                        for (int k = 0; k < nf3(LKL); ++k) dkl_reg[k] = dkl_sh[k * KL + j];
#pragma unroll
                        for (int i = 0; i < nf3(LIJ); ++i) {
                            Component a = ij.xyz[i];
                            float di = reuse ? dij0[i] : dij_sh[i * N + tx];
                            float acc_i = 0.f;
#pragma unroll
                            for (int k = 0; k < nf3(LKL); ++k) {
                                Component b = kl.xyz[k];
                                float s = rf[addr<M>(a.x + b.x, a.y + b.y, a.z + b.z)];
                                if ((b.x + b.y + b.z) & 1) s = -s;
                                vkl[k] += s * di;
                                acc_i += s * dkl_reg[k];
                            }
                            vj_ij_f[i] += acc_i;
                        }
                    } else if (do_vij) {
                        float dkl_reg[nf3(LKL)];
#pragma unroll
                        for (int k = 0; k < nf3(LKL); ++k) dkl_reg[k] = dkl_sh[k * KL + j];
#pragma unroll
                        for (int i = 0; i < nf3(LIJ); ++i) {
                            Component a = ij.xyz[i];
                            float acc_i = 0.f;
#pragma unroll
                            for (int k = 0; k < nf3(LKL); ++k) {
                                Component b = kl.xyz[k];
                                float s = rf[addr<M>(a.x + b.x, a.y + b.y, a.z + b.z)];
                                if ((b.x + b.y + b.z) & 1) s = -s;
                                acc_i += s * dkl_reg[k];
                            }
                            vj_ij_f[i] += acc_i;
                        }
                    } else if (do_vkl) {
#pragma unroll
                        for (int i = 0; i < nf3(LIJ); ++i) {
                            Component a = ij.xyz[i];
                            float di = reuse ? dij0[i] : dij_sh[i * N + tx];
#pragma unroll
                            for (int k = 0; k < nf3(LKL); ++k) {
                                Component b = kl.xyz[k];
                                float s = rf[addr<M>(a.x + b.x, a.y + b.y, a.z + b.z)];
                                if ((b.x + b.y + b.z) & 1) s = -s;
                                vkl[k] += s * di;
                            }
                        }
                    }
                }
                if (do_vkl) {
                    reduce_kl_shm<LKL, float>(vj_kl_sh, j, VJ_STRIDE, vkl);
                }
            }

            if (vij_m_ti != 0u) {
                constexpr int B = ij_reduction_width[LIJ] <= 8 ? ij_reduction_width[LIJ] : 8;
                bool valid_out = ij0 + ty < bounds.npairs_ij;
                int loc = ij_base + (valid_out ? ij0 + ty : ij0);
                float *sbuf = reinterpret_cast<float *>(scratch_d);
#pragma unroll
                for (int i = 0; i < nf3(LIJ); i += B) {
                    __syncthreads();
#pragma unroll
                    for (int rj = 0; rj < B && i + rj < nf3(LIJ); ++rj) {
                        sbuf[ty * N + (tx ^ ty) + rj * N * N] = vj_ij_f[i + rj];
                    }
                    __syncthreads();
                    float v[B] = {};
#pragma unroll
                    for (int rj = 0; rj < B && i + rj < nf3(LIJ); ++rj) {
                        v[rj] = sbuf[tx * N + (tx ^ ty) + rj * N * N];
                    }
                    reduce_row_f32<B, shift_f32>(jk.vj + loc + i * bounds.npairs_ij, v, nf3(LIJ) - i, valid_out, bounds.npairs_ij);
                }
            }
        }
        __syncthreads();
    }

    constexpr double unscale = 1.0 / double(1U << shift_f32);
    for (int j = tid; j < KL; j += N * N) {
        if ((union_vkl & (1u << (j / N))) && (kl0 + j < bounds.npairs_kl)) {
            int kl_loc = kl_base + kl0 + j;
#pragma unroll
            for (int c = 0; c < nf3(LKL); ++c) {
                float val = vj_kl_sh[c * VJ_STRIDE + j];
                if (val != 0.f) {
                    atomicAdd(jk.vj + kl_loc + c * bounds.npairs_kl, (double)val * unscale);
                }
            }
        }
    }
}

/**
 * Handle surviving tiles excluded from the FP32 grid. Use ffloat only when the specialization
 * supports it and both directional error tests pass, otherwise use FP64.
 *
 * @param[in,out] jk         Density and Boys inputs with J accumulated into jk.vj.
 * @param[in]     bounds     Active pair ranges, geometry, tile maxima and log cutoff.
 * @param[in]     dm32       Hermite density stored as interleaved high and low FP32 words.
 * @param[in]     bounds_ij  [ij tiles,3] Target and cumulative FP32 and ffloat source bounds.
 * @param[in]     bounds_kl  [kl tiles,3] Same columns as bounds_ij for the kl bucket.
 */
template<int LIJ, int LKL, int TILEY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(register_limit(LIJ, LKL, false)) static
#else
__global__ static
#endif
void md_j_ffloat_fallback_kernel(MDMatrix jk, MDBoundsInfo bounds,
                          const float *dm32, const float *bounds_ij, const float *bounds_kl)
{
    setup_context();
    constexpr int M = LIJ + LKL;
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int KL = TILEY * N;
    int tx = threadIdx_x;
    int ty = threadIdx_y;
    int tid = tx + N * ty;
    int ij0 = blockIdx_x * N;
    int kl_block = blockIdx_y + gridDim_y * blockIdx_z;
    int kl0 = kl_block * KL;
    if (kl0 >= bounds.npairs_kl) return;
    bool same = LIJ == LKL && bounds.pair_ij_mapping == bounds.pair_kl_mapping;
    if (same && ij0 < kl0) return;
    constexpr bool enable_ffloat = supports_ffloat<LIJ, LKL>;
    using Mask = std::conditional_t<(TILEY <= WARP_SIZE), lane_mask_t, uint64_t>;
    // Morton order makes the first pair an unsafe bound for the block.
    // Skip the q/qd loads when every candidate belongs to the FP32 grid.
    float q_ij_scaled = bounds_ij[3*blockIdx_x];
    float qd_ij_fp32 = bounds_ij[3*blockIdx_x+1];
    Mask pending = 0;
#pragma unroll
    for (int off = 0; off < TILEY; off += WARP_SIZE) {
        int batch = off + tid % WARP_SIZE;
        int start = kl0 + batch * N;
        bool keep = batch < TILEY && start < bounds.npairs_kl && !(same && ij0 < start);
        if (keep) {
            int tile = kl_block * TILEY + batch;
            float q_kl_scaled = bounds_kl[3*tile];
            float qd_kl_fp32 = bounds_kl[3*tile+1];
            keep = !(q_ij_scaled * qd_kl_fp32 < 1.f && q_kl_scaled * qd_ij_fp32 < 1.f);
        }
        pending |= (Mask)__ballot_sync(~lane_mask_t(0), keep) << off;
    }
    if (!pending) return;

    float qij = bounds.q_tile_ij_max[blockIdx_x];
    float qdij = bounds.qd_ij_max[blockIdx_x];
    Mask active = 0, ffloat_mask = 0;
#pragma unroll
    for (int off = 0; off < TILEY; off += WARP_SIZE) {
        int batch = off + tid % WARP_SIZE;
        int tile = kl_block * TILEY + batch;
        bool keep = pending & (Mask(1) << batch);
        bool use_ffloat = false;
        if (keep) {
            float a = qdij + bounds.q_tile_kl_max[tile];
            float b = bounds.qd_kl_max[tile] + qij;
            keep = !(a < bounds.cutoff && b < bounds.cutoff);
            if constexpr (enable_ffloat) {
                float q_kl_scaled = bounds_kl[3*tile];
                float qd_ij_ffloat = bounds_ij[3*blockIdx_x+2];
                float qd_kl_ffloat = bounds_kl[3*tile+2];
                use_ffloat = q_ij_scaled * qd_kl_ffloat < 1.f &&
                             q_kl_scaled * qd_ij_ffloat < 1.f;
            }
        }
        if (enable_ffloat)
            ffloat_mask |= (Mask)__ballot_sync(~lane_mask_t(0), use_ffloat) << off;
        active |= (Mask)__ballot_sync(~lane_mask_t(0), keep) << off;
    }
    if (!active) return;

    DYNAMIC_SHARED_PTR(double, Rq);
    constexpr int slots = fp64_pair_slots<LIJ, LKL>;
    double *Rp = Rq + slots * KL;
    constexpr bool traces = use_polynomial<LIJ, LKL>;
    double *tr_i = Rp + slots * N;
    double *tr_k = tr_i + (traces && LIJ == 3 ? 3 * N : 0);
    int task_ij = ij0 + tx;
    bool valid_ij = task_ij < bounds.npairs_ij;
    int ij_loc = bounds.pair_ij_loc[0] + (valid_ij ? task_ij : ij0);
    for (int i = tid; i < KL; i += N * N) {
        if (active & (Mask(1) << (i / N))) {
            cache_pair_data(Rq + i, KL, bounds.pdata_kl, bounds.npairs_kl, kl0 + i);
            if (enable_ffloat) stage_powers(Rq + i, KL);
            if constexpr (traces && LKL == 3) {
                if (!(ffloat_mask & (Mask(1) << (i / N)))) {
                    int loc = bounds.pair_kl_loc[0] + (kl0 + i < bounds.npairs_kl ? kl0 + i : kl0);
                    cubic_trace(tr_k + i, jk.dm + loc, KL, bounds.npairs_kl);
                }
            }
        }
    }
    if (ty == 0) {
        if constexpr (traces && LIJ == 3) {
            if (active & ~ffloat_mask) cubic_trace(tr_i + tx, jk.dm + ij_loc, N, bounds.npairs_ij);
        }
        cache_pair_data(Rp + tx, N, bounds.pdata_ij, bounds.npairs_ij, task_ij);
        Rp[tx + 4 * N] *= PI_FAC;
        if (enable_ffloat) stage_powers(Rp + tx, N);
    }
    const ffloat *dens = reinterpret_cast<const ffloat *>(dm32);
    double vj_ij[nf3(LIJ)] = {};
    constexpr int row_width = LKL == 1 ? 8 : 4;
    double rows[row_width] = {};
    int row = 0, dst = -1;
    __syncthreads();
#pragma unroll 1
    for (int batch = 0; batch < TILEY && active; ++batch, active >>= 1, ffloat_mask >>= 1) {
        if (!(active & 1)) continue;
        int start = kl0 + batch * N;
        int task_kl = start + ty;
        bool valid_kl = task_kl < bounds.npairs_kl;
        int kl_loc = bounds.pair_kl_loc[0] + (valid_kl ? task_kl : kl0);
        int j = batch * N + ty;
        constexpr bool polynomial = use_polynomial<LIJ, LKL>;
        double fac = 0.;
        if (!enable_ffloat || !(ffloat_mask & 1)) {
            fac = Rp[tx + 4 * N] * Rq[j + 4 * KL];
            if (same) {
                if (task_ij == task_kl) fac *= .5;
                else if (task_ij < task_kl) fac = 0.;
            }
        }
        double x = Rp[tx] - Rq[j];
        double y = Rp[tx + N] - Rq[j + KL];
        double z = Rp[tx + 2 * N] - Rq[j + 2 * KL];
        double vj_kl[(nf3(LKL) + 3) / 4 * 4] = {};
        if (enable_ffloat && (ffloat_mask & 1)) {
            ffloat fs[M + 1];
            ffloat xx = double_to_ffloat_fast(x), yy = double_to_ffloat_fast(y), zz = double_to_ffloat_fast(z);
            ffloat a, b, p, q;
            get_powers(Rp + tx, N, a, p);
            get_powers(Rq + j, KL, b, q);
            ffloat scale = ffloat_mul_normalized(p, q);
            float weight = ffloat_boys_scale<M>;
            if (same && task_ij <= task_kl) weight *= task_ij < task_kl ? 0.f : .5f;
            scale = {scale.hi * weight, scale.lo * weight};
            boys_ffloat<M>(jk.boys[M], fs, ffloat_add(a, b), ffloat_norm2(xx, yy, zz), scale);
            ffloat vij[nf3(LIJ)] = {}, vkl[nf3(LKL)] = {};
            ffloat dij[nf3(LIJ)], dkl[nf3(LKL)];
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) dij[i] = dens[ij_loc + i * bounds.npairs_ij];
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) dkl[k] = dens[kl_loc + k * bounds.npairs_kl];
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
                    Rp[tx + 3 * N], Rq[j + 3 * KL], x, y, z, fac, tr_i + tx, tr_k + j, bounds);
        }
        if (LKL == 0 || (LKL == 1 && LIJ <= 2)) {
            constexpr int components = LKL == 1 ? 4 : 1;
            constexpr int vectors = row_width / components;
#pragma unroll
            for (int k = 0; k < vectors; ++k) {
                if (row == k) {
#pragma unroll
                    for (int v = 0; v < components; ++v)
                        rows[k * components + v] = vj_kl[v];
                }
            }
            if (tx / (N / vectors) == row) {
                int k = tx / (N / row_width) % components;
                dst = valid_kl ? kl_loc + k * bounds.npairs_kl : -1;
            }
            if (++row == vectors || active == 1) {
                reduce_row<row_width>(jk.vj + (dst >= 0 ? dst : 0), rows, row_width, dst >= 0, 0);
                row = 0;
                dst = -1;
            }
        } else {
            reduce_kl<LKL>(jk.vj + kl_loc, vj_kl, valid_kl, bounds.npairs_kl);
        }
    }
    reduce_ij<LIJ>(jk, bounds, Rq, vj_ij, ij0, tx, ty);
}

/**
 * Limit the shared kl working set as the component count grows. LKL=4 always uses four batches.
 *
 * @param[in] lij  Sum of the two ij angular momenta.
 * @param[in] lkl  Sum of the two kl angular momenta.
 * @return Number of 16-pair kl tiles assigned to one FP32 block.
 */
static constexpr int fp32_kl_batches(int lij, int lkl)
{
    int order = lij + lkl;
    if (lkl == 4) return 4;
    if (order <= 3) return lkl == 1 ? 24 : 32;
    if (order <= 5) return 16;
    if (order <= 7) return 8;
    return 4;
}

int md_j_unrolled_filtered(MDMatrix *jk, MDBoundsInfo *bounds,
                           float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                           const float *bounds_ij, const float *bounds_kl);

/**
 * Launch both mixed-precision grids. Their complementary tile tests avoid building separate work
 * lists for the two kernels. A precision passes when the target bound times the source
 * estimate is strictly below one in both directions.
 *
 * Without ffloat, filtered FP64 handles all tiles that fail the FP32 test.
 * The three-tier path uses the following dispatch.
 *
 * @verbatim
 * FP32 passes    supports_ffloat && ffloat passes    Kernel and arithmetic
 * yes            any                                fp32_multi, FP32
 * no             yes                                ffloat_fallback, ffloat
 * no             no                                 ffloat_fallback, FP64
 * @endverbatim
 *
 * @param[in,out] jk         Density and Boys inputs with J accumulated into jk.vj.
 * @param[in]     bounds     Active pair ranges, geometry, tile maxima and log cutoff.
 * @param[in]     q_cond_ij  Per-pair ij log bounds for the path without tile maxima.
 * @param[in]     q_cond_kl  Per-pair kl log bounds for the path without tile maxima.
 * @param[in]     stream     CUDA stream for asynchronous launches.
 * @param[in]     dm32       Hermite density stored as interleaved high and low FP32 words.
 * @param[in]     bounds_ij  [ij tiles,3] Target and cumulative FP32 and ffloat source bounds.
 * @param[in]     bounds_kl  [kl tiles,3] Same columns as bounds_ij for the kl bucket.
 * @param[in]     use_ffloat Use the three-tier fallback. Otherwise run filtered native FP64.
 * @return One to tell the dispatcher that this task was submitted.
 */
template<int LIJ, int LKL, int TILEY>
static int launch_md_j(MDMatrix *jk, MDBoundsInfo *bounds,
                       float *q_cond_ij, float *q_cond_kl,
                       cudaStream_t stream,
                       const float *dm32, const float *bounds_ij, const float *bounds_kl, bool use_ffloat)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int kl = TILEY * N;
    constexpr int reduction = ij_reduction_width[LIJ] * N * N;
    auto threads = make_block(N, N);
    // The fallback visits one ij tile and TILEY kl tiles per block.
    // Its final ij reduction can overwrite both pair caches and traces.
    constexpr int cache = fp64_pair_slots<LIJ, LKL> * (kl + N);
    constexpr int ij_trace = use_polynomial<LIJ, LKL> && LIJ == 3 ? 3 * N : 0;
    constexpr int kl_trace = use_polynomial<LIJ, LKL> && LKL == 3 ? 3 * kl : 0;
    constexpr int bytes = std::max(cache + ij_trace + kl_trace, reduction) * sizeof(double);
    if (use_ffloat) {
        auto fallback_blocks = md_j_grid((bounds->npairs_ij + N - 1) / N, (bounds->npairs_kl + kl - 1) / kl);
        LAUNCH_KERNEL((md_j_ffloat_fallback_kernel<LIJ, LKL, TILEY>), fallback_blocks, threads, bytes, stream,
                      *jk, *bounds, dm32, bounds_ij, bounds_kl);
    } else {
        // The native FP64 grid owns every surviving non-FP32 tile.
        if (!md_j_unrolled_filtered(jk, bounds, q_cond_ij, q_cond_kl, stream, bounds_ij, bounds_kl)) return 0;
    }

    // FP32 uses its own kl batch width. Keep Dkl and padded Jkl across
    // ij visits to amortize loads and atomic adds. Count shared memory in
    // doubles, rounding float arrays up to whole slots. The 120 metadata
    // slots match md_j_fp32_multi_kernel. Only ij staging and reduction
    // share scratch space, with Dij held in registers for LIJ <= 3.
    constexpr int tile = fp32_kl_batches(LIJ, LKL);
    constexpr int width = tile * N;
    constexpr int vj_stride = (width & ~31) + 34;
    constexpr int f_persist_doubles = (nf3(LKL) * (width + vj_stride) + 1) / 2;
    constexpr int persist_doubles = 4 * width + 120 + f_persist_doubles;
    constexpr int stage_ij_doubles = 4 * N + (LIJ <= 3 ? 0 : (nf3(LIJ) * N + 1) / 2);
    constexpr int red_ij_doubles = ((ij_reduction_width[LIJ] <= 8 ? ij_reduction_width[LIJ] : 8) * N * N) / 2;
    constexpr int scratch_doubles = stage_ij_doubles > red_ij_doubles ? stage_ij_doubles : red_ij_doubles;
    constexpr int short_bytes = (persist_doubles + scratch_doubles) * sizeof(double);
    static_assert(short_bytes <= 48 * 1024, "FP32 multi-tile kernel exceeds 48KB default shared memory");

    // See the FP64 launch_md_j for the 864-block parallelism target.
    // Here the cap uses the FP32 tile count, even when fallback TILEY == 1.
    // Without tile maxima pick_tx always returns one.
    auto pick_tx = [&](int max_t) {
        if (!bounds->q_tile_ij_max || max_t <= 1) return 1;
        int ntiles_ij = (bounds->npairs_ij + 15) >> 4;
        int ny = (bounds->npairs_kl + width - 1) / width;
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
    constexpr int max_tx = (tile <= 4 || LIJ >= 5) ? 8 : 32;
    int rt_tilex = pick_tx(max_tx);
    int bsize_ij = rt_tilex * N;
    auto blocks = md_j_grid((bounds->npairs_ij + bsize_ij - 1) / bsize_ij, (bounds->npairs_kl + width - 1) / width);
    LAUNCH_KERNEL((md_j_fp32_multi_kernel<LIJ, LKL, tile>), blocks, threads, short_bytes, stream,
                  *jk, *bounds, q_cond_ij, q_cond_kl, dm32, bounds_ij, bounds_kl, rt_tilex);
    return 1;
}

/**
 * Dispatch by Hermite orders. The kernels use the precision bounds to select arithmetic separately
 * for each surviving tile pair.
 *
 * @param[in,out] jk         Density and Boys inputs with J accumulated into jk.vj.
 * @param[in]     bounds     Active pair ranges, geometry, tile maxima and log cutoff.
 * @param[in]     q_cond_ij  Per-pair ij log bounds for the path without tile maxima.
 * @param[in]     q_cond_kl  Per-pair kl log bounds for the path without tile maxima.
 * @param[in]     stream     CUDA stream for asynchronous launches.
 * @param[in]     dm32       Hermite density stored as interleaved high and low FP32 words.
 * @param[in]     bounds_ij  [ij tiles,3] Target and cumulative FP32 and ffloat source bounds.
 * @param[in]     bounds_kl  [kl tiles,3] Same columns as bounds_ij for the kl bucket.
 * @param[in]     use_ffloat Use the three-tier fallback. Otherwise run filtered native FP64.
 * @return One when a specialization was dispatched, zero to use the general kernel.
 */
int md_j_mixed_unrolled(MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl,
                  cudaStream_t stream,
                  const float *dm32, const float *bounds_ij, const float *bounds_kl, bool use_ffloat)
{
#define LAUNCH(I, K, T) case I*11+K: return launch_md_j<I, K, T>(jk, bounds, q_cond_ij, q_cond_kl, stream, dm32, bounds_ij, bounds_kl, use_ffloat)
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

/**
 * Estimate precision costs per 16-pair tile and split density coefficients during the same read.
 * Ignore orders above six, handled by the general kernel.
 *
 * Bound one direction of a tile by max(target) * sum(source). inv_sqrt_2p scales a derivative and
 * pair_scale splits the prefactor between pairs. These bounds include the absolute Hermite terms
 * up to combined order 9.
 *
 * @param[out] tile_bounds     [ntiles,3] Target maximum and FP32 and ffloat source estimates.
 * @param[in]  envs            Sorted shell data and device pointers to basis parameters.
 * @param[in]  pair_mapping    Shell pair ids in compact order, encoded as i*nbas+j.
 * @param[in]  pair_loc        Cumulative Hermite counts for the orbital pairs.
 * @param[in]  dm_xyz          FP64 density in component-major order within each pair group.
 * @param[in]  scaled_ao_norm  AO norm / j_tol for each shell
 * @param[in]  pair_groups     One descriptor per order with pair and tile offsets.
 * @param[out] dm_ffloat       Split density in dm_xyz order for groups through order six.
 */
__global__ static
void md_j_pair_norm(double *tile_bounds, RysIntEnvVars envs, int *pair_mapping,
                    const int *pair_loc, const double *dm_xyz, const double *scaled_ao_norm,
                    const MDPairGroup *pair_groups, ffloat *dm_ffloat)
{
    setup_context();
    const MDPairGroup &group = pair_groups[blockIdx_y];
    int npairs = group.count;
    int lij = group.li + group.lj;
    int pair_idx = global_x;
    if (pair_idx >= ((npairs+15) & ~15) || lij > 6) return;
    pair_mapping += group.pair0;
    pair_loc += group.pair0;
    tile_bounds += group.tile0*3;
    double q_cond = 0., qd = 0.;
    if (pair_idx < npairs) {
        int shell_pair = pair_mapping[pair_idx];
        int ish = shell_pair / envs.nbas, jsh = shell_pair % envs.nbas;
        const int *bas_i = envs.bas + ish*BAS_SLOTS;
        const int *bas_j = envs.bas + jsh*BAS_SLOTS;
        int li = bas_i[ANG_OF], lj = bas_j[ANG_OF];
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
    double qd_sq = isfinite(qd) ? (fmin(qd, 1e100) * fmin(qd, 1e100)) : INFINITY;
#pragma unroll
    for (int stride = 8; stride; stride >>= 1) {
        q_cond = fmax(q_cond, __shfl_down_sync(mask, q_cond, stride, 16));
        qd_sq += __shfl_down_sync(mask, qd_sq, stride, 16);
    }
    qd = sqrt(qd_sq);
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
        // Higham probabilistic roundoff (~1.6*sqrt(E[i,j])*u = E[i,j]*u / 6.5).
        constexpr double fp32_coeff[] = {16.54, 19.31, 22.54, 26.38, 28.69, 31.92, 36.23};
        // ffloat uses the absolute sum of residual errors in units of
        // u^2, maximized over i <= 5 and i+j <= 8. Order 6 never uses this path.
        // Keep the existing estimates where they cover sequential ffloat
        // addition. For a product with low word bounded by L*u times the
        // absolute term, the next addition costs (2*L+1)*u^2 and raises L
        // by one. The 56-term order-5 dot at i=3 starts at L=26 and costs
        // 719 + 55*(2*26+55) = 6604 including recurrence and product errors.
        constexpr double ffloat_coeff[] = {382.54, 604.97, 1078., 2068., 3896.225, 6604.};
        tile_bounds[pair_idx/16*3] = q_cond;
        tile_bounds[pair_idx/16*3+1] = lij <= 6
                ? qd * (fp32_coeff[lij] * fp32_roundoff) : 0.;
        tile_bounds[pair_idx/16*3+2] = lij <= 5
                ? qd * (ffloat_coeff[lij] * fp32_roundoff*fp32_roundoff) : 0.;
    }
}

/**
 * Prepare tile bounds and split densities before choosing the arithmetic for each interaction.
 *
 * @param[out] tile_bounds     [ntiles,3] Target maximum and FP32 and ffloat source estimates.
 * @param[in]  envs            Sorted shell data and device pointers to basis parameters.
 * @param[in]  pair_mapping    Shell pair ids in compact order, encoded as i*nbas+j.
 * @param[in]  pair_loc        Cumulative Hermite counts for the orbital pairs.
 * @param[in]  dm_xyz          FP64 density in component-major order within each pair group.
 * @param[in]  scaled_ao_norm  Per-shell AO norm scaled for the requested J tolerance.
 * @param[in]  pair_groups     One descriptor per order with pair and tile offsets.
 * @param[in]  n_groups        Number of pair group descriptors.
 * @param[in]  max_pairs       Largest pair count among the groups, used to size the grid.
 * @param[in]  stream          CUDA stream for asynchronous launches.
 * @param[out] dm_ffloat       Split density in dm_xyz order for groups through order six.
 * @return Zero on success, nonzero on a CUDA launch error.
 */
extern "C" int MD_j_pair_norm(double *tile_bounds, RysIntEnvVars *envs, int *pair_mapping,
                              const int *pair_loc, const double *dm_xyz, const double *scaled_ao_norm,
                              const MDPairGroup *pair_groups, int n_groups, int max_pairs,
                              cudaStream_t stream, ffloat *dm_ffloat)
{
    auto blocks = make_grid((max_pairs+255)/256, n_groups);
    auto threads = make_block(256);
    LAUNCH_KERNEL(md_j_pair_norm, blocks, threads, 0, stream,
                  tile_bounds, *envs, pair_mapping, pair_loc, dm_xyz, scaled_ao_norm,
                  pair_groups, dm_ffloat);
    return cudaGetLastError() != cudaSuccess;
}

/**
 * Scan the first N lanes with all lanes participating in the shuffles.
 *
 * For N = 8, the last participating lane holds the sum. A dash marks an unused result.
 *
 * @verbatim
 *   input                1   2   3   4   5   6   7   8
 *   warp_prefix_cumsum   1   3   6  10  15  21  28  36
 *   reduce               36   -   -   -   -   -   -   -
 * @endverbatim
 *
 * @param[in] x     Local contribution.
 * @param[in] lane  Zero-based lane within the warp.
 * @return Inclusive sum through this lane for lane < N.
 */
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

/**
 * Scan both error estimates in one block and carry the totals to the next chunk.
 *
 * For example, one column scanned in chunks of four gives the following totals.
 *
 * @verbatim
 *   input       prior total    cumulative sums    new total
 *   1  2  3  4       0           1   3   6  10        10
 *   5  6  7  8      10          15  21  28  36        36
 * @endverbatim
 *
 * @param[in,out] fp32          Squared FP32 estimate replaced by its inclusive prefix sum.
 * @param[in,out] ffloat_qd     Squared ffloat estimate replaced by its inclusive prefix sum.
 * @param[in,out] fp32_total    Running sum of squared FP32 estimates across chunks.
 * @param[in,out] ffloat_total  Running sum of squared ffloat estimates across chunks.
 */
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

/**
 * Assign precision thresholds in source-strength order, then store the results in the original
 * tile order for direct lookup by both grids.
 *
 * Scan in increasing FP32 error order. For both precisions, estimate the cumulative
 * error through each source tile by adding independent tile errors in quadrature.
 * Test FP32 first, then ffloat when enabled. Each must fit 80% of j_tol in both
 * contraction directions. The remaining 20% is reserved for integral screening.
 *
 * @param[out] bounds           [ntiles,3] Scaled target and two cumulative source estimates.
 * @param[in]  tile_bounds      [ntiles,3] Target bound and FP32 and ffloat source estimates.
 * @param[in]  sorted_tile_ids  Tile indices sorted by increasing FP32 source estimate.
 * @param[in]  ntiles           Number of 16-pair tiles in eligible groups.
 */
__global__ static
void md_j_fp32_bounds_kernel(float *bounds, const double *tile_bounds,
                             const int64_t *sorted_tile_ids, int ntiles)
{
    setup_context();
    double fp32_total = 0.;
    double ffloat_total = 0.;
    for (int start = 0; start < ntiles; start += PRECISION_SCAN_THREADS) {
        int pos = start + threadIdx_x;
        int offset = 0;
        double fp32 = 0;
        double ffloat_qd = 0;
        if (pos < ntiles) {
            offset = 3*sorted_tile_ids[pos];
            fp32 = tile_bounds[offset+1] * tile_bounds[offset+1];
            ffloat_qd = tile_bounds[offset+2] * tile_bounds[offset+2];
        }
        block_cumsum(fp32, ffloat_qd, fp32_total, ffloat_total);
        if (pos < ntiles) {
            // q_cond already includes 1/j_tol. Both kernels compare the product to 1.
            bounds[offset] = float(tile_bounds[offset] / 0.8);
            bounds[offset+1] = float(sqrt(fp32));
            bounds[offset+2] = float(sqrt(ffloat_qd));
        }
    }
}

/**
 * Convert per-tile error estimates to the three factors used in the two directional precision
 * tests.
 *
 * @param[out] out              [count,3] Precision factors in original tile order.
 * @param[in]  tile_bounds      [count,3] FP64 estimates from MD_j_pair_norm.
 * @param[in]  sorted_tile_ids  Tile indices sorted by increasing FP32 source estimate.
 * @param[in]  count            Number of tiles in the scan.
 * @param[in]  stream           CUDA stream for asynchronous launches.
 * @return Zero on success, nonzero on a CUDA launch error.
 */
extern "C" int MD_j_precision_bounds(float *out, const double *tile_bounds,
                                     const int64_t *sorted_tile_ids, int count, cudaStream_t stream)
{
    auto blocks = make_grid(1);
    auto threads = make_block(PRECISION_SCAN_THREADS);
    LAUNCH_KERNEL(md_j_fp32_bounds_kernel, blocks, threads, 0, stream,
                  out, tile_bounds, sorted_tile_ids, count);
    return cudaGetLastError() != cudaSuccess;
}
