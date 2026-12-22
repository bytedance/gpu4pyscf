#include <algorithm>
#include "gvhf-md/boys_mixed.cuh"
#include "gvhf-md/md_j_1dm_sep.cuh"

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
    // Warp-uniform asymptotic far-field fast-path (err < 1e-8, well below FP32 eps).
    // Guard rr > 1e-2 for M >= 5 to prevent FP32 overflow in inv_rr^M * scale.
    constexpr float T_ASYMP_F32[10] = {
        17.f, 20.f, 23.f, 25.f, 28.f, 30.f, 32.f, 34.f, 36.f, 38.f
    };
    if (__all_sync(~lane_mask_t(0), rr > T_ASYMP_F32[M] * (p2 + q2) && (M <= 4 || rr > 1e-2f))) {
        constexpr float scale = float(1U << fp32_boys_shift(M));
        float inv_r = rsqrtf(rr);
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

__device__ static inline void stage_single_soa(double *r, int stride, const double *pdata,
                                               int npairs, int i,
                                               double ox, double oy, double oz, double scale)
{
    double o[3] = {ox, oy, oz};
    if (i >= npairs) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            ffloat x = double_to_ffloat_fast(2e5 - o[d]);
            r[d*stride] = __hiloint2double(__float_as_int(x.hi), __float_as_int(x.lo));
        }
        r[3*stride] = __hiloint2double(__float_as_int(1.f), __float_as_int(0.f));
        return;
    }
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        ffloat x = double_to_ffloat_fast(pdata[(size_t)d * npairs + i] - o[d]);
        r[d*stride] = __hiloint2double(__float_as_int(x.hi), __float_as_int(x.lo));
    }
    float p2 = double_to_ffloat_fast(pdata[(size_t)3 * npairs + i]).hi;
    float p3 = double_to_ffloat_fast(pdata[(size_t)4 * npairs + i] * scale).hi;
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

__device__ static inline void stage_pair_soa(double *out, int stride, const double *pdata, int npairs, int i)
{
    if (i >= npairs) {
        out[0] = out[stride] = out[2*stride] = 2e5;
        out[3*stride] = 1.;
        out[4*stride] = 0.;
        return;
    }
#pragma unroll
    for (int j = 0; j < 5; ++j) out[j*stride] = pdata[(size_t)j * npairs + i];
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
__host__ __device__ static constexpr int register_limit(int lij, int lkl, bool fp32_only)
{
    int order = lij + lkl;
    if (order <= 2) return 128;
    if (fp32_only && (order <= 4 || (lij <= 3 && lkl <= 3))) return 128;
    return 255;
}

// Dedicated multi-tile FP32_ONLY kernel with CTA-persistent Rq2/dkl_sh/vj_kl_sh,
// 8-warp row_active_mask skipping, SHM dij_sh staging, and coalesced epilogue flush.
template<int LIJ, int LKL, int TILEY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(register_limit(LIJ, LKL, true)) static
#else
__global__ static
#endif
void md_j_fp32_multi_kernel(MDMatrix jk, MDBoundsInfo bounds,
                            float *q_cond_ij, float *q_cond_kl,
                            const float *dm32, const float *wi, const float *wk,
                            const double *gi, const double *gk, int rt_tilex)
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
    //   meta     : 88 doubles (sh_kl_mask[32], sh_ctrl[2], sh_origin[3], sh_q_kl/sh_qd_kl/sh_wk0/sh_wk1)
    //   dkl_sh   : nf3(LKL)*KL floats
    //   vj_kl_sh : nf3(LKL)*VJ_STRIDE floats
    double2 *Rq2 = reinterpret_cast<double2 *>(shm_d);
    float4 *Rq_f4 = reinterpret_cast<float4 *>(shm_d);                    // ultra-weak fast-path: KL float4s (2*KL doubles)
    float *Rq_p3 = reinterpret_cast<float *>(shm_d + 2 * KL);             // ultra-weak fast-path: KL floats
    double *meta_base = shm_d + 4 * KL;
    uint32_t *sh_kl_mask = reinterpret_cast<uint32_t *>(meta_base);       // 32 uint32s = 16 doubles
    uint32_t *sh_vkl_mask = sh_kl_mask + 32;                              // 32 uint32s = 16 doubles
    uint32_t *sh_vij_mask = sh_vkl_mask + 32;                             // 32 uint32s = 16 doubles
    uint32_t *sh_ctrl = sh_vij_mask + 32;                                 // [0]=row, [1]=ukl, [2]=uvkl, [3]=need_hilo
    double *sh_origin = meta_base + 50;                                   // 3 doubles
    float *sh_q_kl = reinterpret_cast<float *>(meta_base + 54);           // 32 floats
    float *sh_qd_kl = sh_q_kl + 32;                                       // 32 floats
    float *sh_wk0 = sh_qd_kl + 32;                                        // 32 floats
    float *sh_wk1 = sh_wk0 + 32;                                          // 32 floats (ends at meta_base + 118)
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
        sh_wk0[tid] = v ? wk[(kl_block * TILEY + tid) * 3 + 0] : 0.f;
        sh_wk1[tid] = v ? wk[(kl_block * TILEY + tid) * 3 + 1] : 0.f;
    }
    if (tid == 0 && bounds.pdata_kl) {
        int ref0 = kl0 < bounds.npairs_kl ? kl0 : 0;
        sh_origin[0] = bounds.pdata_kl[(size_t)0 * bounds.npairs_kl + ref0];
        sh_origin[1] = bounds.pdata_kl[(size_t)1 * bounds.npairs_kl + ref0];
        sh_origin[2] = bounds.pdata_kl[(size_t)2 * bounds.npairs_kl + ref0];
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
            float wi0 = wi[tile_ij * 3 + 0];
            float wi1 = wi[tile_ij * 3 + 1];
            int kl_start = kl0 + lane * N;
            bool keep = (lane < TILEY) && (kl_start < bounds.npairs_kl) && !(same && ij_start < kl_start);
            bool kv = false, iv = false, hilo = false;
            if (keep) {
                float a = qdij + sh_q_kl[lane];
                float b = sh_qd_kl[lane] + qij;
                float p_ik = wi0 * sh_wk1[lane];
                float p_ki = sh_wk0[lane] * wi1;
                keep = !(a < bounds.cutoff && b < bounds.cutoff) && (p_ik < 1.f && p_ki < 1.f);
                if (keep) {
                    kv = (a >= dir_cut);
                    iv = (b >= dir_cut);
                    if (!kv && !iv) { kv = true; iv = true; }
                    hilo = (p_ik >= 1e-2f || p_ki >= 1e-2f);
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
    bool cta_uweak = bounds.pdata_kl && bounds.pdata_ij && (sh_ctrl[3] == 0u);

    double ox = bounds.pdata_kl ? sh_origin[0] : 0.;
    double oy = bounds.pdata_kl ? sh_origin[1] : 0.;
    double oz = bounds.pdata_kl ? sh_origin[2] : 0.;
    const double *legacy_origin = (!bounds.pdata_kl && gi) ? (gi + (ij_cta0 / 16) * 80 + (ij_cta0 % 16)) : nullptr;
    const ffloat *dens = reinterpret_cast<const ffloat *>(dm32);
    int kl_base = bounds.pair_kl_loc[0];

    for (int i = tid; i < KL; i += N * N) {
        if (union_kl & (1u << (i / N))) {
            int idx_kl = kl0 + i;
            bool valid_kl = idx_kl < bounds.npairs_kl;
            if (cta_uweak) {
                if (valid_kl) {
                    float qx = (float)(bounds.pdata_kl[(size_t)0 * bounds.npairs_kl + idx_kl] - ox);
                    float qy = (float)(bounds.pdata_kl[(size_t)1 * bounds.npairs_kl + idx_kl] - oy);
                    float qz = (float)(bounds.pdata_kl[(size_t)2 * bounds.npairs_kl + idx_kl] - oz);
                    float q2 = (float)(bounds.pdata_kl[(size_t)3 * bounds.npairs_kl + idx_kl]);
                    float q3 = (float)(bounds.pdata_kl[(size_t)4 * bounds.npairs_kl + idx_kl]);
                    Rq_f4[i] = make_float4(qx, qy, qz, q2);
                    Rq_p3[i] = q3;
                } else {
                    Rq_f4[i] = make_float4((float)(2e5 - ox), (float)(2e5 - oy), (float)(2e5 - oz), 1.f);
                    Rq_p3[i] = 0.f;
                }
            } else {
                double tmp[4];
                if (bounds.pdata_kl) {
                    stage_single_soa(tmp, 1, bounds.pdata_kl, bounds.npairs_kl, idx_kl, ox, oy, oz, 1.);
                } else {
                    stage_single(tmp, 1, gk, idx_kl, legacy_origin, 1.);
                }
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
    constexpr bool dir_capable = fp32_poly || (LIJ >= 5);

    for (int ti = 0; ti < rt_tilex; ++ti) {
        if (!(row_mask & (1u << ti))) continue;
        int ij0 = ij_cta0 + ti * N;
        int task_ij = ij0 + tx;
        bool valid_ij = task_ij < bounds.npairs_ij;
        int ij_loc = ij_base + (valid_ij ? task_ij : ij0);
        uint32_t vkl_m_ti = sh_vkl_mask[ti];
        uint32_t vij_m_ti = sh_vij_mask[ti];

        double *Rp = scratch_d;
        float *Rp_uw = reinterpret_cast<float *>(scratch_d);
        float *dij_sh = reinterpret_cast<float *>(Rp + 4 * N);
        if (ty == 0) {
            if (cta_uweak) {
                if (valid_ij) {
                    Rp_uw[tx + 0 * N] = (float)(bounds.pdata_ij[(size_t)0 * bounds.npairs_ij + task_ij] - ox);
                    Rp_uw[tx + 1 * N] = (float)(bounds.pdata_ij[(size_t)1 * bounds.npairs_ij + task_ij] - oy);
                    Rp_uw[tx + 2 * N] = (float)(bounds.pdata_ij[(size_t)2 * bounds.npairs_ij + task_ij] - oz);
                    Rp_uw[tx + 3 * N] = (float)(bounds.pdata_ij[(size_t)3 * bounds.npairs_ij + task_ij]);
                    Rp_uw[tx + 4 * N] = (float)(bounds.pdata_ij[(size_t)4 * bounds.npairs_ij + task_ij] * PI_FAC);
                } else {
                    Rp_uw[tx + 0 * N] = (float)(2e5 - ox);
                    Rp_uw[tx + 1 * N] = (float)(2e5 - oy);
                    Rp_uw[tx + 2 * N] = (float)(2e5 - oz);
                    Rp_uw[tx + 3 * N] = 1.f;
                    Rp_uw[tx + 4 * N] = 0.f;
                }
            } else if (bounds.pdata_ij) {
                stage_single_soa(Rp + tx, N, bounds.pdata_ij, bounds.npairs_ij, task_ij, ox, oy, oz, PI_FAC);
            } else {
                stage_single(Rp + tx, N, gi, task_ij, legacy_origin, PI_FAC);
            }
        }
        if constexpr (!reuse) {
            if (vkl_m_ti != 0u || !dir_capable) {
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
            if (vkl_m_ti != 0u || !dir_capable) {
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i)
                    dij0[i] = valid_ij ? dens[ij_loc + i * bounds.npairs_ij].hi : 0.f;
            }
        }
        double rp_x = 0., rp_y = 0., rp_z = 0.;
        float uw_px = 0.f, uw_py = 0.f, uw_pz = 0.f, rp_p2 = 0.f, rp_p3 = 0.f;
        if (cta_uweak) {
            uw_px = Rp_uw[tx + 0 * N];
            uw_py = Rp_uw[tx + 1 * N];
            uw_pz = Rp_uw[tx + 2 * N];
            rp_p2 = Rp_uw[tx + 3 * N];
            rp_p3 = Rp_uw[tx + 4 * N];
        } else {
            rp_x = Rp[tx];
            rp_y = Rp[tx + N];
            rp_z = Rp[tx + 2 * N];
            double rp3 = Rp[tx + 3 * N];
            rp_p2 = __int_as_float(__double2hiint(rp3));
            rp_p3 = __int_as_float(__double2loint(rp3));
        }

        if constexpr (LIJ >= 5 && LKL >= 3) {
            // Two-pass zero-spill FP32 separable contraction for (5,3), (5,4), (6,3):
            // Pass 1 (ij -> kl) holds 0 vj_ij registers; Pass 2 (kl -> ij) holds <= 28 vj_ij registers.
            {
                uint32_t act1 = vkl_m_ti;
#pragma unroll 1
                for (int batch = 0; batch < TILEY && act1; ++batch, act1 >>= 1) {
                    if (!(act1 & 1u)) continue;
                    int task_kl = kl0 + batch * N + ty;
                    int j = batch * N + ty;
                    float xx, yy, zz, q2, fp32_fac;
                    if (cta_uweak) {
                        float4 q = Rq_f4[j];
                        xx = uw_px - q.x; yy = uw_py - q.y; zz = uw_pz - q.z;
                        q2 = q.w; fp32_fac = rp_p3 * Rq_p3[j];
                    } else {
                        double2 q01 = Rq2[2 * j + 0]; double2 q23 = Rq2[2 * j + 1];
                        fp32_fac = rp_p3 * __int_as_float(__double2loint(q23.y));
                        xx = center_difference(rp_x, q01.x);
                        yy = center_difference(rp_y, q01.y);
                        zz = center_difference(rp_z, q23.x);
                        q2 = __int_as_float(__double2hiint(q23.y));
                    }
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
            auto run_p2_f32 = [&](auto tmin_ic, auto tmax_ic, auto istart_ic, auto ilen_ic) {
                constexpr int T_MIN_S = decltype(tmin_ic)::value;
                constexpr int T_MAX_S = decltype(tmax_ic)::value;
                constexpr int I_START_S = decltype(istart_ic)::value;
                constexpr int I_LEN_S = decltype(ilen_ic)::value;
                float vij_s[I_LEN_S] = {};
                uint32_t act2 = vij_m_ti;
#pragma unroll 1
                for (int batch = 0; batch < TILEY && act2; ++batch, act2 >>= 1) {
                    if (!(act2 & 1u)) continue;
                    int task_kl = kl0 + batch * N + ty;
                    int j = batch * N + ty;
                    float xx, yy, zz, q2, fp32_fac;
                    if (cta_uweak) {
                        float4 q = Rq_f4[j];
                        xx = uw_px - q.x; yy = uw_py - q.y; zz = uw_pz - q.z;
                        q2 = q.w; fp32_fac = rp_p3 * Rq_p3[j];
                    } else {
                        double2 q01 = Rq2[2 * j + 0]; double2 q23 = Rq2[2 * j + 1];
                        fp32_fac = rp_p3 * __int_as_float(__double2loint(q23.y));
                        xx = center_difference(rp_x, q01.x);
                        yy = center_difference(rp_y, q01.y);
                        zz = center_difference(rp_z, q23.x);
                        q2 = __int_as_float(__double2hiint(q23.y));
                    }
                    if (same && task_ij <= task_kl) fp32_fac *= task_ij < task_kl ? 0.f : .5f;
                    float ff[M + 1];
                    boys_fp32<M>(jk.boys[M], ff, rp_p2, q2, xx * xx + yy * yy + zz * zz, fp32_fac);
                    if (ff[0] == 0.f) { xx = 0.f; yy = 0.f; zz = 0.f; }
                    md_sep1d::pass2_slice_sep1d_f32<LIJ, LKL, T_MIN_S, T_MAX_S, I_START_S, I_LEN_S>(
                        vij_s, dkl_sh + j, KL, ff, xx, yy, zz);
                }
                constexpr int B = 8;
#pragma unroll
                for (int i = 0; i < I_LEN_S; i += B) {
                    __syncthreads();
#pragma unroll
                    for (int rj = 0; rj < B && i + rj < I_LEN_S; ++rj) {
                        sbuf[ty * N + (tx ^ ty) + rj * N * N] = vij_s[i + rj];
                    }
                    __syncthreads();
                    float v[B] = {};
#pragma unroll
                    for (int rj = 0; rj < B && i + rj < I_LEN_S; ++rj) {
                        v[rj] = sbuf[tx * N + (tx ^ ty) + rj * N * N];
                    }
                    reduce_row_f32<B, shift_f32>(jk.vj + loc + (I_START_S + i) * bounds.npairs_ij, v, I_LEN_S - i, valid_out, bounds.npairs_ij);
                }
            };
            if constexpr (LIJ == 5) {
                run_p2_f32(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::integral_constant<int,  0>{}, std::integral_constant<int, 21>{});
                run_p2_f32(std::integral_constant<int, 1>{}, std::integral_constant<int, 5>{}, std::integral_constant<int, 21>{}, std::integral_constant<int, 35>{});
            } else {
                run_p2_f32(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::integral_constant<int,  0>{}, std::integral_constant<int, 28>{});
                run_p2_f32(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 28>{}, std::integral_constant<int, 21>{});
                run_p2_f32(std::integral_constant<int, 2>{}, std::integral_constant<int, 6>{}, std::integral_constant<int, 49>{}, std::integral_constant<int, 35>{});
            }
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
                float xx, yy, zz, q2, fp32_fac;
                if (cta_uweak) {
                    float4 q = Rq_f4[j];
                    xx = uw_px - q.x;
                    yy = uw_py - q.y;
                    zz = uw_pz - q.z;
                    q2 = q.w;
                    fp32_fac = rp_p3 * Rq_p3[j];
                } else {
                    double2 q01 = Rq2[2 * j + 0];
                    double2 q23 = Rq2[2 * j + 1];
                    fp32_fac = rp_p3 * __int_as_float(__double2loint(q23.y));
                    xx = center_difference(rp_x, q01.x);
                    yy = center_difference(rp_y, q01.y);
                    zz = center_difference(rp_z, q23.x);
                    q2 = __int_as_float(__double2hiint(q23.y));
                }
                if (same && task_ij <= task_kl) fp32_fac *= task_ij < task_kl ? 0.f : .5f;
                float ff[M + 1];
                boys_fp32<M>(jk.boys[M], ff, rp_p2, q2, xx * xx + yy * yy + zz * zz, fp32_fac);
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
                }
                if (do_vkl || !dir_capable) {
                    reduce_kl_shm<LKL, float>(vj_kl_sh, j, VJ_STRIDE, vkl);
                }
            }

            if (vij_m_ti != 0u || !dir_capable) {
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
    uint32_t flush_mask = dir_capable ? union_vkl : union_kl;
    for (int j = tid; j < KL; j += N * N) {
        if ((flush_mask & (1u << (j / N))) && (kl0 + j < bounds.npairs_kl)) {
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

// Non-FP32 ffloat fallback kernel (used only on 1:32/1:64 consumer GPUs).
template<int LIJ, int LKL, int TILEY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(register_limit(LIJ, LKL, false)) static
#else
__global__ static
#endif
void md_j_ffloat_fallback_kernel(MDMatrix jk, MDBoundsInfo bounds,
                          float *q_cond_ij, float *q_cond_kl,
                          const float *dm32, const float *wi, const float *wk,
                          const double *gi, const double *gk)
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
    if (!bounds.q_tile_ij_max && q_cond_ij[ij0] + q_cond_kl[kl0] < bounds.cutoff) {
        return;
    }
    constexpr bool enable_ffloat = supports_ffloat<LIJ, LKL>;
    using Mask = std::conditional_t<(TILEY <= WARP_SIZE), lane_mask_t, uint64_t>;
    Mask active = 0, ffloat_mask = 0;
#pragma unroll
    for (int off = 0; off < TILEY; off += WARP_SIZE) {
        int batch = off + tid % WARP_SIZE;
        int start = kl0 + batch * N;
        bool keep = batch < TILEY && start < bounds.npairs_kl && !(same && ij0 < start);
        bool use_fp32 = false, use_ff = false;
        if (keep) {
            float qij = bounds.q_tile_ij_max ? bounds.q_tile_ij_max[blockIdx_x] : q_cond_ij[ij0];
            float qkl = bounds.q_tile_kl_max ? bounds.q_tile_kl_max[kl_block * TILEY + batch] : q_cond_kl[start];
            float a = bounds.qd_ij_max[blockIdx_x] + qkl;
            float b = bounds.qd_kl_max[kl_block * TILEY + batch] + qij;
            keep = !(a < bounds.cutoff && b < bounds.cutoff);
            const float *ijp = wi + blockIdx_x * 3;
            const float *klp = wk + (kl_block * TILEY + batch) * 3;
            use_fp32 = ijp[0] * klp[1] < 1.f && klp[0] * ijp[1] < 1.f;
            if constexpr (enable_ffloat) {
                use_ff = ijp[0] * klp[2] < 1.f && klp[0] * ijp[2] < 1.f;
            }
        }
        if (enable_ffloat)
            ffloat_mask |= (Mask)__ballot_sync(~lane_mask_t(0), use_ff) << off;
        keep &= !use_fp32;
        lane_mask_t mask = __ballot_sync(~lane_mask_t(0), keep);
        active |= (Mask)mask << off;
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
            if (bounds.pdata_kl) {
                stage_pair_soa(Rq + i, KL, bounds.pdata_kl, bounds.npairs_kl, kl0 + i);
            } else {
                stage_pair(Rq + i, KL, kl0 + i, gk);
            }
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
        if (bounds.pdata_ij) {
            stage_pair_soa(Rp + tx, N, bounds.pdata_ij, bounds.npairs_ij, task_ij);
        } else {
            stage_pair(Rp + tx, N, task_ij, gi);
        }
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

static constexpr int fp32_kl_batches(int lij, int lkl)
{
    int order = lij + lkl;
    if (lkl == 4) return 4;
    if (order <= 3) return lkl == 1 ? 24 : 32;
    if (order <= 5) return 16;
    if (order <= 7) return 8;
    return 4;
}

int md_j_unrolled(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                  const float *wi = nullptr, const float *wk = nullptr,
                  const double *gi = nullptr, const double *gk = nullptr);

template<int LIJ, int LKL, int TILEY>
static int launch_md_j(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                       float *q_cond_ij, float *q_cond_kl,
                       cudaStream_t stream_f64, cudaStream_t stream_f32,
                       const float *dm32, const float *wi, const float *wk,
                       const double *gi, const double *gk, bool use_ffloat)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int kl = TILEY * N;
    constexpr int reduction = ij_reduction_width[LIJ] * N * N;
    auto threads = make_block(N, N);
    if (use_ffloat) {
        constexpr int cache = fp64_pair_slots<LIJ, LKL> * (kl + N);
        constexpr int ij_trace = use_polynomial<LIJ, LKL> && LIJ == 3 ? 3 * N : 0;
        constexpr int kl_trace = use_polynomial<LIJ, LKL> && LKL == 3 ? 3 * kl : 0;
        constexpr int bytes = std::max(cache + ij_trace + kl_trace, reduction) * sizeof(double);
        auto blocks = md_j_grid((bounds->npairs_ij + N - 1) / N, (bounds->npairs_kl + kl - 1) / kl);
        LAUNCH_KERNEL((md_j_ffloat_fallback_kernel<LIJ, LKL, TILEY>), blocks, threads, bytes, stream_f64,
                      *jk, *bounds, q_cond_ij, q_cond_kl, dm32, wi, wk, gi, gk);
    } else {
        md_j_unrolled(envs, jk, bounds, q_cond_ij, q_cond_kl, stream_f64, wi, wk, gi, gk);
    }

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
    LAUNCH_KERNEL((md_j_fp32_multi_kernel<LIJ, LKL, tile>), blocks, threads, short_bytes, stream_f32,
                  *jk, *bounds, q_cond_ij, q_cond_kl, dm32, wi, wk, gi, gk, rt_tilex);
    return 1;
}

int md_j_mixed_unrolled_ex(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl,
                  cudaStream_t stream_f64, cudaStream_t stream_f32,
                  const float *dm32, const float *wi, const float *wk,
                  const double *gi, const double *gk)
{
    bool use_ffloat = md_use_ffloat() != 0;
#define LAUNCH(I, K, T) case I*11+K: return launch_md_j<I, K, T>(envs, jk, bounds, q_cond_ij, q_cond_kl, stream_f64, stream_f32, dm32, wi, wk, gi, gk, use_ffloat)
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

int md_j_mixed_unrolled(RysIntEnvVars *envs, MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                  const float *dm32, const float *wi, const float *wk,
                  const double *gi, const double *gk)
{
    return md_j_mixed_unrolled_ex(envs, jk, bounds, q_cond_ij, q_cond_kl,
                                  stream, stream, dm32, wi, wk, gi, gk);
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
    int npairs = group.count;
    int lij = group.li + group.lj;
    int pair_idx = global_x;
    if (pair_idx >= ((npairs+15) & ~15) || lij > 6) return;
    pair_mapping += group.pair0;
    pair_loc += group.pair0;
    tile_bounds += group.tile0*3;
    if (pair_data) {
        pair_data += group.tile0*80;
        cache_pair_data(pair_data + pair_idx/16*80 + pair_idx%16, 16,
                        envs, pair_mapping, pair_idx, npairs);
    }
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
        tile_bounds[pair_idx/16*3+1] = qd * (fp32_coeff[lij] * fp32_roundoff);
        tile_bounds[pair_idx/16*3+2] = lij <= 5
                ? qd * (ffloat_coeff[lij] * fp32_roundoff*fp32_roundoff) : 0.;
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
                             const int64_t *sorted_tile_ids, int ntiles, int use_ffloat)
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
            double v32 = tile_bounds[offset+1];
            fp32 = isfinite(v32) ? (fmin(v32, 1e40) * fmin(v32, 1e40)) : INFINITY;
            ffloat_qd = use_ffloat ? tile_bounds[offset+2] : 0.;
        }
        block_cumsum(fp32, ffloat_qd, fp32_total, ffloat_total);
        if (pos < ntiles) {
            // Statistical (RMS) accumulation across independent source tiles;
            // exact for single-tile cases while avoiding coherent O(N) blowup.
            bounds[offset+1] = float(sqrt(fp32));
            bounds[offset+2] = use_ffloat ? float(ffloat_qd * (fp32_tol / ffloat_tol)) : INFINITY;
        }
    }

    // If ffloat is disabled (1:2 FP64:FP32 datacenter GPUs), assign the full
    // roundoff budget (0.80 * j_tol) to plain FP32 and fall back directly to FP64.
    for (int tile = threadIdx_x; tile < ntiles; tile += PRECISION_SCAN_THREADS) {
        double target_q_cond = tile_bounds[3*tile];
        double adjusted_fp32_tol = roundoff_tol;
        if (use_ffloat) {
            double ffloat_error = target_q_cond * ffloat_total;
            adjusted_fp32_tol = roundoff_tol - fmin(ffloat_tol, ffloat_error);
        }
        bounds[3*tile] = target_q_cond / adjusted_fp32_tol;
    }
}

extern "C" int MD_j_precision_bounds(float *out, const double *tile_bounds,
                                     const int64_t *sorted_tile_ids, int count, cudaStream_t stream)
{
    auto blocks = make_grid(1);
    auto threads = make_block(PRECISION_SCAN_THREADS);
    LAUNCH_KERNEL(md_j_fp32_bounds_kernel, blocks, threads, 0, stream,
                  out, tile_bounds, sorted_tile_ids, count, md_use_ffloat());
    return cudaGetLastError() != cudaSuccess;
}
