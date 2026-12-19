#include "gvhf-md/unrolled_md_j.cuh"
#include "gdft/ffloat.cuh"

// Keep the nearest high word and compute its signed residual in
// units of 1/2^31 of an FP32 ulp. The shared leading bits cancel.
__device__ static inline ffloat split_double(double x)
{
    unsigned top = __double2hiint(x);
    unsigned exponent = (top >> 20) & 2047;
    // Only a center difference can be nonzero below 2^-97.
    // Even after multiplying by sqrt(2 theta) <= 256 the discarded
    // distance is below 2^-89. No evaluated pair can reach 2^127.
    if (exponent < 926 || exponent > 1149) return FFLOAT_ZERO;
    unsigned low = __double2loint(x);
    unsigned bits = ((top << 3) | (low >> 29)) - (896U << 23);
    bits += (low & 0x1fffffffU) > 0x10000000U - (bits & 1);
    float hi = __uint_as_float(bits | (top & 0x80000000U));
    int delta = (low << 2) - (bits << 31);
    unsigned scale = (top & 0x80000000U) | ((exponent - 919) << 23);
    return {hi, (__int2float_rn(delta)*0x1p-31f) * __uint_as_float(scale)};
}

__device__ static inline ffloat operator*(ffloat a, ffloat b)
{
    return ffloat_mul(a,b);
}
__device__ static inline ffloat operator*(int c, ffloat b)
{
    // The positive Hermite multiplier is known after unrolling.
    // Powers of two scale each word exactly within the guarded range.
    if (c == 1) return b;
    float k = c;
    float hi = __fmul_rn(k, b.hi);
    if ((c & (c-1)) == 0) return {hi, __fmul_rn(k, b.lo)};
    return {hi, __fmaf_rn(k, b.lo, __fmaf_rn(k, b.hi, -hi))};
}
__device__ static inline void operator+=(ffloat &a, ffloat b)
{
    a = ffloat_add_unnormalized(a,b);
}

// The fractional multipliers in the polynomial are exact binary
// powers except for 3/4, which also needs a product residual.
__device__ static inline ffloat operator*(float c, ffloat a)
{
    if (c == .5f || c == .25f) return {c*a.hi, c*a.lo};
    return ffloat_mul(a, {c, 0.f});
}
__device__ static inline void operator*=(ffloat &a, float c) { a = c*a; }
__device__ static inline void operator*=(ffloat &a, ffloat b) { a = a*b; }
__device__ static inline ffloat operator-(ffloat a) { return {-a.hi, -a.lo}; }
__device__ static inline ffloat operator+(ffloat a, ffloat b) { return ffloat_add(a, b); }
__device__ static inline void operator-=(ffloat &a, ffloat b) { a += -b; }

// Bias the leading sums so consecutive values differ by less than a
// factor two. Their difference is exact and one FMA recovers the
// residual. Only the sum of the corrections is rounded to float.
__device__ static inline void add_product(ffloat &sum, ffloat a, ffloat b)
{
    float next = __fmaf_rn(a.hi, b.hi, sum.hi);
    float error = __fmaf_rn(a.hi, b.hi, __fsub_rn(sum.hi, next));
    error = __fmaf_rn(a.hi, b.lo, error);
    error = __fmaf_rn(a.lo, b.hi, error);
    sum = {next, __fadd_rn(sum.lo, error)};
}
// Positive arguments make the rounded product-plus-add at least e.hi.
// Recover its rounding error with an ordered sum and one more FMA.
__device__ static inline ffloat positive_madd(ffloat a, ffloat b, ffloat e)
{
    float hi = __fmaf_rn(a.hi, b.hi, e.hi);
    ffloat t = exact_add_ordered(hi, -e.hi);
    float lo = __fmaf_rn(a.hi, b.hi, -t.hi);
    lo = __fadd_rn(lo, __fsub_rn(e.lo, t.lo));
    lo = __fmaf_rn(a.hi, b.lo, lo);
    return {hi, __fmaf_rn(a.lo, b.hi, lo)};
}

__device__ static inline ffloat paired_product(ffloat a, ffloat b)
{
    ffloat p = ffloat_mul(a, b);
    return exact_add_ordered(p.hi, p.lo);
}

// The Horner update changes c.hi by at most a few percent. Its
// difference from the new leading value is exactly representable.
__device__ static inline ffloat horner(ffloat h, ffloat f, ffloat c)
{
    float hi = __fmaf_rn(h.hi, f.hi, c.hi);
    float lo = __fmaf_rn(h.hi, f.hi, __fsub_rn(c.hi, hi));
    lo = __fmaf_rn(h.lo, f.hi, lo);
    lo = __fmaf_rn(h.hi, f.lo, lo);
    return {hi, __fadd_rn(lo, c.lo)};
}

__device__ static inline void paired_seed(const BoysTaylor &table, ffloat t, ffloat &v, ffloat &e)
{
    int i = (int)(32*t.hi);
    ffloat h = ffloat_add({i * 0.03125f + 0.015625f, 0.f}, {-t.hi, -t.lo});
    auto a = table.low[i];
    auto b = table.residual[i];
    auto tail = table.tail[i];
    float f3 = tail.c[3];
#pragma unroll
    for (int n = 2; n >= 0; --n)
        f3 = tail.c[n] + h.hi*f3;
    v = horner(h, {f3, 0.f}, {a.ddf,b.ddf});
    v = horner(h, v, {a.df,b.df});
    v = horner(h, v, {a.f,b.f});
    v = exact_add_ordered(v.hi, v.lo);
    float e3 = 1.f/6 + h.hi*(1.f/24 + h.hi*(1.f/120 + h.hi*(1.f/720)));
    e = horner(h, {e3, 0.f}, {.5f, 0.f});
    e = horner(h, e, FFLOAT_ONE);
    e = horner(h, e, FFLOAT_ONE);
    e = paired_product(e, {a.e,b.e});
}

// For orders five through eight protect the residual of very small Boys
// values. Undo this exact binary shift once per contracted output.
// The order-eight far tail needs two more bits for the low word.
// At the upper exponent limit the shifted scale stays below 2^127.
template<int M> static constexpr int boys_shift = M == 8 ? 34 : M >= 5 ? 32 : 0;
template<int M> static constexpr double boys_scale = double(1ULL << boys_shift<M>);

// Compensate the reciprocal square root with the residual of
// 1 - x*y*y. Keep the exact low word of the rounded square.
__device__ static inline ffloat paired_rsqrt(ffloat x, ffloat &theta)
{
    float y = rsqrtf(x.hi);
    float p = __fmul_rn(y, y);
    float q = __fmaf_rn(y, y, -p);
    float r = __fmaf_rn(-x.hi, p, 1.f);
    r = __fmaf_rn(-x.hi, q, r);
    r = __fmaf_rn(-x.lo, p, r);
    // theta = (p+q)/(1-r). Reuse the same square for the
    // reciprocal and reciprocal square root. Each omitted series term
    // contains at least three factors of the rounding error.
    float t = __fmaf_rn(p, r, q);
    theta = exact_add_ordered(p, __fmaf_rn(r, t, t));
    return {y, .5f*y*__fmaf_rn(.75f*r, r, r)};
}

// The center differences are formed in double before the split.
// The Hermite recurrence and the norm reuse the same words.
__device__ static inline ffloat paired_norm(ffloat x, ffloat y, ffloat z)
{
    return ffloat_add(ffloat_add_unnormalized(x*x, y*y), z*z);
}

template<int M>
__device__ static inline void boys_paired(const BoysTaylor &table, ffloat *out, ffloat inv,
                                          ffloat rr, ffloat fac)
{
    ffloat cap = paired_product(rr, split_double(1./59.984375));
    ffloat theta;
    ffloat st = paired_rsqrt(inv.hi < cap.hi ? cap : inv, theta);
    ffloat arg = paired_product(theta, rr);
    ffloat v, extra;
    paired_seed(table, arg, v, extra);
    out[M] = v;
#pragma unroll
    for (int n = M-1; n >= 0; --n) {
        v = paired_product(positive_madd(arg, v, extra), split_double(1./(n+.5)));
        out[n] = v;
    }
    ffloat scale = paired_product(fac, st);
    ffloat ratio = {-2.f*theta.hi, -2.f*theta.lo};
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        out[n] = paired_product(out[n], scale);
        if (n < M) scale = paired_product(scale, ratio);
    }
}
template<int M>
__device__ static inline void boys_small(const BoysTaylor &table, float *f, float p2, float q2,
                                         float rr, float fac)
{
    float st = rsqrtf(fmaxf(p2 + q2, rr*(1.f/59.984375f)));
    float theta = st*st;
    float t = rr*theta;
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
    fac *= M >= 7 ? st * (M == 9 ? 0x1p22f : 0x1p24f) : st;
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        f[n] *= fac;
        if (n < M && n < 8) fac *= -2.f * theta;
    }
    // At maximum theta the ninth power can overflow by itself.
    // Form it after including F_9(t), which is at most 1/19.
    if (M == 9) f[M] *= -2.f * theta;
}
template<>
__device__ inline ffloat third_factor<ffloat>() { return split_double(1./3.); }

// Extend a float to a double, dividing by 2^SHIFT in the same step.
// The guarded density and derivative weights bound the shifted
// dot below 2^100. Scaling by 2^24 normalizes every nonzero word.
template<int SHIFT>
__device__ static inline double widen_float(float x)
{
    unsigned bits = __float_as_uint(x * 0x1p24f);
    unsigned m = bits & 0x7fffffffU;
    unsigned bias = m ? 872U-SHIFT : 0;
    unsigned hi = (bits & 0x80000000U) | (m >> 3);
    return __hiloint2double(hi + (bias << 20), bits << 29);
}

template<int SHIFT>
__device__ static inline double widen_pair(ffloat x)
{
    // Put the signed residual into the low bits of the double. A
    // downward step at an exact power of two is half as wide.
    ffloat s = exact_add(x.hi, x.lo);
    // Scaling a rounding error by 2^24 puts every nonzero e in the normal range.
    unsigned hi = __float_as_uint(s.hi), lo = __float_as_uint(s.lo*0x1p24f);
    unsigned e = (lo >> 23) & 255;
    unsigned m = (lo & 0x7fffffU) | (e ? 0x800000U : 0U);
    bool subtract = (hi ^ lo) >> 31;
    unsigned k = ((hi >> 23) & 255) - e;
    if (subtract && !(hi & 0x7fffffU)) --k;
    // A nonzero residual is at most half an ulp of the leading word.
    // The clamped shift discards less than one binary64 ulp.
    int bits = k < 32 ? (m << 5) >> k : 0;
    long long result = __double_as_longlong(widen_float<SHIFT>(s.hi));
    return __longlong_as_double(result + (subtract ? -bits : bits));
}

template<int M, int SRC, bool TRANSPOSE>
__device__ static inline double paired_dot(Component a, const ffloat *r, const ffloat *d)
{
    constexpr HermiteComponents<SRC> src;
    if (SRC == 0) {
        ffloat t = r[addr<M>(a.x, a.y, a.z)];
        if (TRANSPOSE && ((a.x + a.y + a.z) & 1)) t = {-t.hi, -t.lo};
        ffloat v = t*d[0];
        return widen_pair<boys_shift<M>>(v);
    }
    float bias = 0.f;
#pragma unroll
    for (int j = 0; j < nf3(SRC); ++j) {
        Component b = src.xyz[j];
        auto t = r[addr<M>(a.x+b.x, a.y+b.y, a.z+b.z)];
        bias += fabsf(t.hi) * fabsf(d[j].hi);
    }
    // A factor just above two preserves exact differences while
    // limiting the rounding error in the correction sum.
    bias *= 2.125f;
    // Independent correction sums shorten the rounding chain on
    // long dots. Keep one common leading word and its exact differences.
    constexpr int G = SRC >= 5 ? 4 : 1;
    float tails[G] = {};
    ffloat sum = {bias, 0.f};
#pragma unroll
    for (int j = 0; j < nf3(SRC); ++j) {
        Component b = src.xyz[j];
        auto t = r[addr<M>(a.x+b.x, a.y+b.y, a.z+b.z)];
        Component kl = TRANSPOSE ? a : b;
        if ((kl.x + kl.y + kl.z) & 1) t = {-t.hi, -t.lo};
        sum.lo = tails[j%G];
        add_product(sum, t, d[j]);
        tails[j%G] = sum.lo;
    }
#pragma unroll
    for (int n = G/2; n; n /= 2) {
#pragma unroll
        for (int j = 0; j < n; ++j)
            tails[j] = __fadd_rn(tails[j], tails[j+n]);
    }
    sum.lo = tails[0];
    sum.hi -= bias;
    constexpr int shift = boys_shift<M>;
    // Two separate expansions are faster when both sides contract
    // at least ten components.
    if (SRC >= 2 && M-SRC >= 2)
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
        ffloat x = split_double(src[d*16] - origin[d*16]);
        r[d*stride] = __hiloint2double(__float_as_int(x.hi), __float_as_int(x.lo));
    }
    float p2 = split_double(src[3*16]).hi;
    float p3 = split_double(src[4*16] * scale).hi;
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
    ffloat u = split_double(r[3*stride]);
    ffloat v = split_double(r[4*stride]);
    r[5*stride] = __hiloint2double(__float_as_int(u.hi), __float_as_int(v.hi));
    r[6*stride] = __hiloint2double(__float_as_int(u.lo), __float_as_int(v.lo));
}

__device__ static inline void get_powers(double *r, int stride, ffloat &u, ffloat &v)
{
    double a = r[5*stride], b = r[6*stride];
    u = {__int_as_float(__double2hiint(a)), __int_as_float(__double2hiint(b))};
    v = {__int_as_float(__double2loint(a)), __int_as_float(__double2loint(b))};
}

template<int LIJ, int LKL, int TILEY, bool SMALL>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__(SMALL ? (LIJ+LKL <= 2 ? 64 : LIJ+LKL == 3 ? 80 : LIJ+LKL <= 5 || (LIJ+LKL == 6 && LKL >= 2) ? 128 : 255) :
                       (LIJ + LKL == 2 && LKL == 1) ? 80 :
                       (LIJ <= 3 && LIJ + LKL <= 4) ? 128 : 255) static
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
    constexpr bool paired = LIJ <= 5 && M <= 8 && !SMALL;
    using Mask = std::conditional_t<(TILEY <= WARP_SIZE), lane_mask_t, uint64_t>;
    Mask active = 0, medium = 0;
#pragma unroll
    for (int off = 0; off < TILEY; off += WARP_SIZE) {
        int batch = off + tid % WARP_SIZE;
        int start = kl0 + batch*N;
        bool keep = batch < TILEY && start < bounds.npairs_kl && !(same && ij0 < start);
        bool small = false, mid = false;
        if (keep) {
            float a = bounds.qd_ij_max[blockIdx_x] + q_cond_kl[start];
            float b = bounds.qd_kl_max[kl_block*TILEY+batch] + q_cond_ij[ij0];
            keep = !(a < bounds.cutoff && b < bounds.cutoff);
            // Each product tests the cumulative roundoff in one J block
            // relative to its tolerance. The same precision must suit both.
            const float *ij = wi + blockIdx_x*3;
            const float *kl = wk + (kl_block*TILEY+batch)*3;
            small = ij[0]*kl[1] < 1.f && kl[0]*ij[1] < 1.f;
            if constexpr (paired) {
                mid = ij[0]*kl[2] < 1.f && kl[0]*ij[2] < 1.f;
            }
        }
        if (paired) medium |= (Mask)__ballot_sync(~lane_mask_t(0), mid) << off;
        keep &= (SMALL == small);
        lane_mask_t mask = __ballot_sync(~lane_mask_t(0), keep);
        active |= (Mask)mask << off;
    }
    if (!active) return;

    DYNAMIC_SHARED_PTR(double, Rq);
    double *Rp = Rq + (SMALL ? 4 : paired ? 7 : 5)*KL;
    // The FP64 cubic source needs its Laplacian on every reuse of the
    // same pair. Only populate these slots when an FP64 batch survives.
    constexpr bool traces = !SMALL && LIJ >= 3 && LIJ <= 4 && LKL >= 2;
    double *tr_i = Rp + (SMALL ? 4 : paired ? 7 : 5)*N;
    double *tr_k = tr_i + (traces && LIJ == 3 ? 3*N : 0);
    int task_ij = ij0 + tx;
    bool valid_ij = task_ij < bounds.npairs_ij;
    int ij_loc = bounds.pair_ij_loc[valid_ij ? task_ij : ij0];
    for (int i = tid; i < KL; i += N*N) {
        if (active & (Mask(1) << (i/N))) {
            if constexpr (SMALL) {
                stage_single(Rq+i, KL, gk, kl0+i, gi+ij0*5, 1.);
            } else {
                stage_pair(Rq+i, KL, kl0+i, gk);
                if (paired) stage_powers(Rq+i, KL);
            }
            if constexpr (traces && LKL == 3) {
                if (!(medium & (Mask(1) << (i/N)))) {
                    int loc = bounds.pair_kl_loc[kl0+i < bounds.npairs_kl ? kl0+i : kl0];
                    cubic_trace(tr_k+i, jk.dm+loc, KL);
                }
            }
        }
    }
    if (ty == 0) {
        if constexpr (traces && LIJ == 3) {
            if (active & ~medium) cubic_trace(tr_i+tx, jk.dm+ij_loc, N);
        }
        if constexpr (SMALL) {
            stage_single(Rp+tx, N, gi, task_ij, gi+ij0*5, PI_FAC);
        } else {
            stage_pair(Rp+tx, N, task_ij, gi);
            Rp[tx+4*N] *= PI_FAC;
            if (paired) stage_powers(Rp+tx, N);
        }
    }
    const ffloat *dens = reinterpret_cast<const ffloat *>(dm32);
    constexpr bool reuse = SMALL && LIJ <= 2;
    float dij0[reuse ? nf3(LIJ) : 1];
    if constexpr (reuse) {
#pragma unroll
        for (int i = 0; i < nf3(LIJ); ++i)
            dij0[i] = dens[ij_loc+i].hi;
    }
    double vj_ij[nf3(LIJ)] = {};
    // Pack short ket vectors into a row butterfly across successive
    // batches. Lanes retain the output address for the vector they own.
    constexpr int row_width = LKL == 1 ? 8 : 4;
    double rows[row_width] = {};
    int row = 0, dst = -1;
    __syncthreads();
    // A second level of unrolling duplicates the entire angular kernel
    // for each surviving batch and can spill the per-thread sums.
#pragma unroll 1
    for (int batch = 0; batch < TILEY && active; ++batch, active >>= 1, medium >>= 1) {
        if (!(active & 1)) continue;
        int start = kl0 + batch*N;
        int task_kl = start + ty;
        bool valid_kl = task_kl < bounds.npairs_kl;
        int kl_loc = bounds.pair_kl_loc[valid_kl ? task_kl : kl0];
        int j = batch*N + ty;
        double fac = 0.;
        float small_fac = 0.f;
        if constexpr (SMALL) {
            small_fac = __int_as_float(__double2loint(Rp[tx+3*N])) *
                        __int_as_float(__double2loint(Rq[j+3*KL]));
            if (same && task_ij <= task_kl) small_fac *= task_ij < task_kl ? 0.f : .5f;
        } else if (!paired || !(medium & 1)) {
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
        constexpr bool polynomial = use_polynomial<LIJ, LKL>;
        if constexpr (SMALL) {
            float xx = center_difference(Rp[tx], Rq[j]);
            float yy = center_difference(Rp[tx+N], Rq[j+KL]);
            float zz = center_difference(Rp[tx+2*N], Rq[j+2*KL]);
            float ff[M+1];
            float p2 = __int_as_float(__double2hiint(Rp[tx+3*N]));
            float q2 = __int_as_float(__double2hiint(Rq[j+3*KL]));
            boys_small<M>(jk.boys[M], ff, p2, q2, xx*xx+yy*yy+zz*zz, small_fac);
            float vij[nf3(LIJ)] = {}, vkl[nf3(LKL)] = {};
            if constexpr (polynomial && LIJ >= 3 && LKL >= 2) {
                float dij[nf3(LIJ)], dkl[nf3(LKL)];
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) dij[i] = dens[ij_loc+i].hi;
#pragma unroll
                for (int k = 0; k < nf3(LKL); ++k) dkl[k] = dens[kl_loc+k].hi;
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
                        vkl[k] += s * (reuse ? dij0[i] : dens[ij_loc+i].hi);
                        vij[i] += s * dens[kl_loc+k].hi;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) vj_ij[i] += widen_float<(M == 9 ? 22 : M >= 7 ? 24 : 0)>(vij[i]);
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) vj_kl[k] = widen_float<(M == 9 ? 22 : M >= 7 ? 24 : 0)>(vkl[k]);
        } else if (paired && (medium & 1)) {
            ffloat fs[M+1];
            ffloat xx = split_double(x), yy = split_double(y), zz = split_double(z);
            ffloat a, b, p, q;
            get_powers(Rp+tx, N, a, p);
            get_powers(Rq+j, KL, b, q);
            ffloat scale = paired_product(p, q);
            float weight = boys_scale<M>;
            if (same && task_ij <= task_kl) weight *= task_ij < task_kl ? 0.f : .5f;
            scale = {scale.hi*weight, scale.lo*weight};
            boys_paired<M>(jk.boys[M], fs, ffloat_add(a, b), paired_norm(xx,yy,zz), scale);
            if constexpr (polynomial && LKL >= 2) {
                ffloat vij[nf3(LIJ)] = {}, vkl[nf3(LKL)] = {};
                contract_polynomial<LKL, LIJ>(vij, dens+kl_loc, fs, -xx, -yy, -zz);
                contract_polynomial<LIJ, LKL>(vkl, dens+ij_loc, fs, xx, yy, zz);
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) vj_ij[i] += widen_pair<boys_shift<M>>(vij[i]);
#pragma unroll
                for (int k = 0; k < nf3(LKL); ++k) vj_kl[k] = widen_pair<boys_shift<M>>(vkl[k]);
            } else {
                ffloat rs[nf3(M)];
                hermite_R<M>(rs, fs, xx, yy, zz);
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i)
                    vj_ij[i] += paired_dot<M, LKL, false>(ij.xyz[i], rs, dens+kl_loc);
#pragma unroll
                for (int k = 0; k < nf3(LKL); ++k)
                    vj_kl[k] = paired_dot<M, LIJ, true>(kl.xyz[k], rs, dens+ij_loc);
            }
        } else {
            contract_fp64<LIJ, LKL, KL>(jk, vj_ij, vj_kl, ij_loc, kl_loc,
                    Rp[tx+3*N], Rq[j+3*KL], x, y, z, fac, tr_i+tx, tr_k+j);
        }
        if (LKL == 0 || (LKL == 1 && (SMALL || LIJ <= 2))) {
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
                dst = valid_kl ? kl_loc + k : -1;
            }
            if (++row == vectors || active == 1) {
                reduce_row<row_width, 0>(jk.vj+(dst >= 0 ? dst : 0), rows, row_width, dst >= 0);
                row = 0;
                dst = -1;
            }
        } else {
            reduce_kl<LKL>(jk.vj+kl_loc, vj_kl, valid_kl);
        }
    }
    reduce_ij<LIJ>(jk, bounds, Rq, vj_ij, ij0, tx, ty);
}

template<int LIJ, int LKL, int TILEY>
static int launch_md_j(MDMatrix *jk, MDBoundsInfo *bounds,
                       float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                       const float *dm32, const float *wi, const float *wk,
                       const double *gi, const double *gk)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int kl = TILEY*N;
    constexpr int slots = LIJ <= 5 && LIJ+LKL <= 8 ? 7 : 5;
    constexpr int cache = slots*(kl+N);
    constexpr int reduction = ij_reduction_width(LIJ)*N*N;
    constexpr int trace_len = LIJ >= 3 && LIJ <= 4 && LKL >= 2
            ? ((LIJ == 3 ? 3*N : 0) + (LKL == 3 ? 3*kl : 0)) : 0;
    constexpr int bytes = (cache + trace_len > reduction ? cache + trace_len : reduction) * sizeof(double);
    auto blocks = md_j_grid((bounds->npairs_ij + N-1)/N, (bounds->npairs_kl + kl-1)/kl);
    auto threads = make_block(N, N);
    LAUNCH_KERNEL((md_j_mixed_unrolled_kernel<LIJ, LKL, TILEY, false>), blocks, threads, bytes, stream,
                  *jk, *bounds, q_cond_ij, q_cond_kl, dm32, wi, wk, gi, gk);
    constexpr int M = LIJ + LKL;
    constexpr int tile = M <= 3 ? 32 : M <= 5 ? 16 : M <= 7 ? 8 : 4;
    constexpr int width = tile*N;
    blocks = md_j_grid((bounds->npairs_ij + N-1)/N, (bounds->npairs_kl + width-1)/width);
    constexpr int packed = 4*(width+N);
    constexpr int short_bytes = (packed > reduction ? packed : reduction) * sizeof(double);
    LAUNCH_KERNEL((md_j_mixed_unrolled_kernel<LIJ, LKL, tile, true>), blocks, threads, short_bytes, stream,
                  *jk, *bounds, q_cond_ij, q_cond_kl, dm32, wi, wk, gi, gk);
    return 1;
}

int md_j_mixed_unrolled(MDMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                  const float *dm32, const float *wi, const float *wk,
                  const double *gi, const double *gk)
{
#define LAUNCH(I, K, T) case I*11+K: return launch_md_j<I, K, T>(jk, bounds, q_cond_ij, q_cond_kl, stream, dm32, wi, wk, gi, gk)
    switch (bounds->lij*11 + bounds->lkl) {
    // Supported (ij, kl) orders and the number of kl tiles per block.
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

// tile_bounds stores q_cond, FP32 qd and paired-FP32 qd for each tile.
// Bound one direction of a tile by max(target) * sum(source).
// inv_sqrt_2p scales a derivative and pair_scale splits the prefactor between pairs.
// These bounds include the absolute Hermite terms up to combined order 9.
__global__ static
void md_j_pair_norm(double *tile_bounds, RysIntEnvVars envs, int *pair_mapping,
                    const int *pair_loc, const double *dm_xyz, const double *scaled_ao_norm,
                    const MDPairGroup *pair_groups, ffloat *dm_paired, double *pair_data)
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
        int dm_offset = pair_loc[pair_idx];
        for (int tx = 0; tx <= li+lj; ++tx)
        for (int txy = tx; txy <= li+lj; ++txy)
        for (int order = txy; order <= li+lj; ++order) {
            double dm_coeff = dm_xyz[dm_offset];
            dm_paired[dm_offset++] = double_to_ffloat(dm_coeff);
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
        // Estimate the absolute roundoff contributed by this source tile.
        // The coefficients depend on the number of Hermite components in
        // the source contraction. Compensation reduces the leading error
        // from O(u) to O(u^2), where u is the FP32 unit roundoff.
        constexpr double fp32_roundoff = 0x1p-24;
        constexpr double fp32_coeff[] = {112, 128, 160, 192, 256, 320, 416};
        constexpr double paired_coeff[] = {352, 528, 928, 1968, 4528, 4160, 7520};
        tile_bounds[pair_idx/16*3] = q_cond;
        tile_bounds[pair_idx/16*3+1] = qd * (fp32_coeff[li+lj] * fp32_roundoff);
        tile_bounds[pair_idx/16*3+2] = qd * (paired_coeff[li+lj] * fp32_roundoff*fp32_roundoff);
    }
}

extern "C" int MD_j_pair_norm(double *tile_bounds, RysIntEnvVars *envs, int *pair_mapping,
                              const int *pair_loc, const double *dm_xyz, const double *scaled_ao_norm,
                              const MDPairGroup *pair_groups, int n_groups, int max_pairs,
                              cudaStream_t stream, ffloat *dm_paired, double *pair_data)
{
    auto blocks = make_grid((max_pairs+255)/256, n_groups);
    auto threads = make_block(256);
    LAUNCH_KERNEL(md_j_pair_norm, blocks, threads, 0, stream,
                  tile_bounds, *envs, pair_mapping, pair_loc, dm_xyz, scaled_ao_norm,
                  pair_groups, dm_paired, pair_data);
    return cudaGetLastError() != cudaSuccess;
}

// Inclusive prefix sum over the first N lanes. Lane i < N returns
// x[0] + ... + x[i], so lane N-1 holds the total. All lanes must call
// the shuffle even when only the first N results are used.
// Example for N = 8. A dash marks an unused reduction result.
//   input         1   2   3   4   5   6   7   8
//   warp_prefix_cumsum   1   3   6  10  15  21  28  36
//   reduce               36   -   -   -   -   -   -   -
// md_j_fp32_bounds_kernel first scans tile qd values within each warp,
// then scans the warp totals to include all preceding warps in the block.
template<int N>
__device__ static inline
double warp_prefix_cumsum(double x, int lane)
{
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
void block_cumsum(double &fp32, double &paired, double &fp32_total, double &paired_total)
{
    setup_context();
    constexpr int nwarps = PRECISION_SCAN_THREADS / WARP_SIZE;
    __shared__ double fp32_warp_totals[nwarps], paired_warp_totals[nwarps];
    int lane = threadIdx_x % WARP_SIZE;
    int warp = threadIdx_x / WARP_SIZE;
    fp32 = warp_prefix_cumsum<WARP_SIZE>(fp32, lane);
    paired = warp_prefix_cumsum<WARP_SIZE>(paired, lane);
    if (lane == WARP_SIZE-1) {
        fp32_warp_totals[warp] = fp32;
        paired_warp_totals[warp] = paired;
    }
    __syncthreads();
    // Each warp scans the per-warp totals to avoid another block barrier.
    double fp32_sum = 0;
    double paired_sum = 0;
    if (lane < nwarps) {
        fp32_sum = fp32_warp_totals[lane];
        paired_sum = paired_warp_totals[lane];
    }
    fp32_sum = warp_prefix_cumsum<nwarps>(fp32_sum, lane);
    paired_sum = warp_prefix_cumsum<nwarps>(paired_sum, lane);
    if (warp > 0) {
        fp32 += __shfl_sync(~lane_mask_t(0), fp32_sum, warp-1);
        paired += __shfl_sync(~lane_mask_t(0), paired_sum, warp-1);
    }
    fp32 = fp32_total + fp32;
    paired = paired_total + paired;
    fp32_total += __shfl_sync(~lane_mask_t(0), fp32_sum, nwarps-1);
    paired_total += __shfl_sync(~lane_mask_t(0), paired_sum, nwarps-1);
    __syncthreads();
}

// For J_ij = sum_kl (ij|kl) D_kl, use the Hermite equivalents of the
// Schwarz screening bounds. q_cond bounds the AO pair magnitude and qd
// includes the density magnitude and the rounding error for each precision.
//
// bounds[ntiles][3] in original tile order, one row per 16 shell pairs:
//   [0] q_cond scaled by the J error tolerance
//   [1] cumulative qd for FP32
//   [2] cumulative qd for paired FP32, scaled to share column 0
//
// Scan both qd columns together in increasing FP32 qd order. Each prefix
// includes the current tile and all earlier tiles. One block carries both
// running totals across chunks and uses the final paired sum for column 0.
//
// Keep bounds linear because errors from many source tiles add to one J_ij.
// This lets us sum qd directly and use the result without a log conversion.
// For ij <- kl, test ij[0]*kl[1] < 1 for FP32 or ij[0]*kl[2] < 1 for paired
// FP32. The reverse direction kl <- ij must pass the same test.
__global__ static
void md_j_fp32_bounds_kernel(float *bounds, const double *tile_bounds,
                             const int64_t *sorted_tile_ids, int ntiles)
{
    setup_context();
    // Target q_cond already includes 1/j_tol. Express tolerances as
    // fractions of j_tol, with the remaining 20% reserved for screening.
    constexpr double fp32_tol = 0.10;
    constexpr double paired_tol = 0.70;
    constexpr double roundoff_tol = fp32_tol + paired_tol;

    double fp32_total = 0.;
    double paired_total = 0.;
    for (int start = 0; start < ntiles; start += PRECISION_SCAN_THREADS) {
        int pos = start + threadIdx_x;
        int offset = 0;
        double fp32 = 0;
        double paired = 0;
        if (pos < ntiles) {
            offset = 3*sorted_tile_ids[pos];
            fp32 = tile_bounds[offset+1];
            paired = tile_bounds[offset+2];
        }
        block_cumsum(fp32, paired, fp32_total, paired_total);
        if (pos < ntiles) {
            // Scale the paired prefix so both tests share the q_cond column.
            bounds[offset+1] = fp32;
            bounds[offset+2] = paired * (fp32_tol / paired_tol);
        }
    }

    // If even the full paired sum fits, add its unused tolerance to FP32.
    // In that case relaxing the shared target cannot exceed paired_tol.
    for (int tile = threadIdx_x; tile < ntiles; tile += PRECISION_SCAN_THREADS) {
        double target_q_cond = tile_bounds[3*tile];
        double paired_error = target_q_cond * paired_total;
        double adjusted_fp32_tol = roundoff_tol - fmin(paired_tol, paired_error);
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
