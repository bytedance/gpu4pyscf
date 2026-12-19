
#include <stdio.h>
#include <type_traits>
#include "gvhf-rys/vhf.cuh"
#include "gvhf-md/boys.cu"
#include "gvhf-md/md_j.cuh"

// The emulated arithmetic uses CUDA bit and rounding intrinsics.
#if defined(__CUDACC__) && !defined(__HIPCC__)
#define MD_J_MIXED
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
#endif

// F_m(x-h) = sum_n h^n F_{m+n}(x) / n!. With 32 intervals per unit,
// |h| <= 1/64 and truncating at n = 6 costs less than 4.7e-17 relative.
struct BoysTaylor {
    double c[4][1920];
    // The reduced-precision paths also need the cubic term in float.
    struct alignas(16) Tail { float c[4]; };
    Tail tail[1920];
    double exp_half[1920];
    struct alignas(16) Terms { float f, df, ddf, e; };
    Terms low[1920], residual[1920];
    constexpr BoysTaylor(int m) : c{}, tail{}, exp_half{}, low{}, residual{} {
        for (int i = 0; i < 1920; ++i) {
            double x = (i + .5) * 0.03125;
            // At x <= 60 the positive exponential series has relative tail
            // below 1.3e-20 after term 144. The Boys series converges faster.
            double e = 1., f = 1.;
            for (int k = 144; k > 0; --k) {
                e = 1. + x * e / k;
                f = 1. + x * f / (m + 6.5 + k);
            }
            e = .5 / e;
            exp_half[i] = e;
            f *= e / (m + 6.5);
            double fact = 720.; // 6!
            for (int n = 6; n > 0; --n) {
                if (n >= 3) tail[i].c[n-3] = f / fact;
                if (n <= 3) c[n][i] = f / fact;
                f = (x * f + e) / (m + n - .5);
                fact /= n;
            }
            c[0][i] = f;
            low[i] = {(float)f, (float)c[1][i], (float)c[2][i], (float)e};
            residual[i] = {(float)(f - low[i].f), (float)(c[1][i] - low[i].df),
                           (float)(c[2][i] - low[i].ddf), (float)(e - low[i].e)};
        }
    }
};

template<int M>
DEVICE_CONST const BoysTaylor boys_taylor(M);

template<int M>
__device__ static inline void boys_seed(double t, double &f, double &e)
{
    int i = (int)(32*t);
    // Every midpoint is an exactly representable multiple of 1/64.
    double h = (i * 0.03125f + 0.015625f) - t;
    // Use the same small argument h to recover exp(-t)/2 for the recurrence.
    double coeff[7];
    coeff[0] = 1.;
#pragma unroll
    for (int n = 1; n <= 6; ++n) {
        coeff[n] = coeff[n-1] / n;
    }
    float eh = coeff[6];
    // The FP64 fallback must keep the cubic coefficient in double.
    // Only terms weighted by |h|^4/4! < 2.5e-9 use float here.
    auto tail = boys_taylor<M>.tail[i];
    float fh = tail.c[3];
#pragma unroll
    for (int n = 5; n >= 4; --n) {
        fh = tail.c[n-3] + (float)h * fh;
        eh = (float)coeff[n] + (float)h * eh;
    }
    f = fh;
    e = eh;
#pragma unroll
    for (int n = 3; n >= 0; --n) {
        f = boys_taylor<M>.c[n][i] + h*f;
        e = coeff[n] + h*e;
    }
    e *= boys_taylor<M>.exp_half[i];
}

#ifdef MD_J_MIXED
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

template<int M>
__device__ static inline void paired_seed(ffloat t, ffloat &v, ffloat &e)
{
    int i = (int)(32*t.hi);
    ffloat h = ffloat_add({i * 0.03125f + 0.015625f, 0.f}, {-t.hi, -t.lo});
    auto a = boys_taylor<M>.low[i];
    auto b = boys_taylor<M>.residual[i];
    auto tail = boys_taylor<M>.tail[i];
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
__device__ static inline void boys_paired(ffloat *out, ffloat inv,
                                          ffloat rr, ffloat fac)
{
    ffloat cap = paired_product(rr, split_double(1./59.984375));
    ffloat theta;
    ffloat st = paired_rsqrt(inv.hi < cap.hi ? cap : inv, theta);
    ffloat arg = paired_product(theta, rr);
    ffloat v, extra;
    paired_seed<M>(arg, v, extra);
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
#endif

template<int M>
__device__ static void boys_unrolled(double *out, double p2, double q2, double rr,
                                     double omega, double fac)
{
    // p2 and q2 are the inverse pair exponents.
    // Beyond the final midpoint, the relative upper gamma tail is below
    // 1.2e-16 through order nine. There theta^(n+1/2) F_n(theta*rr)
    // depends only on rr, so cap theta to keep every lane on the same path.
    double inv_theta = p2 + q2;
    if (omega != 0) {
        double s = rsqrt(inv_theta);
        boys_fn(out, s*s, rr, omega, fac*s, M, 0, 1);
        return;
    }
    double sqrt_theta = rsqrt(fmax(inv_theta, rr * (1./59.984375)));
    double theta = sqrt_theta * sqrt_theta;
    double t = theta * rr;
    fac *= sqrt_theta;
    double f, e;
    boys_seed<M>(t, f, e);
    out[M] = f;
#pragma unroll
    for (int n = M-1; n >= 0; --n) {
        f = fma(t, f, e) * (1. / (n + .5));
        out[n] = f;
    }
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        out[n] *= fac;
        fac *= -2. * theta;
    }
}

#ifdef MD_J_MIXED
template<int M>
__device__ static inline void boys_small(float *f, float p2, float q2,
                                         float rr, float fac)
{
    float st = rsqrtf(fmaxf(p2 + q2, rr*(1.f/59.984375f)));
    float theta = st*st;
    float t = rr*theta;
    int i = (int)(32*t);
    float h = (i*0.03125f + 0.015625f) - t;
    auto c = boys_taylor<M>.low[i];
    float v = c.f + h*(c.df + h*(c.ddf + h*boys_taylor<M>.tail[i].c[0]));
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
#endif

__host__ __device__ static constexpr int nf3(int l)
{
    return (l+1)*(l+2)*(l+3)/6;
}

// Hermite components have z varying fastest, then y, then x.
struct Component {
    int x, y, z;
};

template<int L>
struct HermiteComponents {
    Component xyz[nf3(L)];
    __host__ __device__ constexpr HermiteComponents() : xyz{} {
        int i = 0;
        for (int x = 0; x <= L; ++x) {
            for (int y = 0; y <= L-x; ++y) {
                for (int z = 0; z <= L-x-y; ++z) {
                    xyz[i++] = {x,y,z};
                }
            }
        }
    }
};

template<int L>
__device__ static constexpr int addr(int x, int y, int z)
{
    int l = L - x;
    return nf3(L) - nf3(l) + (l+1)*(l+2)/2 - (l-y+1)*(l-y+2)/2 + z;
}

template<int M, typename T>
__device__ static inline void hermite_R(T *r, const T *f, T x, T y, T z)
{
    constexpr HermiteComponents<M> terms;
    r[0] = f[M];
    // Work backwards so the lower components of R^(n+1) are still live.
#pragma unroll
    for (int n = M-1; n >= 0; --n) {
#pragma unroll
        for (int i = nf3(M)-1; i > 0; --i) {
            Component a = terms.xyz[i];
            if (a.x + a.y + a.z > M-n) continue;
            // Prefer a first derivative, then a second derivative, to
            // avoid non-unit multipliers on mixed components.
            if (a.x && (!a.y || a.x <= a.y) && (!a.z || a.x <= a.z)) {
                r[i] = x * r[addr<M>(a.x-1, a.y, a.z)];
                if (a.x > 1) r[i] += (a.x-1) * r[addr<M>(a.x-2, a.y, a.z)];
            } else if (a.y && (!a.z || a.y <= a.z)) {
                r[i] = y * r[addr<M>(a.x, a.y-1, a.z)];
                if (a.y > 1) r[i] += (a.y-1) * r[addr<M>(a.x, a.y-2, a.z)];
            } else {
                r[i] = z * r[i-1];
                if (a.z > 1) r[i] += (a.z-1) * r[i-2];
            }
        }
        r[0] = f[n];
    }
}

// Index of a first through fourth derivative along the specified axes.
template<int L>
__device__ static constexpr int derivative(int i, int j=-1, int k=-1, int l=-1)
{
    return addr<L>((i==0)+(j==0)+(k==0)+(l==0),
                   (i==1)+(j==1)+(k==1)+(l==1),
                   (i==2)+(j==2)+(k==2)+(l==2));
}

// Restore the factorials of repeated indices for the cubic tensor.
__device__ static constexpr int cubic_factor(int i, int j, int k)
{
    return (i == j ? 2 : 1) * (1 + (i == k) + (j == k));
}

__device__ static constexpr int quartic_factor(int i, int j, int k, int l)
{
    return cubic_factor(i,j,k) * (1 + (i == l) + (j == l) + (k == l));
}

// Trace the two repeated indices of a cubic coefficient tensor once per pair.
__device__ static inline void cubic_trace(double *out, const double *d, int stride)
{
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        double a = 0.;
#pragma unroll
        for (int j = 0; j < 3; ++j)
            a += cubic_factor(i,j,j) * d[derivative<3>(i,j,j)];
        out[i*stride] = a;
    }
}

template<class T>
__device__ static inline T third_factor() { return T(1./3.); }
#ifdef MD_J_MIXED
template<>
__device__ inline ffloat third_factor<ffloat>() { return split_double(1./3.); }
#endif

// Contract the source polynomial before forming the target derivatives.
// p points from the target to the source, so odd target orders change sign.
// For the quartic tensor Q the trace terms multiply F_2 and F_3.
// Project Q on p one index at a time, reusing each partial derivative
// for the next lower degree (Euler's identity for homogeneous terms).
template<int SRC, int DST, class T>
__device__ static inline void contract_polynomial(T *out, const T *d,
                                                 const T *f, T x, T y, T z,
                                                 const T *pre=nullptr, int stride=0)
{
    T p[3] = {x, y, z};
    T g[3], h[3][3] = {}, cp[3][3] = {}, hp[3] = {}, cpp[3] = {};
    T qp[3][3][3] = {}, qpp[3][3] = {}, qppp[3] = {};
    T a = {}, b = {}, c = {}, q = {};
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        g[i] = d[derivative<SRC>(i)];
        a += p[i] * g[i];
        if (SRC >= 2) {
            T trace = {}, qtrace_p = {};
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                h[i][j] = (i == j ? 2 : 1) * d[derivative<SRC>(i,j)];
                hp[i] += h[i][j] * p[j];
                if (SRC >= 3) {
                    T qtrace = {};
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        T v = cubic_factor(i,j,k) * d[derivative<SRC>(i,j,k)];
                        cp[i][j] += v * p[k];
                        if ((SRC != 3 || !pre) && j == k) trace += v;
                        if (SRC == 4) {
#pragma unroll
                            for (int l = 0; l < 3; ++l) {
                                T u = quartic_factor(i,j,k,l) * d[derivative<SRC>(i,j,k,l)];
                                qp[i][j][k] += u * p[l];
                                if (k == l) qtrace += u;
                            }
                            qpp[i][j] += qp[i][j][k] * p[k];
                        }
                    }
                    cpp[i] += cp[i][j] * p[j];
                    if (SRC == 4) {
                        qpp[i][j] *= .5f;
                        qppp[i] += qpp[i][j] * p[j];
                        cp[i][j] += .5f * qtrace;
                        qtrace_p += p[j] * qtrace;
                        if (i == j) b += .25f * qtrace;
                    }
                }
            }
            if (SRC == 3 && pre) trace = pre[i*stride];
            a += .5f * h[i][i];
            b += p[i] * (hp[i] + trace);
            hp[i] += .5f * trace;
            cpp[i] *= .5f;
            if (SRC == 4) {
                c += p[i] * (cpp[i] + .75f * qtrace_p);
                cpp[i] += .5f * qtrace_p;
                qppp[i] *= third_factor<T>();
                q += p[i] * qppp[i];
            } else {
                c += p[i] * cpp[i];
            }
        }
    }
    b *= .5f;
    c *= third_factor<T>();
    q *= .25f;
    // T_m = d(grad) F_m. Differentiate using grad F_m = p F_(m+1).
    T t[5], w[4][3], grad[4][3];
#pragma unroll
    for (int m = 0; m <= DST; ++m) {
        t[m] = d[0] * f[m] + a * f[m+1];
        if (SRC >= 2) t[m] += b * f[m+2];
        if (SRC >= 3) t[m] += c * f[m+3];
        if (SRC == 4) t[m] += q * f[m+4];
    }
    out[0] += t[0];
#pragma unroll
    for (int m = 0; m < DST; ++m) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            w[m][i] = g[i] * f[m+1];
            if (SRC >= 2) w[m][i] += hp[i] * f[m+2];
            if (SRC >= 3) w[m][i] += cpp[i] * f[m+3];
            if (SRC == 4) w[m][i] += qppp[i] * f[m+4];
            grad[m][i] = p[i] * t[m+1] + w[m][i];
            if (m == 0) out[derivative<DST>(i)] -= grad[m][i];
        }
    }
    T hess[3][3][3], v[3][3][3];
#pragma unroll
    for (int m = 0; m < DST-1; ++m) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j <= i; ++j) {
                v[m][i][j] = h[i][j] * f[m+2];
                if (SRC >= 3) v[m][i][j] += cp[i][j] * f[m+3];
                if (SRC == 4) v[m][i][j] += qpp[i][j] * f[m+4];
                T r = v[m][i][j] + p[i] * grad[m+1][j] + p[j] * w[m+1][i];
                hess[m][i][j] = i == j ? r + t[m+1] : r;
                if (m == 0) out[derivative<DST>(i,j)] += hess[m][i][j];
            }
        }
    }
    T third[3][3][3], dw[3][3][3], u[3][3][3];
#pragma unroll
    for (int m = 0; m < DST-2; ++m) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j <= i; ++j) {
#pragma unroll
                for (int k = 0; k <= j; ++k) {
                    T g3 = {};
                    if (SRC >= 3) g3 = cubic_factor(i,j,k) * d[derivative<SRC>(i,j,k)] * f[m+3];
                    if (SRC == 4) g3 += qp[i][j][k] * f[m+4];
                    T h3 = p[j] * (p[k] * w[m+2][i] + v[m+1][i][k]) + p[k] * v[m+1][i][j];
                    if (j == k) h3 += w[m+1][i];
                    T r = p[i] * hess[m+1][j][k] + h3;
                    if (i == j) r += grad[m+1][k];
                    if (i == k) r += grad[m+1][j];
                    if (m == 0) {
                        out[derivative<DST>(i,j,k)] -= r + g3;
                    } else {
                        u[i][j][k] = g3;
                        dw[i][j][k] = h3 + g3;
                        third[i][j][k] = r + g3;
                    }
                }
            }
        }
    }
    if (DST == 4) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j <= i; ++j) {
#pragma unroll
                for (int k = 0; k <= j; ++k) {
#pragma unroll
                    for (int l = 0; l <= k; ++l) {
                        T r = p[i] * third[j][k][l] + p[j] * dw[i][k][l]
                                 + p[k] * (p[l] * v[2][i][j] + u[i][j][l]) + p[l] * u[i][j][k];
                        if (i == j) r += hess[1][k][l];
                        if (i == k) r += hess[1][j][l];
                        if (i == l) r += hess[1][j][k];
                        if (j == k) r += p[l]*w[2][i] + v[1][i][l];
                        if (j == l) r += p[k]*w[2][i] + v[1][i][k];
                        if (k == l) r += v[1][i][j];
                        if (SRC == 4) r += quartic_factor(i,j,k,l)*d[derivative<SRC>(i,j,k,l)]*f[4];
                        out[derivative<DST>(i,j,k,l)] += r;
                    }
                }
            }
        }
    }
}

__host__ __device__ static constexpr int ij_reduction_width(int l)
{
    return l >= 3 ? 8 : (l ? 4 : 1);
}

// A 16-lane row reduces C independent components. Each exchange splits
// their ownership between the two halves and keeps the same addition tree.
template<int C, int STRIDE = 1>
__device__ static inline void reduce_row(double *out, double *values, int count, bool valid)
{
    setup_context();
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int W = N/C;
    int tx = threadIdx_x;
#pragma unroll
    for (int split = C/2; split > 0; split /= 2) {
        int offset = W * split;
        bool high = tx & offset;
#pragma unroll
        for (int i = 0; i < split; ++i) {
            double a = values[i];
            double b = values[i+split];
            double send = high ? a : b;
#ifdef USE_SYCL
            double other = sycl::permute_group_by_xor(item.get_sub_group(), send, offset);
#else
            double other = __shfl_xor_sync(~lane_mask_t(0), send, offset, N);
#endif
            values[i] = (high ? b : a) + other;
        }
    }
    double v = values[0];
    for (int offset = W/2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(~lane_mask_t(0), v, offset, W);
    }
    if (valid && tx % W == 0 && tx/W < count) {
        atomicAdd(out+STRIDE*(tx/W), v);
    }
}

#ifdef MD_J_MIXED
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
    int bits = __funnelshift_rc(m << 5, 0, k);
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

#endif

// The precision pass already visits each pair once. Reuse its
// center and inverse powers in every active block of the mixed kernel.
__device__ static inline void stage_pair(double *out, int stride, RysIntEnvVars envs,
                                        int *pairs, int i, int n, const double *data)
{
    if (!data) {
        load_pair<true>(out, stride, envs, pairs, i, n);
        return;
    }
    const double *src = data + i/16*80 + i%16;
#pragma unroll
    for (int j = 0; j < 5; ++j) out[j*stride] = src[j*16];
}

#ifdef MD_J_MIXED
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
#endif

template<int LIJ, int LKL, int TILEY, bool SMALL>
#if defined(MD_J_MIXED) && CUDA_VERSION >= 12040
__global__ __maxnreg__(SMALL ? (LIJ+LKL <= 2 ? 64 : LIJ+LKL == 3 ? 80 : LIJ+LKL <= 5 || (LIJ+LKL == 6 && LKL >= 2) ? 128 : 255) :
                       (LIJ + LKL == 2 && LKL == 1) ? 80 :
                       (LIJ <= 3 && LIJ + LKL <= 4) ? 128 : 255) static
#else
__global__ static
#endif
void md_j_unrolled_kernel(RysIntEnvVars envs, JKMatrix jk, MDBoundsInfo bounds,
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
#ifdef MD_J_MIXED
    constexpr bool mixed = LIJ <= 6 && LKL <= 4 && M <= 9;
#else
    constexpr bool mixed = false;
#endif
    constexpr bool paired = LIJ <= 5 && mixed && M <= 8 && !SMALL;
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
            if (mixed && wi) {
                const float *u = wi + blockIdx_x*3;
                const float *v = wk + (kl_block*TILEY+batch)*3;
                // The depth of both recurrences decreases with target
                // order. Charge alpha[target] times the source allowance.
                constexpr float alpha[7] = {.5f, .5625f, .625f, .6875f, .8125f, .9375f, 1.f};
                small = u[0]*v[1] < 1.f/alpha[LIJ] && v[0]*u[1] < 1.f/alpha[LKL];
                if constexpr (paired) {
                    // Include the correction sum for the longest allowed
                    // source dot at this target degree.
                    constexpr float ratio[] = {.6875f, .71875f, .78125f, .875f, 1.f, 1.1875f, 1.4375f};
                    mid = u[0]*v[2] < 0x1p20f/ratio[LIJ] && v[0]*u[2] < 0x1p20f/ratio[LKL];
                }
            }
        }
        if (paired) medium |= (Mask)__ballot_sync(~lane_mask_t(0), mid) << off;
        if (mixed && jk.omega == 0) keep &= (SMALL == small);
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
#ifdef MD_J_MIXED
            if constexpr (SMALL) {
                stage_single(Rq+i, KL, gk, kl0+i, gi+ij0*5, 1.);
            } else
#endif
            {
                stage_pair(Rq+i, KL, envs, bounds.pair_kl_mapping, kl0+i, bounds.npairs_kl, mixed ? gk : NULL);
#ifdef MD_J_MIXED
                if (paired && wi) stage_powers(Rq+i, KL);
#endif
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
#ifdef MD_J_MIXED
        if constexpr (SMALL) {
            stage_single(Rp+tx, N, gi, task_ij, gi+ij0*5, PI_FAC);
        } else
#endif
        {
            stage_pair(Rp+tx, N, envs, bounds.pair_ij_mapping, task_ij, bounds.npairs_ij, mixed ? gi : NULL);
            Rp[tx+4*N] *= PI_FAC;
#ifdef MD_J_MIXED
            if (paired && wi) stage_powers(Rp+tx, N);
#endif
        }
    }
#ifdef MD_J_MIXED
    const ffloat *dens = reinterpret_cast<const ffloat *>(dm32);
    constexpr bool reuse = SMALL && LIJ <= 2;
    float dij0[reuse ? nf3(LIJ) : 1];
    if constexpr (reuse) {
#pragma unroll
        for (int i = 0; i < nf3(LIJ); ++i)
            dij0[i] = dens[ij_loc+i].hi;
    }
#endif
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
#ifdef MD_J_MIXED
        float small_fac = 0.f;
        if constexpr (SMALL) {
            small_fac = __int_as_float(__double2loint(Rp[tx+3*N])) *
                        __int_as_float(__double2loint(Rq[j+3*KL]));
            if (same && task_ij <= task_kl) small_fac *= task_ij < task_kl ? 0.f : .5f;
        } else if (!paired || !(medium & 1))
#endif
        {
            fac = Rp[tx+4*N] * Rq[j+4*KL];
            if (same) {
                if (task_ij == task_kl) fac *= .5;
                else if (task_ij < task_kl) fac = 0.;
            }
        }
        double x = Rp[tx] - Rq[j];
        double y = Rp[tx+N] - Rq[j+KL];
        double z = Rp[tx+2*N] - Rq[j+2*KL];
        constexpr int C = LKL >= 3 ? 16 : LKL == 2 ? 8 : LKL ? 4 : 1;
        double vj_kl[(nf3(LKL)+3)/4*4] = {};
        constexpr bool polynomial = (LIJ == 1 && LKL == 1) ||
                                    (LIJ == 2 && (LKL == 1 || LKL == 2)) ||
                                    (LIJ == 3 && LKL >= 2) ||
                                    (LIJ == 4 && LKL >= 2);
#ifdef MD_J_MIXED
        if constexpr (SMALL) {
            float xx = center_difference(Rp[tx], Rq[j]);
            float yy = center_difference(Rp[tx+N], Rq[j+KL]);
            float zz = center_difference(Rp[tx+2*N], Rq[j+2*KL]);
            float ff[M+1];
            float p2 = __int_as_float(__double2hiint(Rp[tx+3*N]));
            float q2 = __int_as_float(__double2hiint(Rq[j+3*KL]));
            boys_small<M>(ff, p2, q2, xx*xx+yy*yy+zz*zz, small_fac);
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
            boys_paired<M>(fs, ffloat_add(a, b), paired_norm(xx,yy,zz), scale);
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
        } else
#endif
        {
            double f[2*(M+1)], r[nf3(M)];
            boys_unrolled<M>(f, Rp[tx+3*N], Rq[j+3*KL], x*x+y*y+z*z, jk.omega, fac);
            if (polynomial && jk.omega == 0) {
                contract_polynomial<LKL, LIJ>(vj_ij, jk.dm+kl_loc, f, -x, -y, -z,
                                              LKL == 3 ? tr_k+j : nullptr, KL);
                contract_polynomial<LIJ, LKL>(vj_kl, jk.dm+ij_loc, f, x, y, z,
                                              LIJ == 3 ? tr_i+tx : nullptr, N);
            } else {
                hermite_R<M>(r, f, x, y, z);
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) {
                    Component a = ij.xyz[i];
#pragma unroll
                    for (int k = 0; k < nf3(LKL); ++k) {
                        Component b = kl.xyz[k];
                        double s = r[addr<M>(a.x+b.x, a.y+b.y, a.z+b.z)];
                        if ((b.x + b.y + b.z) & 1) s = -s;
                        vj_kl[k] += s * jk.dm[ij_loc+i];
                        vj_ij[i] += s * jk.dm[kl_loc+k];
                    }
                }
            }
        }
        if (mixed && (LKL == 0 || (LKL == 1 && (SMALL || LIJ <= 2))) && wi) {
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
#pragma unroll
            for (int k = 0; k+C <= nf3(LKL); k += C) {
                reduce_row<C>(jk.vj+kl_loc+k, vj_kl+k, C, valid_kl);
            }
            constexpr int rem = nf3(LKL) % C;
            if constexpr (rem) {
                constexpr int k = nf3(LKL) - rem;
                reduce_row<(rem == 2 ? 2 : 4)>(jk.vj+kl_loc+k, vj_kl+k, rem, valid_kl);
            }
        }
    }

    // Transpose the ij sums through the shared cache so the same row
    // reduction can be used. XOR the coordinates to avoid bank conflicts.
    constexpr int B = ij_reduction_width(LIJ);
    bool valid = ij0+ty < bounds.npairs_ij;
    int loc = bounds.pair_ij_loc[valid ? ij0+ty : ij0];
#pragma unroll
    for (int i = 0; i < nf3(LIJ); i += B) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < B && i+j < nf3(LIJ); ++j) {
            Rq[ty*N+(tx^ty)+j*N*N] = vj_ij[i+j];
        }
        __syncthreads();
        double v[B] = {};
#pragma unroll
        for (int j = 0; j < B && i+j < nf3(LIJ); ++j) {
            v[j] = Rq[tx*N+(tx^ty)+j*N*N];
        }
        reduce_row<B>(jk.vj+loc+i, v, nf3(LIJ)-i, valid);
    }
}

template<int LIJ, int LKL, int TILEY>
static int launch_md_j(RysIntEnvVars *envs, JKMatrix *jk, MDBoundsInfo *bounds,
                       float *q_cond_ij, float *q_cond_kl, cudaStream_t stream,
                       const float *dm32, const float *wi, const float *wk,
                       const double *gi, const double *gk)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int kl = TILEY*N;
#ifdef MD_J_MIXED
    constexpr int slots = LIJ <= 5 && LIJ+LKL <= 8 ? 7 : 5;
    constexpr int cache = slots*(kl+N);
#else
    constexpr int cache = 5*(kl+N);
#endif
    constexpr int reduction = ij_reduction_width(LIJ)*N*N;
    constexpr int trace_len = LIJ >= 3 && LIJ <= 4 && LKL >= 2
            ? ((LIJ == 3 ? 3*N : 0) + (LKL == 3 ? 3*kl : 0)) : 0;
    constexpr int bytes = (cache + trace_len > reduction ? cache + trace_len : reduction) * sizeof(double);
    auto blocks = md_j_grid((bounds->npairs_ij + N-1)/N, (bounds->npairs_kl + kl-1)/kl);
    auto threads = make_block(N, N);
    LAUNCH_KERNEL((md_j_unrolled_kernel<LIJ, LKL, TILEY, false>), blocks, threads, bytes, stream,
                  *envs, *jk, *bounds, q_cond_ij, q_cond_kl, dm32, wi, wk, gi, gk);
#ifdef MD_J_MIXED
    if (wi && jk->omega == 0) {
        constexpr int M = LIJ + LKL;
        constexpr int tile = M <= 3 ? 32 : M <= 5 ? 16 : M <= 7 ? 8 : 4;
        constexpr int width = tile*N;
        blocks = md_j_grid((bounds->npairs_ij + N-1)/N, (bounds->npairs_kl + width-1)/width);
        constexpr int packed = 4*(width+N);
        constexpr int short_bytes = (packed > reduction ? packed : reduction) * sizeof(double);
        LAUNCH_KERNEL((md_j_unrolled_kernel<LIJ, LKL, tile, true>), blocks, threads, short_bytes, stream,
                      *envs, *jk, *bounds, q_cond_ij, q_cond_kl, dm32, wi, wk, gi, gk);
    }
#endif
    return 1;
}

int md_j_unrolled(RysIntEnvVars *envs, JKMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, double omega, cudaStream_t stream,
                  const float *dm32, const float *wi, const float *wk,
                  const double *gi, const double *gk)
{
#define LAUNCH(I, K, T) case I*11+K: return launch_md_j<I, K, T>(envs, jk, bounds, q_cond_ij, q_cond_kl, stream, dm32, wi, wk, gi, gk)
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

#ifdef MD_J_MIXED
// Bound one direction of a tile by max(target) * sum(source).
// u scales a derivative and w splits the exponent prefactor between pairs.
// These bounds include the absolute Hermite terms up to combined order 9.
__global__ static void md_j_pair_norm(double *out, RysIntEnvVars envs, int *pairs,
                                      const int *loc, const double *dm, const double *norm,
                                      const MDPairGroup *groups, ffloat *split, double *geometry)
{
    setup_context();
    const MDPairGroup &group = groups[blockIdx_y];
    int count = group.count, l = group.li, k = group.lj;
    int i = global_x;
    if (i >= ((count+15) & ~15) || l+k > 6) return;
    pairs += group.pair0;
    loc += group.pair0;
    out += group.tile0*3;
    geometry += group.tile0*80;
    load_pair<true>(geometry + i/16*80 + i%16, 16, envs, pairs, i, count);
    double b = 0., a = 0.;
    if (i < count) {
        int ij = pairs[i];
        int m = ij / envs.nbas, n = ij % envs.nbas;
        const int *si = envs.bas + m*BAS_SLOTS;
        const int *sj = envs.bas + n*BAS_SLOTS;
        const double *env = envs.env;
        double ai = env[si[PTR_EXP]], aj = env[sj[PTR_EXP]], p = ai + aj;
        double d = 0., rr = 0.;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            double x = env[si[PTR_BAS_COORD]+j] - env[sj[PTR_BAS_COORD]+j];
            rr += x*x;
            d = fmax(d, fabs(x));
        }
        // After scaling a derivative by sqrt(2p), the residual factor
        // includes (q/(p+q))^(i/2+1/4) (p/(p+q))^(j/2+1/4) sqrt(2).
        // Maximize over p/q. For n=i+j, r=n-2k also maximize over x>=0:
        // integral_0^1 t^n exp(-(xt)^2/2) sum_k n!(xt)^r/(r!2^k k!) dt.
        // g[i]*g[j] bounds the product of both maxima for i,j <= 6 and i+j <= 9.
        constexpr double g1 = .445, g2 = .582, g3 = 1.10, g4 = 2.57;
        constexpr double g5 = 7., g6 = 20.;
        double w = sqrt(PI_FAC / sqrt(2.)) * rsqrt(sqrt(p)) / p;
        double u = rsqrt(2.*p);
        double x = aj/p*d, y = ai/p*d;
        double coeff = fabs(env[si[PTR_COEFF]] * env[sj[PTR_COEFF]]);
        b = w * coeff * exp(-ai*aj/p * rr);
        if (m == n) b *= .5;
        // Expand (x+u*t)^l (y+u*t)^k. Each power of t contributes
        // a derivative or pairs with another power in the same term.
        double c[7] = {1.};
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            if (j < l+k) {
                double d = j < l ? x : y;
#pragma unroll
                for (int h = j+1; h > 0; --h) c[h] = c[h]*d + c[h-1]*u;
                c[0] *= d;
            }
        }
        b *= c[0] + c[1]*g1 + c[2]*(1.+g2) + c[3]*(3.*g1+g3)
           + c[4]*(3.+6.*g2+g4) + c[5]*(15.*g1+10.*g3+g5)
           + c[6]*(15.+45.*g2+15.*g4+g6);
        // The transformed source already includes the E coefficients.
        double r[7] = {1., g1/u, 2.*g2*p, 2.*g3*p/u, 4.*g4*p*p,
                       4.*g5*p*p/u, 8.*g6*p*p*p};
        int offset = loc[i];
        for (int j = 0; j <= l+k; ++j)
        for (int t = j; t <= l+k; ++t)
        for (int h = t; h <= l+k; ++h) {
            double value = dm[offset];
            split[offset++] = double_to_ffloat(value);
            a += fabs(value) * r[h];
        }
        a *= w;
        // Bound the dynamic range of every unscaled FP32 intermediate.
        // Reject the entire tile if the bound is inconclusive.
        if (!(p >= 0x1p-8 && p <= 0x1p16 && b <= 0x1p20 && a <= 0x1p20)) {
            b = a = INFINITY;
        }
        b *= norm[m] * norm[n];
    }
    lane_mask_t mask = (lane_mask_t)0xffffU << (threadIdx_x % WARP_SIZE / 16 * 16);
#pragma unroll
    for (int j = 8; j; j >>= 1) {
        b = fmax(b, __shfl_down_sync(mask, b, j, 16));
        a += __shfl_down_sync(mask, a, j, 16);
    }
    if (i % 16 == 0) {
        // The error of a compensated dot grows faster with length.
        // The single weights multiply 256u, the paired weights
        // multiply 4096u^2, where u = 2^-24. Their ratio is 2^20.
        // Weight each source before the two cumulative sums.
        constexpr double single[7] = {.4375, .5, .625, .75, 1., 1.25, 1.625};
        constexpr double paired[7] = {.0859375, .12890625, .2265625, .48046875,
                                      1.10546875, 1.015625, 1.8359375};
        out[i/16*3] = b;
        out[i/16*3+1] = a * single[l+k];
        out[i/16*3+2] = a * paired[l+k];
    }
}

extern "C" int MD_j_pair_norm(double *out, RysIntEnvVars *envs, int *pairs,
                              const int *loc, const double *dm, const double *norm,
                              const MDPairGroup *groups, int n_groups, int count, cudaStream_t stream,
                              ffloat *split, double *geometry)
{
    auto blocks = make_grid((count+255)/256, n_groups);
    auto threads = make_block(256);
    LAUNCH_KERNEL(md_j_pair_norm, blocks, threads, 0, stream,
                  out, *envs, pairs, loc, dm, norm, groups, split, geometry);
    return cudaGetLastError() != cudaSuccess;
}
#endif
