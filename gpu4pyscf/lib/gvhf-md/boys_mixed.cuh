#pragma once
#include "gvhf-md/unrolled_md_j.cuh"
#include "gdft/ffloat.cuh"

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

template<>
__device__ inline ffloat third_factor<ffloat>() { return double_to_ffloat_fast(1./3.); }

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

__device__ static inline void ffloat_boys_seed(const BoysTaylor &table, ffloat t, ffloat &v, ffloat &e)
{
    int i = (int)(32*t.hi);
    // Use the exact midpoint i/32 + 1/64 and retain both parts of t in h.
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
    e = ffloat_mul_normalized(e, {a.e,b.e});
}

// Multiply the Boys prefactor by 2^shift to keep small values in the
// normal FP32 range. Undo the shift once per contracted output. ffloat
// needs more headroom for the low word, especially at order 8.
//
// LIJ+LKL   ffloat shift        Plain FP32 shift
// -------   -----------------   ----------------
// 0-4               0                   0
// 5-6              32                   0
// 7                32                  24
// 8                34                  24
// 9            unsupported             22
// At the upper exponent limit the ffloat scale stays below 2^127.
__host__ __device__ static constexpr int ffloat_boys_shift(int order)
{
    if (order == 8) return 34;
    if (order >= 5) return 32;
    return 0;
}

template<int M> static constexpr double ffloat_boys_scale = double(1ULL << ffloat_boys_shift(M));

template<int M>
__device__ static inline void boys_ffloat(const BoysTaylor &table, ffloat *out, ffloat inv,
                                          ffloat rr, ffloat fac)
{
    ffloat cap = ffloat_mul_normalized(rr, double_to_ffloat_fast(1./MD_J_BOYS_T_CAP));
    ffloat theta;
    ffloat st = ffloat_rsqrt(inv.hi < cap.hi ? cap : inv, theta);
    ffloat arg = ffloat_mul_normalized(theta, rr);
    ffloat v, extra;
    ffloat_boys_seed(table, arg, v, extra);
    out[M] = v;
#pragma unroll
    for (int n = M-1; n >= 0; --n) {
        v = ffloat_mul_normalized(positive_madd(arg, v, extra), double_to_ffloat_fast(1./(n+.5)));
        out[n] = v;
    }
    ffloat scale = ffloat_mul_normalized(fac, st);
    ffloat ratio = {-2.f*theta.hi, -2.f*theta.lo};
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        out[n] = ffloat_mul_normalized(out[n], scale);
        if (n < M) scale = ffloat_mul_normalized(scale, ratio);
    }
}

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
__device__ static inline double widen_normalized(ffloat s)
{
    // Put the signed residual into the low bits of the double. A
    // downward step at an exact power of two is half as wide.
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

template<int SHIFT>
__device__ static inline double widen_pair(ffloat x)
{
    return widen_normalized<SHIFT>(exact_add(x.hi, x.lo));
}
