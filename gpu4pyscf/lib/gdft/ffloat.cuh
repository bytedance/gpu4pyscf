/*
 * Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Float-float arithmetic represents a number as the sum of two FP32 words.
struct ffloat {
    float hi;
    float lo;
};

constexpr ffloat FFLOAT_ZERO = {0.0f, 0.0f};
constexpr ffloat FFLOAT_ONE = {1.0f, 0.0f};

__device__ __forceinline__ ffloat double_to_ffloat(double a)
{
    float hi = (float)a;
    float lo = (float)(a - (double)hi);
    return {hi, lo};
}

// Returns zero outside 2^-97 <= |x| < 2^127.
// Keep the nearest high word and compute its signed residual in
// units of 1/2^31 of an FP32 ulp. The shared leading bits cancel.
__device__ __forceinline__ ffloat double_to_ffloat_fast(double x)
{
    unsigned top = __double2hiint(x);
    unsigned exponent = (top >> 20) & 2047;
    if (exponent < 926 || exponent > 1149) return FFLOAT_ZERO;
    unsigned low = __double2loint(x);
    unsigned bits = ((top << 3) | (low >> 29)) - (896U << 23);
    bits += (low & 0x1fffffffU) > 0x10000000U - (bits & 1);
    float hi = __uint_as_float(bits | (top & 0x80000000U));
    int delta = (low << 2) - (bits << 31);
    unsigned scale = (top & 0x80000000U) | ((exponent - 919) << 23);
    return {hi, (__int2float_rn(delta)*0x1p-31f) * __uint_as_float(scale)};
}

__device__ __forceinline__ double ffloat_to_double(ffloat a)
{
    return (double)a.hi + (double)a.lo;
}

__device__ __forceinline__ ffloat exact_add(float a, float b)
{
    float s = __fadd_rn(a, b);
    float v = __fsub_rn(s, a);
    float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
    return {s, e};
}

__device__ __forceinline__ ffloat exact_add_ordered(float a, float b)
{ // assuming |a| >= |b|
    float s = __fadd_rn(a, b);
    float e = __fsub_rn(b, __fsub_rn(s, a));
    return {s, e};
}

__device__ __forceinline__ ffloat ffloat_sub_unnormalized(ffloat a, ffloat b)
{
    ffloat s = exact_add(a.hi, -b.hi);
    return {s.hi, __fadd_rn(s.lo, __fsub_rn(a.lo, b.lo))};
}

__device__ __forceinline__ ffloat ffloat_add_unnormalized(ffloat a, ffloat b)
{
    ffloat s = exact_add(a.hi, b.hi);
    return {s.hi, __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo))};
}

__device__ __forceinline__ ffloat ffloat_sqr_unnormalized(ffloat a)
{
    float p = __fmul_rn(a.hi, a.hi);
    float e = __fmaf_rn(a.hi, a.hi, -p);
    e = __fmaf_rn(2.0f * a.hi, a.lo, e);
    e = __fmaf_rn(a.lo, a.lo, e);
    return {p, e};
}

__device__ __forceinline__ ffloat ffloat_add(ffloat a, ffloat b)
{
    ffloat s = exact_add(a.hi, b.hi);
    float t = __fadd_rn(a.lo, b.lo);
    return exact_add_ordered(s.hi, __fadd_rn(s.lo, t));
}

__device__ __forceinline__ ffloat ffloat_mul(ffloat a, ffloat b)
{
    float p = __fmul_rn(a.hi, b.hi);
    float e = __fmaf_rn(a.hi, b.hi, -p);
    e = __fmaf_rn(a.hi, b.lo, e);
    e = __fmaf_rn(a.lo, b.hi, e);
    return {p, e};
}

__device__ __forceinline__ ffloat ffloat_mul_normalized(ffloat a, ffloat b)
{
    ffloat p = ffloat_mul(a, b);
    return exact_add_ordered(p.hi, p.lo);
}

// Compensate the reciprocal square root with the residual of
// 1 - x*y*y. Keep the exact low word of the rounded square.
__device__ __forceinline__ ffloat ffloat_rsqrt(ffloat x, ffloat &theta)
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

// Squared Euclidean norm.
__device__ __forceinline__ ffloat ffloat_norm2(ffloat x, ffloat y, ffloat z)
{
    ffloat xy = ffloat_add_unnormalized(ffloat_mul(x, x), ffloat_mul(y, y));
    return ffloat_add(xy, ffloat_mul(z, z));
}

__device__ __forceinline__ ffloat ffloat_rcp(ffloat a)
{
    float x0 = __fdividef(1.0f, a.hi);
    float r = __fmaf_rn(-a.lo, x0, __fmaf_rn(-a.hi, x0, 1.0f));
    return {x0, __fmul_rn(x0, r)};
}