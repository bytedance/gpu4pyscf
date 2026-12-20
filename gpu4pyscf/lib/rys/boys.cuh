/*
 * Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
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

#pragma once

#include <math.h>
#include "gpu_compat.h"

constexpr int BOYS_MAX_ORDER = 16;

// Replacing the Boys integral's upper limit of 1 by infinity drops a
// fraction Q of the extended integral. Higher orders need larger t.
// Q(m+1/2, t) < 3.5e-17 at this cutoff for every m from 0 through 16.
__host__ __device__ constexpr int boys_cutoff(int m) { return 44 + 2*m; }
constexpr int BOYS_INTERVALS = 32 * boys_cutoff(BOYS_MAX_ORDER);

// F_m(x-h) = sum_n h^n F_{m+n}(x) / n!. With 32 intervals per unit,
// |h| <= 1/64 and truncating at n = 6 costs less than 4.7e-17 relative.
//
// For each order m and midpoint x, coefficient n means F_{m+n}(x)/n!.
// Field      Storage   Contents                           Used by
// c          FP64      coefficients 0..3                  FP64
// exp_half   FP64      exp(-x)/2 for downward recurrence  FP64
// tail       FP32      coefficients 3..6                  all precisions
// low        FP32      coefficients 0..2 and exp(-x)/2    plain and paired FP32
// residual   FP32      FP64 values minus low              paired FP32
struct BoysTaylor {
    double c[4][BOYS_INTERVALS];
    // The reduced-precision paths also need the cubic term in float.
    struct alignas(16) Tail { float c[4]; };
    Tail tail[BOYS_INTERVALS];
    double exp_half[BOYS_INTERVALS];
    struct alignas(16) Terms { float f, df, ddf, e; };
    Terms low[BOYS_INTERVALS], residual[BOYS_INTERVALS];
};

// Evaluate F_order(t) at the nearest midpoint, then recover the lower orders.
__device__ static inline void boys_taylor(const BoysTaylor &table, double *out,
                                          double t, int order, int stride)
{
    int i = (int)(32*t);
    // Interval i has width 1/32 and exact midpoint x = i/32 + 1/64.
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
    auto tail = table.tail[i];
    float fh = tail.c[3];
#pragma unroll
    for (int n = 5; n >= 4; --n) {
        fh = tail.c[n-3] + (float)h * fh;
        eh = (float)coeff[n] + (float)h * eh;
    }
    double f = fh;
    double e = eh;
#pragma unroll
    for (int n = 3; n >= 0; --n) {
        f = table.c[n][i] + h*f;
        e = coeff[n] + h*e;
    }
    e *= table.exp_half[i];
    out[order*stride] = f;
#pragma unroll
    for (int n = order-1; n >= 0; --n) {
        f = fma(t, f, e) * (1. / (n + .5));
        out[n*stride] = f;
    }
}

__device__ static inline void boys_values(const BoysTaylor *tables, double *out,
                                          double t, int order, int tid, int stride)
{
    if (t < boys_cutoff(order)) {
        boys_taylor(tables[order], out + tid, t, order, stride);
        return;
    }
    // F_0(t) ~ sqrt(pi/t)/2. The exponential term in the upward
    // recurrence is negligible for all orders through the requested one.
    double f = .886226925452758013 / sqrt(t);
    out[tid] = f;
    double inv_t = 1. / t;
    for (int n = 1; n <= order; ++n) {
        f *= (n - .5) * inv_t;
        out[tid + n*stride] = f;
    }
}
