/*
 * Copyright 2026 The PySCF Developers. All Rights Reserved.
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

#include <stdio.h>
#include "rys/boys.cuh"

__global__ static void init_boys_kernel(BoysTaylor *tables)
{
    setup_context();
    int tid = blockIdx_x * blockDim_x + threadIdx_x;
    int m = tid / BOYS_INTERVALS;
    int i = tid % BOYS_INTERVALS;
    BoysTaylor &table = tables[m];
    // One thread per order and interval. The midpoint (2*i+1)/64 is exact.
    double x = (i + .5) * 0.03125;
    // At x <= 76 the positive exponential series has relative tail
    // below 1.3e-24 after term 180. The Boys series converges faster.
    // Evaluate exp(x) and the positive series for F_{m+6}(x) in FP64.
    // Positive terms avoid cancellation. The tail estimate above covers
    // truncation only, so the stored values still carry FP64 roundoff.
    double e = 1., f = 1.;
    for (int k = 180; k > 0; --k) {
        e = 1. + x * e / k;
        f = 1. + x * f / (m + 6.5 + k);
    }
    e = .5 / e;
    table.exp_half[i] = e;
    // Start at j = m+6 (j+1/2 = m+6.5) for the sixth Taylor term.
    // Recur down without subtraction using F_{j-1} = (x F_j + e)/(j-1/2),
    // where e = exp(-x)/2. Store each F_{m+n} divided by n!.
    f *= e / (m + 6.5);
    double fact = 720.; // 6!
    for (int n = 6; n > 0; --n) {
        if (n >= 3) table.tail[i].c[n-3] = f / fact;
        if (n <= 3) table.c[n][i] = f / fact;
        f = (x * f + e) / (m + n - .5);
        fact /= n;
    }
    table.c[0][i] = f;
    table.low[i] = {(float)f, (float)table.c[1][i], (float)table.c[2][i], (float)e};
    table.residual[i] = {(float)(f - table.low[i].f), (float)(table.c[1][i] - table.low[i].df),
                         (float)(table.c[2][i] - table.low[i].ddf), (float)(e - table.low[i].e)};
}

extern "C" int init_boys_table(BoysTaylor **out, cudaStream_t stream)
{
    constexpr int orders = BOYS_MAX_ORDER + 1;
    BoysTaylor *buf = nullptr;
    cudaError_t err = cudaMalloc((void **)&buf, orders * sizeof(BoysTaylor));
    if (err == cudaSuccess) {
        static_assert(BOYS_INTERVALS % 128 == 0);
        auto grid = make_grid(orders * BOYS_INTERVALS / 128);
        auto block = make_block(128);
        LAUNCH_KERNEL(init_boys_kernel, grid, block, 0, stream, buf);
        err = cudaGetLastError();
        // Publish only after generation finishes so other streams can read the table.
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error initializing Boys table: %s\n", cudaGetErrorString(err));
        if (buf) cudaFree(buf);
        return 1;
    }
    *out = buf;
    return 0;
}
