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

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "gvhf-rys/vhf.cuh"
#include "gvhf-md/md_j.cuh"

#define RT2_MAX 9
static int host_Rt2_idx_offsets[] = {
0,1,5,15,35,70,126,210,330,
495,499,515,555,635,775,999,1335,1815,
2475,2485,2525,2625,2825,3175,3735,4575,5775,
7425,7445,7525,7725,8125,8825,9945,11625,14025,
17325,17360,17500,17850,18550,19775,21735,24675,28875,
34650,34706,34930,35490,36610,38570,41706,46410,53130,
62370,62454,62790,63630,65310,68250,72954,80010,90090,
103950,104070,104550,105750,108150,112350,119070,129150,143550,
163350,163515,164175,165825,169125,174900,184140,198000,217800,
245025,
};

int offset_for_Rt2_idx(int lij, int lkl)
{
    return host_Rt2_idx_offsets[lij*RT2_MAX+lkl];
}

int qd_offset_for_threads(int npairs, int threads)
{
    // Layered pyramid of warp-aligned npairs strata. Alignment unit is
    // MD_J_QD_ALIGN (defined in md_j.cuh) -- the host-side mirror of
    // `warpSize` (which is device-only and cannot be used here).
    int npairs_aligned = (npairs + (MD_J_QD_ALIGN - 1)) & ~(MD_J_QD_ALIGN - 1);
    int address = 0;
    for (int i = 1; i < threads; i *= 2) {
        address += npairs_aligned;
        npairs_aligned /= 2;
    }
    return address;
}

// Paired-FP32 (ffloat) is ~2.8x slower than native FP64 on 1:2 datacenter GPUs
// (V100/A100/H100), but much faster than FP64 on 1:32/1:64 GPUs (RTX/L40).
// Gate ffloat on hardware FP32:FP64 throughput ratio (overridable via env).
int md_use_ffloat()
{
    static int env_override = -2;
    if (env_override == -2) {
        const char *env = getenv("GPU4PYSCF_MD_FFLOAT");
        if (env && env[0] == '0') env_override = 0;
        else if (env && env[0] == '1') env_override = 1;
        else env_override = -1;
    }
    if (env_override >= 0) return env_override;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
    int dev = 0;
    cudaGetDevice(&dev);
    static int cached[64] = {};
    if (dev >= 0 && dev < 64 && cached[dev] != 0) {
        return cached[dev] > 0;
    }
    int ratio = 0;
    if (cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, dev) != cudaSuccess) {
        ratio = 32;
    }
    int use = (ratio >= 16) ? 1 : -1;
    if (dev >= 0 && dev < 64) cached[dev] = use;
    return use > 0;
#else
    return 1;
#endif
}
