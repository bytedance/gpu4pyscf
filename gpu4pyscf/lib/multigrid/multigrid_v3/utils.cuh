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

#pragma once

#include <cmath>
#include "constant_objects.cuh"
#include "warp_size.h"

constexpr int MGRID_SUBGROUP_SIZE = WARP_SIZE;
static_assert(MGRID_SUBGROUP_SIZE == 32 || MGRID_SUBGROUP_SIZE == 64);

// Lane mask for the warp reductions below and in the eval_* kernels.  Every lane
// of the warp reaches them (inactive shell pairs contribute 0), so the mask is the
// full warp, as before the HIP port.  __activemask() is equivalent but cost ~12%
// in eval_density_kernel on H200 (CUDA 12.8: extra registers, slower reduction).
// On wave64 the mask must have 64 bits (see WARP_FULL_MASK in gvhf-md).
#if WARP_SIZE == 64
#define MGRID_FULL_MASK 0xffffffffffffffffULL
#else
#define MGRID_FULL_MASK 0xffffffffU
#endif

template <typename T>
__host__ __device__ T distance_squared(const T x, const T y, const T z) {
  return x * x + y * y + z * z;
}

__device__ __forceinline__
void multiply(double aR, double aI, double bR, double bI, double &cR, double &cI)
{
    double outR = aR * bR - aI * bI;
    double outI = aR * bI + aI * bR;
    cR = outR;
    cI = outI;
}

__device__ __forceinline__
int warp_min_int(int val)
{
#ifdef USE_SYCL
    setup_context();
    return sycl::reduce_over_group(item.get_sub_group(), val, sycl::minimum<>());
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(MGRID_FULL_MASK, val);
#else
    for (int offset = MGRID_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
        val = min(val, __shfl_xor_sync(MGRID_FULL_MASK, val, offset, MGRID_SUBGROUP_SIZE));
    }
    return val;
#endif
}

__device__ __forceinline__
int warp_max_int(int val)
{
#ifdef USE_SYCL
    setup_context();
    return sycl::reduce_over_group(item.get_sub_group(), val, sycl::maximum<>());
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(MGRID_FULL_MASK, val);
#else
    for (int offset = MGRID_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
        val = max(val, __shfl_xor_sync(MGRID_FULL_MASK, val, offset, MGRID_SUBGROUP_SIZE));
    }
    return val;
#endif
}

// Grid geometry on a plane of fixed outer index.
// Cartesian grid step vectors in NumPy notation
struct PlaneClipGeom {
    // da, db, dc = cell.lattice_vectors() / mesh[:, None]
    // d_inner, d_mid = da, dc  # matrix and strain
    // d_inner, d_mid = db, dc  # density and tau
    // Unit normal to the plane spanned by d_inner and d_mid.
    float nx, ny, nz;
    // One middle-axis step projected perpendicular to d_inner.
    // Its length is the spacing between adjacent inner-axis grid lines.
    float px, py, pz;
    float inv_p_sq;  // 1 / dot(p, p)
};

inline PlaneClipGeom make_plane_clip_geom(const double *d_inner,
                                          const double *d_mid,
                                          double d_inner_sq)
{
    double nx = d_inner[1]*d_mid[2] - d_inner[2]*d_mid[1];
    double ny = d_inner[2]*d_mid[0] - d_inner[0]*d_mid[2];
    double nz = d_inner[0]*d_mid[1] - d_inner[1]*d_mid[0];
    double inv_n = 1.0 / std::sqrt(nx*nx + ny*ny + nz*nz);
    double proj = (d_inner[0]*d_mid[0] + d_inner[1]*d_mid[1] + d_inner[2]*d_mid[2]) / d_inner_sq;
    double px = d_mid[0] - proj * d_inner[0];
    double py = d_mid[1] - proj * d_inner[1];
    double pz = d_mid[2] - proj * d_inner[2];
    PlaneClipGeom g;
    g.nx = (float)(nx * inv_n);
    g.ny = (float)(ny * inv_n);
    g.nz = (float)(nz * inv_n);
    g.px = (float)px;
    g.py = (float)py;
    g.pz = (float)pz;
    g.inv_p_sq = (float)(1.0 / (px*px + py*py + pz*pz));
    return g;
}

// Clip the inclusive middle-axis range [range_start, range_stop] to this plane.
// (dx, dy, dz) points from the Gaussian center to the plane
// origin where the middle and inner grid indices are both zero.
__device__ __forceinline__
void clip_mid_axis_range(int &range_eff_start, int &range_eff_stop, bool lane_active,
                         float dx, float dy, float dz,
                         float aij, float theta_rr, float e_cutoff,
                         int range_start, int range_stop, const PlaneClipGeom &geom)
{
    // Empty range that does not affect warp min/max reductions.
    range_eff_start = range_stop + 1;
    range_eff_stop  = range_start - 1;
    if (!lane_active) return;
    float plane_dist = dx * geom.nx + dy * geom.ny + dz * geom.nz;
    float plane_min_exponent = theta_rr + aij * plane_dist * plane_dist;
    if (plane_min_exponent <= e_cutoff + 1e-3f) {
        float mid_peak = -(dx * geom.px + dy * geom.py + dz * geom.pz) * geom.inv_p_sq;
        float mid_radius = sqrtf(max(e_cutoff - plane_min_exponent + 1e-3f, 0.f)
                                 * geom.inv_p_sq / aij) + 1e-2f;
        int lo = max(range_start, (int)ceilf(mid_peak - mid_radius));
        int hi = min(range_stop, (int)floorf(mid_peak + mid_radius));
        if (lo <= hi) {
            range_eff_start = lo;
            range_eff_stop  = hi;
        }
    }
}

// Tighten inclusive grid bounds [a_start..c_stop] to the reciprocal-projected
// bounding box of the Gaussian sphere with exponent cutoff e_cutoff > theta_rr.
__device__ __forceinline__
void tighten_pair_abc_bounds(int &a_start, int &a_stop,
                             int &b_start, int &b_stop,
                             int &c_start, int &c_stop,
                             double xij, double yij, double zij,
                             double aij, double theta_rr, float e_cutoff,
                             int mesh_a, int mesh_b, int mesh_c)
{
    double r_cut = sqrt(((double)e_cutoff - theta_rr) / aij) + 1e-3;
    double b00 = c_reciprocal_lattice_vectors[0];
    double b01 = c_reciprocal_lattice_vectors[1];
    double b02 = c_reciprocal_lattice_vectors[2];
    double b10 = c_reciprocal_lattice_vectors[3];
    double b11 = c_reciprocal_lattice_vectors[4];
    double b12 = c_reciprocal_lattice_vectors[5];
    double b20 = c_reciprocal_lattice_vectors[6];
    double b21 = c_reciprocal_lattice_vectors[7];
    double b22 = c_reciprocal_lattice_vectors[8];
    double xp_f = xij * b00 + yij * b01 + zij * b02;
    double yp_f = xij * b10 + yij * b11 + zij * b12;
    double zp_f = xij * b20 + yij * b21 + zij * b22;
    double rx_f = r_cut * sqrt(b00*b00 + b01*b01 + b02*b02);
    double ry_f = r_cut * sqrt(b10*b10 + b11*b11 + b12*b12);
    double rz_f = r_cut * sqrt(b20*b20 + b21*b21 + b22*b22);
    a_start = max(a_start, (int)ceil((xp_f - rx_f) * mesh_a));
    a_stop  = min(a_stop,  (int)floor((xp_f + rx_f) * mesh_a));
    b_start = max(b_start, (int)ceil((yp_f - ry_f) * mesh_b));
    b_stop  = min(b_stop,  (int)floor((yp_f + ry_f) * mesh_b));
    c_start = max(c_start, (int)ceil((zp_f - rz_f) * mesh_c));
    c_stop  = min(c_stop,  (int)floor((zp_f + rz_f) * mesh_c));
}

__device__ __forceinline__
double reduce(double val, double *swap, int thread_id)
{
    setup_context();
    for (int offset = MGRID_SUBGROUP_SIZE/2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(MGRID_FULL_MASK, val, offset, MGRID_SUBGROUP_SIZE);
    }
    int lane = thread_id % MGRID_SUBGROUP_SIZE;
    int warp = thread_id / MGRID_SUBGROUP_SIZE;
    if (lane == 0) {
        swap[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim_x * blockDim_y * blockDim_z / MGRID_SUBGROUP_SIZE;
        val = (lane < nwarps) ? swap[lane] : 0.;
        for (int offset = MGRID_SUBGROUP_SIZE/2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(MGRID_FULL_MASK, val, offset, MGRID_SUBGROUP_SIZE);
        }
    }
    // Without this barrier the other warps can enter the next reduce and
    // overwrite swap[] before warp 0 has read it.
    __syncthreads();
    return val;
}
