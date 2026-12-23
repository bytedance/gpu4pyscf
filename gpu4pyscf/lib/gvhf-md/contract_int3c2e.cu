/*
 * Copyright 2025-2026 The PySCF Developers. All Rights Reserved.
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

#include "gvhf-md/contract_int3c2e.cuh"

extern "C" {
/**
 * Accumulate (ij|P) Dji for one transformed density. Mixed mode separates the first nij_low pair
 * batches so the low-order grid can run without dynamic shared memory.
 *
 * @param[in,out] vj                 Cartesian auxiliary output, accumulated across pair batches.
 * @param[in]     dm                 Orbital Hermite density, component-major within each batch.
 * @param[in]     n_dm               Number of input vectors, required to be one.
 * @param[in]     nk_low             Number of leading auxiliary batches through d shells.
 * @param[in]     envs               Sorted shell data and device pointers to basis parameters.
 * @param[in]     shm_size           Dynamic shared memory per general block in bytes.
 * @param[in]     nbatches_shl_pair  Number of orbital pair batches.
 * @param[in]     nbatches_ksh       Number of auxiliary shell batches.
 * @param[in]     shl_pair_offsets   Pair boundaries for batches of a common angular type.
 * @param[in]     ksh_offsets        Auxiliary batch boundaries in the combined shell list.
 * @param[in]     bas_ij_idx         Orbital shell pair ids encoded as i*envs.nbas+j.
 * @param[in]     pair_ij_loc        Cumulative Hermite counts giving the coefficient base of each
 *                                   batch.
 * @param[in]     nsp_lookup         Pairs per block indexed by (lij,lk), with L_AUX_MAX+1 columns.
 * @param[in]     centers            Pair planes, split inverse powers and auxiliary records. See
 *                                   PairGeometry.
 * @param[in]     npairs             Orbital pair count and stride of each FP64 pair plane.
 * @param[in]     omega              Range-separation parameter. Zero selects the full Coulomb
 *                                   operator.
 * @param[in]     boys               Device Boys tables indexed by total order.
 * @param[in]     mixed              Enable mixed arithmetic for eligible batches.
 * @param[in]     spherical          Nonzero when the auxiliary basis uses spherical projection.
 * @param[in]     nxyz               FP64 input length in doubles before the optional ffloat copy.
 * @param[in]     nij_low            Leading orbital pair batches (LIJ <= 2) on separate mixed grids.
 * @param[in]     ntasks             Number of FP64 tasks, ignored in mixed mode.
 * @param[in]     tasks              Host array of angular groups and their batch ranges.
 * @param[in]     stream             CUDA stream for asynchronous launches.
 * @return Zero on success, nonzero on a CUDA launch error.
 */
int contract_int3c2e_dm(double *vj, double *dm, int n_dm, int nk_low,
                        RysIntEnvVars *envs, int shm_size,
                        int nbatches_shl_pair, int nbatches_ksh,
                        int *shl_pair_offsets, int *ksh_offsets, uint32_t *bas_ij_idx,
                        int *pair_ij_loc, int *nsp_lookup, const double *centers, int npairs,
                        double omega, const BoysTaylor *boys, int mixed, int spherical,
                        int nxyz, int nij_low, int ntasks, const Fp64Task *tasks,
                        cudaStream_t stream)
{
    assert(n_dm == 1);
    ffloat *pack = mixed ? (ffloat *)(dm+nxyz) : nullptr;
    PairGeometry geom = {centers, npairs, pack, (bool)spherical};
    MDMatrix jk = {vj, dm, n_dm, omega, boys};
    if (mixed) {
        launch_mixed_dm(envs, jk, geom, nbatches_shl_pair, nbatches_ksh, shl_pair_offsets,
                        ksh_offsets, bas_ij_idx, pair_ij_loc, nsp_lookup, shm_size, nij_low, nk_low, stream);
    } else {
        launch_fp64(envs, jk, geom, true, ntasks, tasks, shl_pair_offsets, ksh_offsets,
                    bas_ij_idx, pair_ij_loc, nullptr, nsp_lookup, shm_size, stream);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in contract_int3c2e_dm, error message = %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

/**
 * Accumulate (ij|P) cP in orbital Hermite order for the reverse Et transform. The low-order
 * grid covers the intersection of the leading nij_low and nk_low batches in mixed mode.
 *
 * @param[in,out] vj                 Orbital Hermite output, accumulated across auxiliary batches.
 * @param[in]     auxvec             Auxiliary coefficients after the auxiliary Et transform.
 * @param[in]     n_dm               Number of input vectors, required to be one.
 * @param[in]     nk_low             Number of leading auxiliary batches through d shells.
 * @param[in]     envs               Sorted shell data and device pointers to basis parameters.
 * @param[in]     shm_size           Dynamic shared memory per general block in bytes.
 * @param[in]     nbatches_shl_pair  Number of orbital pair batches.
 * @param[in]     nbatches_ksh       Number of auxiliary shell batches.
 * @param[in]     shl_pair_offsets   Pair boundaries for batches of a common angular type.
 * @param[in]     ksh_offsets        Auxiliary batch boundaries in the combined shell list.
 * @param[in]     bas_ij_idx         Orbital shell pair ids encoded as i*envs.nbas+j.
 * @param[in]     pair_ij_loc        Cumulative Hermite counts giving the coefficient base of each
 *                                   batch.
 * @param[in]     aux_loc            Auxiliary Hermite offsets indexed relative to envs.nbas.
 * @param[in]     nsp_lookup         Pairs per block indexed by (lij,lk), with L_AUX_MAX+1 columns.
 * @param[in]     centers            Pair planes, split inverse powers and auxiliary records. See
 *                                   PairGeometry.
 * @param[in]     npairs             Orbital pair count and stride of each FP64 pair plane.
 * @param[in]     omega              Range-separation parameter. Zero selects the full Coulomb
 *                                   operator.
 * @param[in]     boys               Device Boys tables indexed by total order.
 * @param[in]     mixed              Enable mixed arithmetic for eligible batches.
 * @param[in]     spherical          Nonzero when the auxiliary basis uses spherical projection.
 * @param[in]     nxyz               FP64 input length in doubles before the optional ffloat copy.
 * @param[in]     nij_low            Leading orbital pair batches (LIJ <= 2) on separate mixed grids.
 * @param[in]     ntasks             Number of FP64 tasks, ignored in mixed mode.
 * @param[in]     tasks              Host array of angular groups and their batch ranges.
 * @param[in]     stream             CUDA stream for asynchronous launches.
 * @return Zero on success, nonzero on a CUDA launch error.
 */
int contract_int3c2e_auxvec(double *vj, double *auxvec, int n_dm, int nk_low,
                            RysIntEnvVars *envs, int shm_size,
                            int nbatches_shl_pair, int nbatches_ksh,
                            int *shl_pair_offsets, int *ksh_offsets,
                            uint32_t *bas_ij_idx, int *pair_ij_loc, int *aux_loc,
                            int *nsp_lookup, const double *centers, int npairs,
                            double omega, const BoysTaylor *boys, int mixed, int spherical,
                            int nxyz, int nij_low, int ntasks, const Fp64Task *tasks,
                            cudaStream_t stream)
{
    assert(n_dm == 1);
    ffloat *pack = mixed ? (ffloat *)(auxvec+nxyz) : nullptr;
    PairGeometry geom = {centers, npairs, pack, (bool)spherical};
    MDMatrix jk = {vj, auxvec, n_dm, omega, boys};
    if (mixed) {
        launch_mixed_auxvec(envs, jk, geom, nbatches_shl_pair, nbatches_ksh, shl_pair_offsets,
                            ksh_offsets, bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, shm_size,
                            nij_low, nk_low, stream);
    } else {
        launch_fp64(envs, jk, geom, false, ntasks, tasks, shl_pair_offsets, ksh_offsets,
                    bas_ij_idx, pair_ij_loc, aux_loc, nsp_lookup, shm_size, stream);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in contract_int3c2e_auxvec, error message = %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
}
