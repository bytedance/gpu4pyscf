# Copyright 2024-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''Experimental supermolecule evaluation of periodic SR three-centre integrals.'''

import ctypes
import math
import numpy as np
import cupy as cp
from pyscf.gto import ANG_OF, NPRIM_OF
from gpu4pyscf.gto.mole import PBCIntEnvVars, PTR_BAS_COORD
from gpu4pyscf.lib.cupy_helper import ndarray
from gpu4pyscf.pbc.df.ft_ao import libpbc
from gpu4pyscf.__config__ import props as gpu_specs

# Must match QUEUE_DEPTH in lib/pbc/fill_int3c2e_supmol.cu.
QUEUE_DEPTH = 4096


def supermol_evaluator(opt, batches, batch_offsets, ao_pair_counts,
                       aux_groups, gout_stride, shm_size):
    # Keep the original shells for screening parameters. Translated copies
    # share exponent/coefficient pointers and carry their own centre coordinates.
    atm, bas, env, ao_loc, Ls = opt.int3c2e_envs._env_ref_holder
    bas, env, Ls = bas.get(), env.get(), Ls.get()
    nbas = len(bas)
    nimgs = len(Ls)
    ncells = len(opt.bvkmesh_Ls)
    bvk_nbas = opt.cell.nbas * ncells
    nauxbas = opt.auxcell.nbas
    coords = env[bas[:, PTR_BAS_COORD, None] + np.arange(3)]
    translated_coords = coords[None] + Ls[:, None]
    translated_bas = np.tile(bas, (nimgs, 1))
    translated_bas[:, PTR_BAS_COORD] = len(env) + np.arange(nimgs*nbas)*3
    sup_env = PBCIntEnvVars.new(
        opt.cell.natm, opt.cell.nbas, ncells, 0, atm,
        np.vstack((bas, translated_bas)),
        np.append(env, translated_coords.ravel()), ao_loc, np.empty((0, 3)))

    # Use the existing overlap-selected pairs to define the orbital cluster.
    # Image IDs are consumed here; the CUDA evaluator sees only shell IDs.
    img_offsets = opt.img_offsets.get()
    img_idx = opt.img_idx.get()
    pair_batches = []
    for batch_id, (bas_ij, _) in enumerate(batches):
        bas_ij = bas_ij.get()
        ish, jref = divmod(bas_ij, bvk_nbas)
        li, lj = bas[ish, ANG_OF], bas[jref, ANG_OF]
        nfij = (li+1)*(li+2)*(lj+1)*(lj+2)//4
        pair_loc = np.append(0, nfij.cumsum())[:-1]
        p0, p1 = batch_offsets[batch_id:batch_id+2]
        ids = np.repeat(np.arange(len(bas_ij)), np.diff(img_offsets[p0:p1+1]))
        images = img_idx[img_offsets[p0]:img_offsets[p1]]
        pairs = np.column_stack((ish[ids], nbas+images*nbas+jref[ids], jref[ids]))
        patterns = np.column_stack((li, lj, bas[ish, NPRIM_OF], bas[jref, NPRIM_OF]))
        groups = []
        for pattern in np.unique(patterns, axis=0):
            mask = np.all(patterns[ids] == pattern, axis=1)
            groups.append((pattern, cp.asarray(pairs[mask], dtype=np.int32),
                           cp.asarray(pair_loc[ids[mask]], dtype=np.uint64)))
        pair_batches.append(groups)

    aux_batches = []
    aux_loc = opt.auxcell.ao_loc
    for group in aux_groups:
        naux = group.ao_range[1]-group.ao_range[0]
        k0, k1 = group.shl_range
        unit_shells = np.arange(k0, k1)
        patterns = bas[bvk_nbas+unit_shells][:, [ANG_OF, NPRIM_OF]]
        groups = []
        for pattern in np.unique(patterns, axis=0):
            ks = unit_shells[np.all(patterns == pattern, axis=1)]
            kref = (bvk_nbas + np.arange(ncells)[:, None]*nauxbas + ks).ravel()
            parents = np.tile(kref, nimgs)
            shells = nbas + np.repeat(np.arange(nimgs)*nbas, len(kref)) + parents
            offsets = (np.arange(ncells)[:, None]*naux + aux_loc[ks]
                       - group.ao_range[0]).ravel()
            groups.append((pattern, cp.asarray(np.column_stack((shells, parents)), dtype=np.int32),
                           cp.asarray(np.tile(offsets, nimgs), dtype=np.uint64)))
        aux_batches.append(groups)

    workers = gpu_specs['multiProcessorCount']
    head = cp.empty(1, dtype=np.int32)
    # Persistent blocks accumulate survivors across shell pairs. Keep the
    # queue off shared memory, which is reserved for recurrence intermediates.
    shell_pool = cp.empty((workers, QUEUE_DEPTH, 3), dtype=np.int32)
    offset_pool = cp.empty((workers, QUEUE_DEPTH), dtype=np.uint64)
    strides = gout_stride.get()
    exps, coefs = cp.asarray(opt.diffuse_exps), cp.asarray(opt.diffuse_coefs)
    kernel = libpbc.PBCsr_int3c2e_supmol
    kernel.restype = ctypes.c_int

    def ptr(a):
        return ctypes.c_void_p(a.data.ptr)

    def evaluate(shl_pair_batch_id=0, aux_batch_id=0, out=None):
        group = aux_groups[aux_batch_id]
        naux = group.ao_range[1]-group.ao_range[0]
        out = ndarray((ao_pair_counts[shl_pair_batch_id], ncells, naux), buffer=out)
        out.fill(0.)
        for (li, lj, ip, jp), pairs, pair_loc in pair_batches[shl_pair_batch_id]:
            for (lk, kp), aux_shells, offsets in aux_batches[aux_batch_id]:
                # Include each worker's terminal claim in the signed counter
                # bound. Pool capacity does not bound the candidate work count.
                ntiles = len(pairs) * ((len(aux_shells) + 255) // 256)
                if ntiles + workers >= np.iinfo(np.int32).max:
                    raise OverflowError('supermol candidate tile counter exceeds int32')
                scheme = np.array([li, lj, lk, ip, jp, kp, strides[lk, li, lj]], dtype=np.int32)
                err = kernel(
                    ptr(out), ctypes.c_double(-opt.omega), ctypes.byref(sup_env),
                    ptr(pairs), ptr(pair_loc), ctypes.c_int(len(pairs)),
                    ptr(aux_shells), ptr(offsets), ctypes.c_int(len(aux_shells)),
                    ptr(exps), ptr(coefs), ctypes.c_float(math.log(opt.cutoff)),
                    ctypes.c_int(naux), scheme.ctypes, ctypes.c_int(shm_size),
                    ctypes.c_int(workers), ptr(head), ptr(shell_pool), ptr(offset_pool),
                    ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
                if err:
                    raise RuntimeError('int3c2e_supmol kernel')
        return out

    return evaluate
