# Copyright 2025-2026 The PySCF Developers. All Rights Reserved.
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

import ctypes
import numpy as np
import cupy as cp
from pyscf.gto.mole import ANG_OF, ATOM_OF, PTR_EXP, conc_env
from gpu4pyscf import BACKEND, __config__
from gpu4pyscf.lib.rys import _get_boys_table
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import asarray, transpose_sum
from gpu4pyscf.gto.mole import SortedGTO, PTR_BAS_COORD, RysIntEnvVars, libvhf_rys
from gpu4pyscf.scf.jk import _scale_sp_ctr_coeff, _nearest_power2, SHM_SIZE
from gpu4pyscf.df.int3c2e_bdiv import _conc_locs, LMAX, L_AUX_MAX
from gpu4pyscf.scf.j_engine import (
    libvhf_md, _cache_q_cond_and_non0pairs, _sparse_ao, _VHFOpt,
    _Et_dot_dm, _jengine_dot_Et)

THREADS = 128

def _sort_aux_by_atom(auxmol):
    """Group single-primitive shells by atom, tightest first, for same-center batches."""
    bas = auxmol._bas
    env = auxmol._env
    perm = np.arange(len(bas), dtype=np.int32)
    changed = False
    k0 = 0
    for (lk, ctr), n in zip(auxmol.uniq_l_ctr, auxmol.l_ctr_counts):
        k1 = k0 + int(n)
        if ctr == 1 and n > 1:
            atoms = bas[k0:k1, ATOM_OF]
            exps = env[bas[k0:k1, PTR_EXP]]
            sub = np.lexsort((-exps, atoms)).astype(np.int32)
            if not np.array_equal(sub, np.arange(n, dtype=np.int32)):
                perm[k0:k1] = k0 + sub
                changed = True
        k0 = k1
    if changed:
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(len(perm), dtype=np.int32)
        auxmol._bas = np.asarray(bas[perm], dtype=np.int32)
        auxmol.sorted_idx = auxmol.sorted_idx[perm]
        auxmol.recontraction_idx = inv_perm[auxmol.recontraction_idx]
        auxmol.shell_to_recontract_bas = auxmol.shell_to_recontract_bas[perm]
        auxmol.p_ao_loc = auxmol.ao_loc_nr(cart=True)
    return auxmol

def contract_int3c2e_dm(mol, auxmol, dm, hermi=0, int3c2e_opt=None,
                        *, mixed_precision=None):
    """Contract a density into the auxiliary basis.

    mixed_precision defaults to gpu4pyscf.__config__.mixed_precision at
    each call. All densities in a batch use the selected mode.
    """
    opt = int3c2e_opt
    if opt is None:
        opt = Int3c2eOpt(mol, auxmol).build()
    # Constructing the sparse AO maps only pays off for a reused optimizer.
    if (int3c2e_opt is not None and BACKEND == 'cuda' and hermi == 1
            and dm.ndim == 2 and dm.dtype == np.float64):
        dm = opt._ao_transform(cp.asarray(dm, order='C'), False)
    else:
        dm = opt.mol.apply_C_mat_CT(dm)
    # Only this immediate projection can drop Cartesian target traces.
    auxvec = opt.contract_dm(dm, hermi, mixed_precision=mixed_precision,
                             _spherical=not opt.auxmol.mol.cart)
    return opt._aux_transform(auxvec, True)

def contract_int3c2e_auxvec(mol, auxmol, auxvec, int3c2e_opt=None,
                            *, mixed_precision=None):
    """Contract an auxiliary vector into an AO matrix.

    mixed_precision follows the same convention as contract_int3c2e_dm.
    """
    opt = int3c2e_opt
    if opt is None:
        opt = Int3c2eOpt(mol, auxmol).build()
    auxvec = opt._aux_transform(auxvec, False)
    vj = opt.contract_auxvec(auxvec, mixed_precision=mixed_precision,
                             _spherical=not opt.auxmol.mol.cart)
    if int3c2e_opt is not None and BACKEND == 'cuda' and vj.ndim == 2:
        return opt._ao_transform(vj, True)
    return opt.mol.apply_CT_mat_C(vj)

class Int3c2eOpt:
    def __init__(self, mol, auxmol):
        self.mol = mol
        self.auxmol = auxmol
        self.int3c2e_envs = None

    def build(self, cutoff=1e-12):
        log = logger.new_logger(self.mol)
        cput0 = log.init_timer()
        mol = self.mol = SortedGTO.from_mol(
            self.mol, decontract=True, diffuse_cutoff=1e200)
        # very high angular momentum basis are processed on CPU
        lmax = mol.uniq_l_ctr[:,0].max()
        assert lmax <= LMAX

        _atm = cp.array(mol._atm)
        _bas = cp.array(mol._bas)
        _env = cp.array(_scale_sp_ctr_coeff(mol))
        ao_loc = cp.array(mol.ao_loc)
        rys_envs = RysIntEnvVars.new(mol.natm, mol.nbas, _atm, _bas, _env, ao_loc)
        self.bas_pair_cache = _cache_q_cond_and_non0pairs(mol, rys_envs, cutoff)
        log.timer('Initialize q_cond', *cput0)

        auxmol = self.auxmol = _sort_aux_by_atom(SortedGTO.from_mol(
            self.auxmol, decontract=True, diffuse_cutoff=1e200))

        aux_lmax = int(auxmol.uniq_l_ctr[:,0].max())
        assert aux_lmax <= L_AUX_MAX
        _atm_cpu, _bas_cpu, _env_cpu = conc_env(
            mol._atm, mol._bas, _scale_sp_ctr_coeff(mol),
            auxmol._atm, auxmol._bas, _scale_sp_ctr_coeff(auxmol))
        #NOTE: PTR_BAS_COORD is not updated in conc_env()
        off = _bas_cpu[mol.nbas,PTR_EXP] - auxmol._bas[0,PTR_EXP]
        _bas_cpu[mol.nbas:,PTR_BAS_COORD] += off
        self._atm = _atm_cpu
        self._bas = _bas_cpu
        self._env = _env_cpu

        _atm = cp.array(_atm_cpu, dtype=np.int32)
        _bas = cp.array(_bas_cpu, dtype=np.int32)
        _env = cp.array(_env_cpu, dtype=np.float64)
        ao_loc = _conc_locs(mol.ao_loc, auxmol.ao_loc_nr(cart=True))
        ao_loc = cp.asarray(ao_loc, dtype=np.int32)
        self.int3c2e_envs = RysIntEnvVars.new(
            mol.natm, mol.nbas, _atm, _bas, _env, ao_loc)

        shl_pair_idx = [x[0].get() for x in self.bas_pair_cache.values()]
        # the bas_ij_idx offset for each blockIdx.x
        self.shl_pair_offsets = np.cumsum(
            [0] + [len(x) for x in shl_pair_idx], dtype=np.int32)
        shl_pair_idx = np.hstack(shl_pair_idx)
        i, j = np.divmod(shl_pair_idx, mol.nbas)
        exps = _env_cpu[_bas_cpu[:mol.nbas,PTR_EXP]]
        # Group similar Boys arguments within each angular block. The
        # product center is closer to the tighter primitive.
        atom = _bas_cpu[np.where(exps[i] > exps[j], i, j), ATOM_OF]
        inv = 1. / (exps[i] + exps[j])
        # Adjacent lanes read adjacent pairs, but share the auxiliary shell.
        buf = np.empty(5 * (len(i) + auxmol.nbas))
        geom = buf[:5*len(i)].reshape(5, -1)
        coords = _bas_cpu[:mol.nbas,PTR_BAS_COORD]
        weight = exps[j] * inv
        rr = 0.
        for axis in range(3):
            ri = _env_cpu[coords[i] + axis]
            delta = _env_cpu[coords[j] + axis] - ri
            geom[axis] = ri + weight * delta
            rr += delta * delta
        # Estimate the radius to T=60 for a tight auxiliary shell, measured
        # from the nearer atom. Reverse the radius order on alternate atoms
        # so warps that straddle two atoms still see similar radii.
        radius = np.sqrt(60 * inv) + np.minimum(weight, 1-weight) * np.sqrt(rr)
        key = atom + np.where(atom % 2, 1., radius) / (1. + radius)
        offsets = self.shl_pair_offsets
        order = np.hstack([a + np.argsort(key[a:b])
                           for a, b in zip(offsets[:-1], offsets[1:])])
        self.shl_pair_idx = shl_pair_idx = shl_pair_idx[order]
        i, j = i[order], j[order]
        ls = np.asarray(mol._bas[:,ANG_OF], dtype=np.int32)
        ll = ls[i] + ls[j]
        xyz_size = (ll+1)*(ll+2)*(ll+3)//6
        self.pair_loc = np.cumsum(np.append(np.int32(0), xyz_size.ravel()), dtype=np.int32)

        self._pair_data = (asarray(shl_pair_idx, dtype=np.int32),
                           asarray(self.shl_pair_offsets), asarray(self.pair_loc))
        # The first angular groups contain orbital shells through d.
        low_blocks = sum(i <= 2 for i, j in self.bas_pair_cache)
        self._low_pairs = int(offsets[low_blocks])
        # Product centers and inverse exponents are common to both contractions.
        geom[:3] = geom[:3,order]
        geom[3] = inv[order]
        geom[4] = (geom[3] * np.sqrt(geom[3])) * (2 * np.pi**2.5)
        aux = buf[5*len(i):].reshape(-1, 5)
        bas = _bas_cpu[mol.nbas:]
        aux[:,:3] = _env_cpu[bas[:,PTR_BAS_COORD,None] + np.arange(3)]
        aux[:,3] = 1. / _env_cpu[bas[:,PTR_EXP]]
        aux[:,4] = aux[:,3] * np.sqrt(aux[:,3])
        # Store ffloat inverse exponents and powers beside the FP64 data.
        def split(powers):
            words = np.empty(powers.shape+(2,), dtype=np.float32)
            words[...,0] = powers
            words[...,1] = powers - words[...,0]
            return words.view(np.float64).reshape(powers.shape)
        self._pair_geom = asarray(np.concatenate([geom.ravel(), split(geom[3:].T).ravel(),
                                                  np.hstack([aux, split(aux[:,3:])]).ravel()]))

        simple_aux = bool(aux_lmax <= 4 and auxmol.uniq_l_ctr[:,1].max() == 1)
        self._dm_scheme = _int3c2e_dm_scheme(lmax, aux_lmax)
        self._auxvec_scheme = _int3c2e_auxvec_scheme(lmax, aux_lmax)
        # The first four groups, ss, ps, pp and ds, have pair order at most two.
        self._dm_low_pair_blocks = min(4, low_blocks) if simple_aux else 0
        l = auxmol._bas[:,ANG_OF]
        self._low_aux = int(np.count_nonzero(l <= 2))
        nf3 = (l+1)*(l+2)*(l+3)//6
        aux_xyz_loc = np.asarray(np.append(0, np.cumsum(nf3)), dtype=np.int32)
        self._aux_xyz_size = int(aux_xyz_loc[-1])
        self._aux_xyz_loc = asarray(aux_xyz_loc)
        self._aux_loc = asarray(auxmol.ao_loc)
        self._aux_nao = auxmol.mol.nao
        self._aux_data = (asarray(auxmol.recontract_coef), asarray(auxmol.recontract_bas),
                          asarray(auxmol.recontraction_idx), auxmol.c_ao_loc, self._aux_loc)

        # Mixed precision puts low-order pairs on a separate grid. Smaller
        # chunks keep the small grid of high angular orders occupied.
        def pair_chunks(low, high):
            chunks = []
            for (li, lj), a, b in zip(self.bas_pair_cache, offsets[:-1], offsets[1:]):
                step = low if li+lj <= 2 else high if li+lj <= 4 else 64
                chunks.append(np.arange(a, b, step, dtype=np.int32))
            return chunks
        # Each FP64 auxvec thread owns one pair in its Et output batch.
        aux_pair_offsets = np.hstack(pair_chunks(THREADS, THREADS) + [offsets[-1:]])
        self._aux_pair_offsets = asarray(aux_pair_offsets)
        chunks = pair_chunks(384, 128)
        self._mixed_pair_offsets = asarray(np.hstack(chunks + [offsets[-1:]]))
        # A separate grid for f and g targets needs enough orbital
        # chunks to schedule a complete wave on its own.
        self._aux_low_pair_blocks = sum(map(len, chunks[:self._dm_low_pair_blocks]))
        if self._aux_low_pair_blocks < __config__.props['multiProcessorCount']:
            self._aux_low_pair_blocks = 0

        # Split auxiliary shells into batches for the general and mixed kernels.
        ksh_offsets = []
        dm_ksh_offsets = []
        k0 = k1 = mol.nbas
        for (lk, ctr), n in zip(auxmol.uniq_l_ctr, auxmol.l_ctr_counts):
            k0, k1 = k1, k1 + n
            # Auxvec groups s, p and d shells by center, higher orders by fours.
            if lk <= 2:
                ptr = _bas_cpu[k0:k1,PTR_BAS_COORD]
                starts = k0 + np.flatnonzero(np.r_[True, np.diff(ptr) != 0])
            else:
                starts = np.arange(k0, k1, 4, dtype=np.int32)
            ksh_offsets.append(starts)

            # DM batches only single-primitive s and p shells on the same center.
            if lk <= 1 and ctr == 1:
                step = 8 if lk == 0 else 6
                for start, end in zip(starts, np.r_[starts[1:], k1]):
                    dm_ksh_offsets.append(np.arange(start, end, step, dtype=np.int32))
            else:
                dm_ksh_offsets.append(np.arange(k0, k1, dtype=np.int32))
        ksh_offsets.append(np.int32(k1))
        ksh_offsets = np.hstack(ksh_offsets, dtype=np.int32)
        self._low_aux_blocks = int(np.searchsorted(ksh_offsets, mol.nbas + self._low_aux))
        self._ksh_offsets = asarray(ksh_offsets)
        k_starts = ksh_offsets[:-1] - mol.nbas
        k_lens = np.diff(ksh_offsets)
        aux_group_info = np.repeat(np.column_stack([k_starts, k_lens]), k_lens, axis=0)
        self._aux_group_info = asarray(aux_group_info, dtype=np.int32)
        dm_ksh_offsets.append(np.int32(k1))
        dm_ksh_offsets = np.hstack(dm_ksh_offsets, dtype=np.int32)
        self._dm_low_aux_blocks = int(np.searchsorted(dm_ksh_offsets, mol.nbas + self._low_aux))
        self._dm_ksh_offsets = asarray(dm_ksh_offsets)
        self._ao_data = None

        # Fp64Task rows index existing Et and auxiliary batch boundaries.
        # The CUDA dispatcher owns the supported (lij, lk) combinations.
        shell_bounds = mol.nbas + np.cumsum(np.r_[0, auxmol.l_ctr_counts])
        dm_bounds = np.searchsorted(dm_ksh_offsets, shell_bounds)
        aux_bounds = np.searchsorted(ksh_offsets, shell_bounds)
        pair_bounds = np.searchsorted(aux_pair_offsets, offsets)
        dm_tasks = []
        aux_tasks = []
        target_blocks = 4 * __config__.props['multiProcessorCount']
        for i, (li, lj) in enumerate(self.bas_pair_cache):
            npairs = int(offsets[i+1] - offsets[i])
            if npairs == 0:
                continue
            ntile = int(pair_bounds[i+1] - pair_bounds[i])
            for k, (lk, ctr) in enumerate(auxmol.uniq_l_ctr):
                order = lk if ctr == 1 else -1
                ndm = int(dm_bounds[k+1] - dm_bounds[k])
                naux = int(aux_bounds[k+1] - aux_bounds[k])
                # Split the contracted dimension when the output grid is small.
                psplit = min(64, (npairs+511)//512, (target_blocks+ndm-1)//ndm)
                ksplit = min(16, naux, (target_blocks+ntile-1)//ntile)
                dm_tasks.append((li+lj, order, i, 1, dm_bounds[k], ndm, psplit))
                aux_tasks.append((li+lj, order, pair_bounds[i], ntile, aux_bounds[k], naux, ksplit))
        self._dm_tasks = np.asarray(dm_tasks, dtype=np.int32)
        self._aux_tasks = np.asarray(aux_tasks, dtype=np.int32)
        return self

    def _ao_transform(self, mat, inverse):
        if self._ao_data is None:
            self._ao_data = _sparse_ao(self.mol)
        n = len(self._ao_data[not inverse][0]) - 1
        assert mat.shape == (n, n)
        return _VHFOpt._ao_transform(self, mat[None], inverse)[0]

    def _aux_transform(self, vec, inverse):
        auxmol = self.auxmol
        if vec.ndim != 1 or vec.dtype != np.float64:
            transform = auxmol.apply_CT_dot if inverse else auxmol.apply_C_dot
            return transform(vec, axis=-1)
        if auxmol.mol.cart:
            kern = libvhf_rys.ket_sorted2cart if inverse else libvhf_rys.ket_cart2sorted
        else:
            kern = libvhf_rys.ket_sorted2sph if inverse else libvhf_rys.ket_sph2sorted
        nc = self._aux_nao
        nprim = auxmol.p_ao_loc[-1]
        assert len(vec) == (nprim if inverse else nc)
        vec = cp.asarray(vec, order='C')
        out = cp.zeros(nc if inverse else nprim)
        err = kern(ctypes.c_void_p(out.data.ptr), ctypes.c_void_p(vec.data.ptr),
                   *(ctypes.c_void_p(a.data.ptr) for a in self._aux_data),
                   len(auxmol.recontract_bas), auxmol.nbas, 1,
                   ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err:
            raise RuntimeError('Auxiliary basis transform failed')
        return out

    def contract_dm(self, dm, hermi=0, *, mixed_precision=None, _spherical=False):
        if self.int3c2e_envs is None:
            self.build()
        log = logger.new_logger(self.mol)
        t0 = log.init_timer()
        mol = self.mol
        auxmol = self.auxmol
        nao = mol.p_ao_loc[-1]
        naux = auxmol.p_ao_loc[-1]
        assert dm.shape[-1] == nao, 'Requires transforming dm: mol.apply_C_mat_CT(dm)'

        dm_ndim = dm.ndim
        if dm_ndim == 2:
            dm = dm[None]
        n_dm = len(dm)
        dm = cp.asarray(dm.reshape(n_dm,nao,nao), order='C')
        if hermi != 1:
            dm = transpose_sum(dm)
            dm *= .5

        omega = mol.omega
        assert omega == 0

        mixed = __config__.mixed_precision if mixed_precision is None else mixed_precision
        nsp_lookup, shm_size = self._dm_scheme
        shl_pair_idx, pair_ij_offsets, pair_loc = self._pair_data
        sp_blocks = len(pair_ij_offsets) - 1
        log.debug1('sp_blocks = %d, shm_size = %d B', sp_blocks, shm_size)

        dm_xyz_size = int(self.pair_loc[-1])

        # The optional ffloat copy starts one FP64 row after the coefficients.
        dm_xyz = cp.empty((2 if mixed else 1, dm_xyz_size))
        boys = _get_boys_table()
        int3c2e_envs = self.int3c2e_envs
        stream = cp.cuda.get_current_stream()
        vj_aux = cp.zeros((n_dm, naux))
        ksh_offsets = self._dm_ksh_offsets
        for i_dm in range(n_dm):
            _Et_dot_dm(dm_xyz, dm[i_dm], int3c2e_envs, shl_pair_idx, pair_loc,
                       self._low_pairs, pair_ij_offsets, mixed=mixed)
            err = libvhf_md.contract_int3c2e_dm(
                ctypes.cast(vj_aux[i_dm].data.ptr, ctypes.c_void_p),
                ctypes.cast(dm_xyz.data.ptr, ctypes.c_void_p),
                ctypes.c_int(1), ctypes.c_int(self._dm_low_aux_blocks),
                ctypes.byref(int3c2e_envs), ctypes.c_int(shm_size),
                ctypes.c_int(sp_blocks),
                ctypes.c_int(len(ksh_offsets) - 1),
                ctypes.cast(pair_ij_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(ksh_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(shl_pair_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(pair_loc.data.ptr, ctypes.c_void_p),
                ctypes.cast(nsp_lookup.data.ptr, ctypes.c_void_p),
                ctypes.c_void_p(self._pair_geom.data.ptr), ctypes.c_int(len(shl_pair_idx)),
                ctypes.c_double(omega), boys, ctypes.c_int(mixed),
                ctypes.c_int(_spherical), ctypes.c_int(dm_xyz_size),
                ctypes.c_int(self._dm_low_pair_blocks), ctypes.c_int(len(self._dm_tasks)),
                ctypes.c_void_p(self._dm_tasks.ctypes.data), ctypes.c_void_p(stream.ptr))
            if err != 0:
                raise RuntimeError('contract_int3c2e_dm kernel failed')
        if dm_ndim == 2:
            vj_aux = vj_aux[0]
        log.timer_debug1('processing contract_int3c2e_dm', *t0)
        return vj_aux

    def contract_auxvec(self, auxvec, *, mixed_precision=None, _spherical=False):
        if self.int3c2e_envs is None:
            self.build()
        log = logger.new_logger(self.mol)
        t0 = log.init_timer()
        mol = self.mol
        auxmol = self.auxmol
        naux = auxmol.p_ao_loc[-1]
        assert auxvec.shape[-1] == naux

        auxvec_ndim = auxvec.ndim
        auxvec = cp.asarray(auxvec.reshape(-1,naux), order='C')
        n_dm = len(auxvec)

        omega = mol.omega
        assert omega == 0
        mixed = __config__.mixed_precision if mixed_precision is None else mixed_precision
        nsp_lookup, shm_size = self._auxvec_scheme
        shl_pair_idx, _, pair_loc = self._pair_data
        pair_ij_offsets = self._mixed_pair_offsets if mixed else self._aux_pair_offsets
        sp_blocks = len(pair_ij_offsets) - 1
        ksh_offsets = self._ksh_offsets
        ksh_blocks = len(ksh_offsets) - 1

        log.debug1('sp_blocks = %d, ksh_blocks = %d, shm_size = %d B',
                   sp_blocks, ksh_blocks, shm_size)

        nao = mol.p_ao_loc[-1]
        boys = _get_boys_table()
        # aux_to_Rt initializes all components of each auxiliary row.
        aux_xyz = cp.empty((2 if mixed else 1) * self._aux_xyz_size)
        vj_xyz_size = self.pair_loc[-1]
        vj_xyz = cp.zeros((n_dm, vj_xyz_size))
        vj = cp.empty((n_dm, nao, nao))
        int3c2e_envs = self.int3c2e_envs
        aux_loc = self._aux_loc
        aux_xyz_loc = self._aux_xyz_loc
        stream = cp.cuda.get_current_stream()
        for i_dm in range(n_dm):
            err = libvhf_md.aux_to_Rt(
                ctypes.c_void_p(aux_xyz.data.ptr),
                ctypes.c_void_p(auxvec[i_dm].data.ptr),
                ctypes.byref(int3c2e_envs),
                ctypes.c_void_p(aux_loc.data.ptr),
                ctypes.c_void_p(aux_xyz_loc.data.ptr),
                ctypes.c_int(auxmol.nbas),
                ctypes.c_int(mixed),
                ctypes.c_void_p(self._aux_group_info.data.ptr),
                ctypes.c_void_p(stream.ptr))
            if err:
                raise RuntimeError('aux_to_Rt kernel failed')
            err = libvhf_md.contract_int3c2e_auxvec(
                ctypes.cast(vj_xyz[i_dm].data.ptr, ctypes.c_void_p),
                ctypes.cast(aux_xyz.data.ptr, ctypes.c_void_p),
                ctypes.c_int(1), ctypes.c_int(self._low_aux_blocks),
                ctypes.byref(int3c2e_envs), ctypes.c_int(shm_size),
                ctypes.c_int(sp_blocks),
                ctypes.c_int(ksh_blocks),
                ctypes.cast(pair_ij_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(ksh_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(shl_pair_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(pair_loc.data.ptr, ctypes.c_void_p),
                ctypes.cast(aux_xyz_loc.data.ptr, ctypes.c_void_p),
                ctypes.cast(nsp_lookup.data.ptr, ctypes.c_void_p),
                ctypes.c_void_p(self._pair_geom.data.ptr), ctypes.c_int(len(shl_pair_idx)),
                ctypes.c_double(omega), boys, ctypes.c_int(mixed), ctypes.c_int(_spherical),
                ctypes.c_int(self._aux_xyz_size),
                ctypes.c_int(self._aux_low_pair_blocks), ctypes.c_int(len(self._aux_tasks)),
                ctypes.c_void_p(self._aux_tasks.ctypes.data), ctypes.c_void_p(stream.ptr))
            if err != 0:
                raise RuntimeError('contract_int3c2e_auxvec kernel failed')
            vj[i_dm].fill(0.)
            _jengine_dot_Et(vj[i_dm], vj_xyz[i_dm], int3c2e_envs, shl_pair_idx,
                            pair_loc, self._low_pairs, pair_ij_offsets)
        log.timer_debug1('processing contract_int3c2e_auxvec', *t0)

        if auxvec_ndim == 1:
            vj = vj[0]
        return vj

def _int3c2e_dm_scheme(lmax=LMAX, aux_lmax=L_AUX_MAX):
    li = np.arange(LMAX*2+1)
    lk = np.arange(L_AUX_MAX+1)
    order = li[:,None] + lk
    nf3ijkl = (order + 1) * (order + 2) * (order + 3) // 6
    Rt_swap_size = np.array([42, 42, 42, 42, 42, 42, 30])
    Rt_stride = (nf3ijkl + Rt_swap_size-1) // Rt_swap_size
    nsp_max = THREADS // Rt_stride

    unit = order+1 + nf3ijkl
    nsp_per_block = min(SHM_SIZE, 48*1024) //(unit*8)
    nsp_per_block = np.where(nsp_per_block < nsp_max, nsp_per_block, nsp_max)
    nsp_per_block = _nearest_power2(nsp_per_block)
    nsp_per_block[nsp_per_block>THREADS] = THREADS

    words = (nsp_per_block * unit)[:2*lmax+1, :aux_lmax+1]
    shm_size = int(words.max() * 8)
    nsp_lookup = cp.asarray(nsp_per_block, dtype=np.int32)
    return nsp_lookup, shm_size

def _int3c2e_auxvec_scheme(lmax=LMAX, aux_lmax=L_AUX_MAX):
    li = np.arange(LMAX*2+1)
    lk = np.arange(L_AUX_MAX+1)
    nf3k = (aux_lmax+1)*(aux_lmax+2)*(aux_lmax+3)//6
    order = li[:,None] + lk
    nf3ijkl = (order + 1) * (order + 2) * (order + 3) // 6
    Rt_swap_size = np.array([35, 35, 35, 35, 35, 21, 21])
    Rt_stride = (nf3ijkl + Rt_swap_size-1) // Rt_swap_size
    nfij = (li + 1) * (li + 2) * (li + 3) // 6
    IJ_SIZE = np.array([35, 21, 15, 11, 8, 8, 8])
    Rt_stride_min = (nfij[:,None] + IJ_SIZE-1) // IJ_SIZE
    Rt_stride = np.where(Rt_stride > Rt_stride_min, Rt_stride, Rt_stride_min)

    nsp_max = THREADS // Rt_stride
    unit = order+1 + nf3ijkl #+ order * (order + 1) * (order + 2) // 6
    shm_avail = min(SHM_SIZE, 48*1024) - nf3k * 8
    nsp_per_block = shm_avail //(unit*8)
    nsp_per_block = np.where(nsp_per_block < nsp_max, nsp_per_block, nsp_max)
    nsp_per_block = _nearest_power2(nsp_per_block)
    nsp_per_block[nsp_per_block>THREADS] = THREADS

    words = (nsp_per_block * unit)[:2*lmax+1, :aux_lmax+1]
    shm_size = int((words.max() + nf3k) * 8)
    nsp_lookup = asarray(nsp_per_block, dtype=np.int32)
    return nsp_lookup, shm_size
