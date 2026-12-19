# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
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

'''
J engine using McMurchie-Davidson algorithm
'''

import ctypes
import math
import numpy as np
import cupy as cp
from pyscf import lib
from pyscf.gto import ATOM_OF, ANG_OF, NPRIM_OF, PTR_EXP, PTR_COEFF, PTR_COORD
from pyscf.scf import _vhf
from gpu4pyscf import BACKEND, __config__
from gpu4pyscf.lib.rys import _get_boys_table
from gpu4pyscf.lib.cupy_helper import (
    load_library, condense, dist_matrix, transpose_sum, hermi_triu, asarray,
    ndarray)
from gpu4pyscf.__config__ import num_devices, shm_size
from gpu4pyscf.lib import logger
from gpu4pyscf.lib import multi_gpu
from gpu4pyscf.scf import jk
from gpu4pyscf.scf.jk import _nearest_power2
from gpu4pyscf.gto.mole import SortedGTO, _scale_sp_ctr_coeff

__all__ = [
    'get_j',
]

PTR_BAS_COORD = 7
LMAX = 4
SHM_SIZE = shm_size - 1024
THREADS = 256

libvhf_md = load_library('libgvhf_md')
libvhf_md.MD_build_j.restype = ctypes.c_int
libvhf_md.dm_to_Rt.restype = ctypes.c_int
libvhf_md.Rt_to_dm.restype = ctypes.c_int

def get_j(mol, dm, hermi=1, vhfopt=None, verbose=None, *, mixed_precision=None):
    r'''Compute Coulomb (J) matrix.

    Parameters
    ----------
    mol : pyscf.gto.Mole
        Mole object that defines the basis set and molecular geometry.
    dm : ndarray or sequence of ndarray
        Density matrix or a sequence of density matrices. If multiple density
        matrices are provided, the corresponding J matrices are computed
        for each input density matrix.
    hermi : int, optional
        Symmetry of the density matrix:
        - ``0``: no symmetry
        - ``1``: Hermitian
        - ``2``: anti-Hermitian
    vhfopt : gpu4pyscf.scf.j_engine._VHFOpt object, optional
        The optimizer sets the absolute error target per J matrix element
        to 10 times direct_scf_tol at build time. Each call uses the current
        density to screen integrals and select the arithmetic precision.
    mixed_precision : bool, optional
        Defaults to ``gpu4pyscf.__config__.mixed_precision`` at each call.
        True allows reduced-precision contractions on eligible CUDA tiles.
        False uses FP64 contractions with the same integral screening.

    Returns
    -------
    vj : ndarray or sequence of ndarray
        Coulomb matrices. The returned object has the same shape as the input
        density matrices.
    '''
    log = logger.new_logger(mol, verbose)
    cput0 = log.init_timer()
    if vhfopt is None:
        vhfopt = _VHFOpt(mol)
    if vhfopt.sorted_mol is None:
        vhfopt.build()

    nao_orig = mol.nao
    dm = cp.asarray(dm, order='C')
    dms = dm.reshape(-1,nao_orig,nao_orig)
    sparse_ao = (hermi == 1 and vhfopt._ao_data is not None and
                 len(dms) == 1 and dms.dtype == np.float64)
    if sparse_ao:
        dms = vhfopt._ao_transform(dms, False)
    else:
        dms = vhfopt.apply_coeff_C_mat_CT(dms)
    if hermi != 1:
        dms = transpose_sum(dms)
        dms *= .5

    vj = vhfopt.get_j(dms, log, mixed_precision=mixed_precision)
    #:vj = cp.einsum('pi,npq,qj->nij', vhfopt.coeff, cp.asarray(vj), vhfopt.coeff)
    if sparse_ao:
        vj = vhfopt._ao_transform(vj, True)
    else:
        vj = vhfopt.apply_coeff_CT_mat_C(vj)
    vj = vj.reshape(dm.shape)
    log.timer('vj', *cput0)
    return vj

class _VHFOpt(jk._VHFOpt):
    def build(self, group_size=None, verbose=None):
        log = logger.new_logger(self.mol, verbose)
        cput0 = log.init_timer()
        mol = self.sorted_mol = SortedGTO.from_mol(
            self.mol, decontract=True, diffuse_cutoff=1e200)

        # very high angular momentum basis are processed on CPU
        uniq_l_ctr = mol.uniq_l_ctr
        l_ctr_counts = mol.l_ctr_counts
        lmax = uniq_l_ctr[:,0].max()
        nbas_by_l = [l_ctr_counts[uniq_l_ctr[:,0]==l].sum() for l in range(lmax+1)]
        l_slices = np.append(0, np.cumsum(nbas_by_l))
        if lmax > LMAX:
            self.h_shls = l_slices[LMAX+1:].tolist()
        else:
            self.h_shls = []

        self.j_tol = 10 * self.direct_scf_tol
        # Keep all nonzero FP32 Schwarz estimates until the density is known.
        self.bas_pair_cache = _cache_q_cond_and_non0pairs(
            mol, self.rys_envs, float(np.finfo(np.float32).tiny))
        # Reordering pairs within angular-momentum groups preserves their sizes.
        counts = [pair.size for pair, _ in self.bas_pair_cache.values()]
        orders = np.array([i+j for i, j in self.bas_pair_cache], dtype=np.int32)
        sizes = (orders+1)*(orders+2)*(orders+3)//6
        pair_loc = np.empty(sum(counts)+1, dtype=np.int32)
        pair_loc[0] = 0
        np.cumsum(np.repeat(sizes, counts), out=pair_loc[1:])
        self.pair_loc = cp.asarray(pair_loc)
        self.dm_xyz_size = int(pair_loc[-1])
        norms = _ao_norm(mol)
        # Reserve 20% for screening. Each Cartesian J element sums up to
        # nao**2 terms, then both AO transforms can amplify the error.
        self._log_cutoff = math.log(.2 * self.j_tol / (mol.nao * norms.max())**2)
        self._low_pairs = sum(n for (i, j), n in zip(self.bas_pair_cache, counts) if i <= 2)
        self._flat_pairs = None
        if BACKEND == 'cuda':
            pairs, qs = zip(*self.bas_pair_cache.values())
            flat = cp.concatenate(pairs).astype(cp.int32, copy=False)
            q = cp.concatenate([cp.ceil(v) if len(v) >= 2048 else v for v in qs])
            # Negative tags preserve the input order in small groups.
            tags = np.arange(len(counts), dtype=np.int32)
            tags[np.asarray(counts) < 2048] ^= -1
            qd_counts = [((n+31)//32)*63 for n in counts]
            offsets = np.cumsum([0]+counts)
            qd_offsets = np.cumsum([0]+qd_counts)
            groups = np.column_stack((offsets[:-1], qd_offsets[:-1], counts))
            self._pair_slices = {k: (slice(p0, p0+n), slice(q0, q0+size))
                                 for k, (p0, q0, n), size in zip(self.bas_pair_cache, groups, qd_counts)}
            self._flat_pairs = flat, q, cp.asarray(np.repeat(tags, counts))
            tiles = [(n+15)//16 if a <= 6 else 0 for a, n in zip(orders, counts)]
            starts = np.cumsum([0]+tiles)
            self._tiles = dict(zip(self.bas_pair_cache, starts)), int(starts[-1])
            # Corresponds to MDPairGroup in md_j.cuh.
            groups = np.column_stack((groups, starts[:-1], list(self.bas_pair_cache)))
            self._qd_groups = cp.asarray(groups, dtype=cp.int32), sum(qd_counts), max(counts)
        self._ao_data = None
        if BACKEND == 'cuda' and self.mol.omega == 0 and not self.h_shls:
            self._ao_data = _sparse_ao(mol)
        self._workers = ()
        if BACKEND == 'cuda' and num_devices == 1 and self.mol.omega == 0:
            self._workers = tuple(cp.cuda.Stream(non_blocking=True) for _ in range(3))
        self._fp32_norm = None
        if BACKEND == 'cuda':
            # Two symmetry factors and a 256u allowance for FP32. MD_j_prefix
            # divides two units of 0.4*j_tol between the two FP32 paths.
            scale = np.sqrt(4 * 256 * 2**-24 / (.4 * self.j_tol))
            self._fp32_norm = cp.asarray(norms * scale)
        log.timer('Initialize q_cond', *cput0)
        return self

    def get_j(self, dms, verbose, *, mixed_precision=None):
        log = logger.new_logger(self.mol, verbose)
        mol = self.sorted_mol
        if callable(dms):
            dms = dms()
        ao_loc = mol.ao_loc
        n_dm, nao = dms.shape[:2]
        assert dms.ndim == 3 and nao == ao_loc[-1]
        dm_cond = cp.log(condense('absmax', dms, ao_loc) + 1e-300).astype(np.float32)

        l_counts = np.bincount(mol._bas[:,ANG_OF])[:LMAX+1]
        n_groups = len(l_counts)
        l_ctr_bas_loc = np.cumsum(np.append(0, l_counts))
        l_symb = lib.param.ANGULAR
        if mixed_precision is None:
            mixed_precision = __config__.mixed_precision
        group_by_density = n_dm == 1 and self.mol.omega == 0
        mixed = mixed_precision and group_by_density and self._fp32_norm is not None
        if group_by_density and self._flat_pairs is not None:
            flat, q, tags = self._flat_pairs
            keys = _md_pair_keys(flat, q, tags, dm_cond)
            index = cp.argsort(keys)
            sorted_pairs = cp.empty_like(flat)
            scaled_q = cp.empty_like(q)
            groups, length, max_pairs = self._qd_groups
            max_dm = dm_cond.max()
            qd = cp.empty(length, dtype=cp.float32)
            err = libvhf_md.MD_batch_qd_max(
                ctypes.c_void_p(qd.data.ptr), ctypes.c_void_p(flat.data.ptr),
                ctypes.c_void_p(q.data.ptr), ctypes.c_void_p(dm_cond.data.ptr),
                ctypes.c_void_p(groups.data.ptr), len(groups), max_pairs, len(flat),
                ctypes.c_void_p(cp.cuda.get_current_stream().ptr),
                ctypes.c_void_p(index.data.ptr), ctypes.c_void_p(sorted_pairs.data.ptr),
                ctypes.c_void_p(scaled_q.data.ptr), ctypes.c_void_p(max_dm.data.ptr))
            if err:
                raise RuntimeError('MD_batch_qd_max failed')
            pair_mappings = {k: (sorted_pairs[a], scaled_q[a], qd[b])
                             for k, (a, b) in self._pair_slices.items()}
        else:
            sorted_pairs = None
            pair_mappings = _make_pair_qd_cond(group_by_density, self.bas_pair_cache, dm_cond)
        dm_cond = None

        pair_lst = []
        task_offsets = {} # the pair_loc offsets for each ij pair
        p0 = p1 = 0
        ij_tasks = ((i, j) for i in range(n_groups) for j in range(i+1))
        for key in ij_tasks:
            pair_ij_mapping = pair_mappings[key][0]
            pair_lst.append(pair_ij_mapping)
            p0, p1 = p1, p1 + pair_ij_mapping.size
            task_offsets[key] = p0
        pair_mapping_size = p1
        if sorted_pairs is None:
            pair_lst = cp.asarray(cp.hstack(pair_lst), dtype=np.int32)
        else:
            pair_lst = sorted_pairs

        pair_loc = self.pair_loc
        dm_xyz_size = self.dm_xyz_size
        log.debug1('dm_xyz_size = %s, nao = %s, pair_mapping_size = %s',
                   dm_xyz_size, nao, pair_mapping_size)

        cooperative = group_by_density and self._ao_data is not None and dms.dtype == np.float64
        if cooperative:
            dm_xyz = cp.empty((1, dm_xyz_size), dtype=cp.float64)
            self._apply_et(dms, dm_xyz, pair_lst, False)
        elif self.h_shls:
            dm_xyz = _dm_to_Rt(self.sorted_mol, dms, pair_lst, pair_loc)
        else:
            dm_xyz = _dm_to_Rt(self.sorted_mol, dms, pair_lst, pair_loc, self.rys_envs)

        tasks = []
        for i in range(n_groups):
            for j in range(i+1):
                for k in range(i+1):
                    for l in range(k+1):
                        if i == k and j < l: continue
                        tasks.append((i,j,k,l))
        schemes = {t: _md_j_engine_quartets_scheme(t, n_dm=n_dm) for t in tasks}
        workers = self._workers if group_by_density and log.verbose < logger.DEBUG1 else ()
        tasks = iter(tasks)

        def proc(dm_xyz):
            device_id = cp.cuda.device.get_device_id()
            stream = cp.cuda.stream.get_current_stream()
            log = logger.new_logger(self.mol, verbose)
            t1 = log.init_timer()

            dm_xyz = asarray(dm_xyz) # transfer to current device
            vj_xyz = cp.zeros_like(dm_xyz)

            _pair_mappings = pair_mappings
            if device_id > 0: # Ensure the precomputation avail on each device
                _pair_mappings = {k: [cp.asarray(x) for x in v]
                                  for k, v in pair_mappings.items()}
            _pair_loc_gpu = cp.asarray(pair_loc)

            timing_collection = jk._TimingCollector(log.timer_debug1)
            kern_counts = 0
            boys = _get_boys_table()
            kern = libvhf_md.MD_build_j
            rys_envs = self.rys_envs
            extra = ()
            if mixed:
                locations, ntile = self._tiles
                weights, split, geometry = _fp32_tiles(
                    dm_xyz, cp.asarray(pair_lst), _pair_loc_gpu, cp.asarray(groups),
                    max_pairs, ntile, rys_envs, cp.asarray(self._fp32_norm), stream)
                kern = libvhf_md.MD_build_j_mixed

            for task, target in _quartet_streams(tasks, stream, workers):
                i, j, k, l = task
                shls_slice = l_ctr_bas_loc[[i, i+1, j, j+1, k, k+1, l, l+1]]
                pair_ij_mapping, q_cond_ij, qd_ij = _pair_mappings[i,j]
                pair_kl_mapping, q_cond_kl, qd_kl = _pair_mappings[k,l]
                npairs_ij = pair_ij_mapping.size
                npairs_kl = pair_kl_mapping.size
                if npairs_ij == 0 or npairs_kl == 0:
                    continue
                pair_ij_loc = _pair_loc_gpu[task_offsets[i,j]:]
                pair_kl_loc = _pair_loc_gpu[task_offsets[k,l]:]
                scheme = schemes[task]
                if mixed:
                    extra = (None,) * 5
                    if i+j <= 6 and k+l <= 4 and i+j+k+l <= 9:
                        extra = (ctypes.c_void_p(split.data.ptr),
                                 ctypes.c_void_p(weights[locations[i,j]:].data.ptr),
                                 ctypes.c_void_p(weights[locations[k,l]:].data.ptr),
                                 ctypes.c_void_p(geometry[locations[i,j]:].data.ptr),
                                 ctypes.c_void_p(geometry[locations[k,l]:].data.ptr))
                err = kern(
                    ctypes.cast(vj_xyz.data.ptr, ctypes.c_void_p),
                    ctypes.cast(dm_xyz.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(n_dm), ctypes.c_int(dm_xyz_size),
                    ctypes.byref(rys_envs), (ctypes.c_int*6)(*scheme),
                    (ctypes.c_int*8)(*shls_slice),
                    ctypes.c_int(npairs_ij), ctypes.c_int(npairs_kl),
                    ctypes.cast(pair_ij_mapping.data.ptr, ctypes.c_void_p),
                    ctypes.cast(pair_kl_mapping.data.ptr, ctypes.c_void_p),
                    ctypes.cast(pair_ij_loc.data.ptr, ctypes.c_void_p),
                    ctypes.cast(pair_kl_loc.data.ptr, ctypes.c_void_p),
                    ctypes.cast(qd_ij.data.ptr, ctypes.c_void_p),
                    ctypes.cast(qd_kl.data.ptr, ctypes.c_void_p),
                    ctypes.cast(q_cond_ij.data.ptr, ctypes.c_void_p),
                    ctypes.cast(q_cond_kl.data.ptr, ctypes.c_void_p),
                    ctypes.c_float(self._log_cutoff),
                    mol._atm.ctypes, ctypes.c_int(mol.natm),
                    mol._bas.ctypes, ctypes.c_int(mol.nbas), mol._env.ctypes,
                    boys, ctypes.c_void_p(target.ptr), *extra)

                llll = f'({l_symb[i]}{l_symb[j]}|{l_symb[k]}{l_symb[l]})'
                if err != 0:
                    raise RuntimeError(f'MD_build_j kernel for {llll} failed')
                kern_counts += 1

                if log.verbose >= logger.DEBUG1:
                    ntasks = npairs_ij * npairs_kl
                    msg = f'processing {llll}, scheme={scheme} tasks ~= {ntasks}'
                    t1 = timing_collection.collect(llll, t1, msg)
                if num_devices > 1:
                    stream.synchronize()
            return vj_xyz, kern_counts, timing_collection

        results = multi_gpu.run(proc, args=(dm_xyz,), non_blocking=True)
        if log.verbose >= logger.DEBUG1:
            log.debug1('kernel launches %d', sum(x[1] for x in results))
            jk._TimingCollector.summary(log.debug1, (x[2] for x in results))

        vj_xyz = multi_gpu.array_reduce([x[0] for x in results], inplace=True)

        h_shls = self.h_shls
        if h_shls:
            vj = _Rt_to_dm(self.sorted_mol, vj_xyz, pair_lst, pair_loc)
            vj *= 2.
            mol = self.sorted_mol
            log.debug3('Integrals for %s functions on CPU',
                       lib.param.ANGULAR[LMAX+1])
            scripts = 'ji->s2kl'
            shls_excludes = [0, h_shls[0]] * 4
            vs_h = _vhf.direct_mapdm('int2e_cart', 's8', scripts,
                                     dms.get(), 1, mol._atm, mol._bas, mol._env,
                                     shls_excludes=shls_excludes)
            vj1 = asarray(vs_h)
            vj += hermi_triu(vj1)
        elif cooperative:
            vj = cp.zeros_like(dms)
            self._apply_et(vj, vj_xyz, pair_lst, True)
            vj = transpose_sum(vj)
            vj *= 2.
        else:
            vj = _Rt_to_dm(self.sorted_mol, vj_xyz, pair_lst, pair_loc, self.rys_envs)
            vj *= 2.
        return vj

    def _ao_transform(self, mat, inverse):
        ptr, idx, coeff = self._ao_data[inverse]
        n = len(ptr)-1
        out = cp.empty((1, n, n))
        err = libvhf_md.MD_j_ao(
            ctypes.c_void_p(out.data.ptr), ctypes.c_void_p(mat.data.ptr),
            ctypes.c_void_p(ptr.data.ptr), ctypes.c_void_p(idx.data.ptr),
            ctypes.c_void_p(coeff.data.ptr), n, mat.shape[-1],
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err:
            raise RuntimeError('MD_j_ao failed')
        return out

    def _apply_et(self, dm, rt, pairs, inverse):
        stream = cp.cuda.get_current_stream()
        high = stream
        if self._workers and self._low_pairs < len(pairs):
            high = self._workers[-1]
            ready = stream.record(cp.cuda.Event(disable_timing=True))
            high.wait_event(ready)
        err = libvhf_md.MD_j_et(
            ctypes.c_void_p(dm.data.ptr), ctypes.c_void_p(rt.data.ptr),
            ctypes.byref(self.rys_envs), ctypes.c_void_p(pairs.data.ptr),
            ctypes.c_void_p(self.pair_loc.data.ptr), len(pairs), self._low_pairs,
            int(inverse), ctypes.c_void_p(stream.ptr), ctypes.c_void_p(high.ptr))
        if high is not stream:
            stream.wait_event(high.record(ready))
        if err:
            raise RuntimeError('MD_j_et failed')

def _quartet_streams(tasks, stream, workers):
    # All quartets read the same density and add to vj_xyz atomically.
    # Join before vj_xyz is transformed or any input storage is released.
    streams = (stream,) + workers
    if workers:
        event = stream.record(cp.cuda.Event(disable_timing=True))
        for worker in workers:
            worker.wait_event(event)
    try:
        # Process each bra row in order. For the ket, wait only for
        # the preceding row's contribution to that same output group.
        done = {}
        for task in tasks:
            i, j, k, l = task
            target = streams[(i*(i+1)//2+j) % len(streams)]
            if workers:
                if (k,l) in done:
                    target.wait_event(done[k,l])
                else:
                    done[k,l] = cp.cuda.Event(disable_timing=True)
            yield task, target
            if workers:
                target.record(done[k,l])
    finally:
        for worker in workers:
            stream.wait_event(worker.record(event))


def _cache_q_cond_and_non0pairs(mol, rys_envs, precision):
    assert all(mol.uniq_l_ctr[:,1] == 1)
    bas_pair_cache = jk._cache_q_cond_and_non0pairs(mol, rys_envs, precision,
                                                    tile=1)
    uniq_l = mol.uniq_l_ctr[:,0]
    lmax = min(uniq_l.max(), LMAX)
    # The pairs for MD-J must include all pairs between angular moments.
    # bas_pair_cache are l_ctr-indexed. The missing (li,lj) entries are filled
    # zero-length orbital-pairs.
    padding = (cp.zeros(0, dtype=np.uint32), cp.zeros(0, dtype=np.float32))
    out = {(li, lj): padding for li in range(lmax+1) for lj in range(li+1)}
    for i, j in bas_pair_cache:
        li = uniq_l[i]
        lj = uniq_l[j]
        pair_ij, q_cond, s_cond = bas_pair_cache[i, j]
        idx = cp.argsort(q_cond)[::-1]
        out[li, lj] = pair_ij[idx], q_cond[idx]
    return out

def _sparse_ao(mol):
    # Each block maps contracted AOs to primitive Cartesian AOs.
    # SortedGTO reorders the primitive shells after decontraction.
    from scipy.sparse import block_diag
    from pyscf.gto import NCTR_OF, cart2sph
    blocks = {}
    for shell in mol.recontract_bas:
        l, nprim, nctr, offset = shell[[ANG_OF, NPRIM_OF, NCTR_OF, PTR_COEFF]]
        if offset not in blocks:
            c = mol.recontract_coef[offset:offset+nctr*nprim].reshape(nctr, nprim)
            t = np.eye((l+1)*(l+2)//2) if mol.mol.cart else cart2sph(l, normalized='sp')
            blocks[offset] = np.kron(c.T, t)
    coeff = block_diag([blocks[p] for p in mol.recontract_bas[:,PTR_COEFF]], format='csr')
    coeff.eliminate_zeros()
    coeff = coeff[np.argsort(mol.get_ao_idx(cart=True))]
    return [tuple(map(cp.asarray, (c.indptr, c.indices, c.data)))
            for c in (coeff, coeff.T.tocsr())]

def _ao_norm(mol):
    from pyscf.gto import NCTR_OF, cart2sph
    # Upper bound on the absolute column sums of the AO recontraction,
    # including the Cartesian-to-spherical transformation.
    ncart = [1., 1., 1., 1., 1.]
    if not mol.mol.cart:
        for l in (2, 3, 4):
            ncart[l] = abs(cart2sph(l, normalized='sp')).sum(axis=0).max()
    norms = np.ones(len(mol.recontract_bas))
    for i, shell in enumerate(mol.recontract_bas):
        l, nprim, nctr, offset = shell[[ANG_OF, NPRIM_OF, NCTR_OF, PTR_COEFF]]
        if l <= 4:
            c = mol.recontract_coef[offset:offset+nctr*nprim].reshape(nctr, nprim)
            norms[i] = ncart[l] * abs(c).sum(axis=1).max()
    return norms[mol.shell_to_recontract_bas]


def _fp32_tiles(dm, pairs, pair_loc, groups, max_pairs, ntile, envs, norm, stream):
    weights = cp.empty((ntile, 3), dtype=cp.float64)
    split = cp.empty((dm.size, 2), dtype=cp.float32)
    geometry = cp.empty((ntile, 5, 16), dtype=cp.float64)
    err = libvhf_md.MD_j_pair_norm(
        ctypes.c_void_p(weights.data.ptr), ctypes.byref(envs),
        ctypes.c_void_p(pairs.data.ptr), ctypes.c_void_p(pair_loc.data.ptr),
        ctypes.c_void_p(dm.data.ptr), ctypes.c_void_p(norm.data.ptr),
        ctypes.c_void_p(groups.data.ptr), len(groups), max_pairs,
        ctypes.c_void_p(stream.ptr), ctypes.c_void_p(split.data.ptr),
        ctypes.c_void_p(geometry.data.ptr))
    if err:
        raise RuntimeError('MD_j_pair_norm failed')
    # Rank sources by size. Charge each target for all smaller sources
    # as well, including those the integral screen will discard.
    rank = cp.argsort(weights[:,1])
    prefix = cp.empty(weights.shape, dtype=cp.float32)
    err = libvhf_md.MD_j_prefix(
        ctypes.c_void_p(prefix.data.ptr), ctypes.c_void_p(weights.data.ptr),
        ctypes.c_void_p(rank.data.ptr), len(rank), ctypes.c_void_p(stream.ptr))
    if err:
        raise RuntimeError('MD_j_prefix failed')
    return prefix, split, geometry


if BACKEND == 'cuda':
    # One stable sort for all shell groups. The high word orders groups.
    # In large groups the low word orders the original FP32 density keys.
    _md_pair_keys = cp.ElementwiseKernel(
        'int32 pair, float32 q, int32 tag, raw float32 dm_cond', 'uint64 key',
        """
        unsigned int order;
        if (tag < 0) {
            order = ~(unsigned int)i;
        } else {
            unsigned int bits = __float_as_uint(q * 2048.f + dm_cond[pair]);
            order = bits ^ ((bits >> 31) ? 0xffffffffU : 0x80000000U);
        }
        unsigned int group = tag < 0 ? ~tag : tag;
        key = ((unsigned long long)(~group) << 32) | order;
        """, 'md_pair_keys')


def _make_pair_qd_cond(group_by_density, bas_pair_cache, dm_cond):
    dm_cond = dm_cond.ravel()
    # Scale both Schwarz factors by sqrt(max|D|) for the coarse block test.
    # Cancel the scale in the directional tests, which use the local density.
    shift = dm_cond.max() * np.float32(.5)
    scaled_dm = dm_cond - shift
    out = {}
    for k, (pair, q_cond) in bas_pair_cache.items():
        if len(pair) == 0:
            qd_batch_max = q_cond
        elif group_by_density:
            if len(pair) >= 2048:
                # Group similar density bounds while keeping a descending
                # upper bound on the Schwarz estimate for each tile.
                q_cond = cp.ceil(q_cond)
                # Finite log densities span less than 2048.
                idx = cp.argsort(q_cond*2048 + dm_cond[pair])[::-1]
                pair = pair[idx]
            # One warp writes 32 + 16 + 8 + 4 + 2 + 1 maxima.
            qd_batch_max = cp.empty(((pair.size+31)//32)*63, dtype=np.float32)
            err = libvhf_md.MD_qd_max(
                ctypes.c_void_p(qd_batch_max.data.ptr), ctypes.c_void_p(pair.data.ptr),
                ctypes.c_void_p(q_cond.data.ptr), ctypes.c_void_p(scaled_dm.data.ptr),
                ctypes.c_int(pair.size), ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
            if err:
                raise RuntimeError('MD_qd_max failed')
        else:
            qd_batch_max = _make_tile_max_hierarchy(q_cond + scaled_dm[pair])
        out[k] = pair, q_cond + shift, qd_batch_max
    return out

def _make_tile_max_hierarchy(sub_q):
    size_aligned = (sub_q.size+31) & 0xffffffe0 # 32-element aligned
    offset2 = size_aligned
    offset4 = offset2 + size_aligned // 2
    offset8 = offset4 + size_aligned // 4
    offset16 = offset8 + size_aligned // 8
    offset32 = offset16 + size_aligned // 16
    tile_max = cp.full(offset32+size_aligned//32, -700., dtype=np.float32)
    tile_max[:sub_q.size] = sub_q.ravel()
    tile1_max = tile_max[:offset2]
    tile2_max = tile1_max.reshape(-1,2).max(axis=1, out=tile_max[offset2:offset4])
    tile4_max = tile2_max.reshape(-1,2).max(axis=1, out=tile_max[offset4:offset8])
    tile8_max = tile4_max.reshape(-1,2).max(axis=1, out=tile_max[offset8:offset16])
    tile16_max = tile8_max.reshape(-1,2).max(axis=1, out=tile_max[offset16:offset32])
    tile32_max = tile16_max.reshape(-1,2).max(axis=1, out=tile_max[offset32:]) # noqa
    return tile_max

VJ_IJ_REGISTERS = 11
MULTI_VJ_IJ_REGISTERS = 8
RT_TMP_REGISTERS = 31
RT2_IDX_CACHE_SIZE = 35 * 56
def _md_j_engine_quartets_scheme(ls, shm_size=SHM_SIZE, n_dm=1):
    vj_ij_registers = VJ_IJ_REGISTERS
    if n_dm > 1:
        vj_ij_registers = MULTI_VJ_IJ_REGISTERS
        n_dm = 4

    li, lj, lk, ll = ls
    order = li + lj + lk + ll
    lij = li + lj
    lkl = lk + ll
    nf3ij = (lij+1)*(lij+2)*(lij+3)//6
    nf3kl = (lkl+1)*(lkl+2)*(lkl+3)//6
    Rt_size = (order+1)*(order+2)*(order+3)//6
    gout_stride_min = max(
        _nearest_power2(int((nf3ij+vj_ij_registers-1) / vj_ij_registers), False),
        _nearest_power2(int((Rt_size+RT_TMP_REGISTERS-1) / RT_TMP_REGISTERS), False))

    unit = order+1 + Rt_size
    #counts = shm_size // ((unit+gout_stride_min-1)//gout_stride_min*8)
    counts = shm_size // (unit*8)
    threads = THREADS
    if counts * gout_stride_min >= threads:
        nsq = threads // gout_stride_min
    else:
        nsq = _nearest_power2(counts)
    kl = _nearest_power2(int(nsq**.5))
    ij = nsq // kl

    cache_Rt2_idx = nf3ij * nf3kl <= RT2_IDX_CACHE_SIZE
    if cache_Rt2_idx:
        shm_size -= nf3ij * nf3kl * 2

    # Single-density kernels cache the center and two inverse exponent powers.
    pair_size = 5 if n_dm == 1 else 4
    ij_size = pair_size + nf3ij*n_dm
    kl_size = pair_size + nf3kl*n_dm
    # Small high-angular-momentum pair lists need enough blocks to fill the GPU.
    if n_dm == 1:
        tilex = tiley = 1 if order >= 10 else 2
    else:
        tilex = 32
        # Guess number of batches for kl indices
        tiley = (shm_size//8 - nsq*unit - ij*ij_size) // (kl*kl_size)
        tiley = min(tilex, tiley)
        tiley = tiley // 4 * 4
        if tiley < 4:
            tiley = 4
        if li == lk and lj == ll:
            tilex = tiley
    # vj_cache reuses the ij cache and recurrence workspace.
    vj_cache_reserve = n_dm * threads - nsq*unit
    cache_size = max(ij*ij_size, vj_cache_reserve) + kl*tiley*kl_size
    while (nsq * unit + cache_size) * 8 > shm_size:
        nsq //= 2
        assert nsq >= 1
        kl = _nearest_power2(int(nsq**.5))
        ij = nsq // kl
        cache_size = max(ij*ij_size, vj_cache_reserve) + kl*tiley*kl_size
    gout_stride = threads // nsq
    buflen = (nsq * unit + cache_size) * 8
    if cache_Rt2_idx:
        buflen += nf3ij * nf3kl * 2
    return ij, kl, gout_stride, tilex, tiley, buflen

def _dm_to_Rt(mol, dm, shl_pair_idx, pair_loc, envs=None, out=None):
    ao_loc = mol.ao_loc
    nao = ao_loc[-1]
    dm_ndim = dm.ndim
    dm = dm.reshape(-1,nao,nao)
    n_dm = len(dm)
    dm_xyz_size = int(pair_loc[-1])
    out = ndarray((n_dm, dm_xyz_size), buffer=out)

    if envs is None:
        # on CPU
        dm = cp.asnumpy(dm)
        dm_xyz = np.empty((n_dm, dm_xyz_size))
        pair_loc = np.asarray(cp.asnumpy(pair_loc), dtype=np.int32)
        shl_pair_idx = np.asarray(cp.asnumpy(shl_pair_idx), dtype=np.int32)
        # Must use this modified _env to ensure the consistency with GPU kernel
        # In this _env, normalization coefficients for s and p funcitons are scaled.
        _env = _scale_sp_ctr_coeff(mol)
        libvhf_md.Et_dot_dm(
            dm_xyz.ctypes, dm.ctypes,
            ctypes.c_int(n_dm), ctypes.c_int(dm_xyz_size),
            ao_loc.ctypes, pair_loc.ctypes,
            shl_pair_idx.ctypes, ctypes.c_int(len(shl_pair_idx)),
            ctypes.c_int(mol.nbas), mol._bas.ctypes, _env.ctypes)
        out.set(dm_xyz)
    else:
        dm = cp.asarray(dm)
        pair_loc = cp.asarray(pair_loc, dtype=np.int32)
        shl_pair_idx = cp.asarray(shl_pair_idx, dtype=np.int32)
        err = libvhf_md.dm_to_Rt(
            ctypes.cast(out.data.ptr, ctypes.c_void_p),
            ctypes.cast(dm.data.ptr, ctypes.c_void_p),
            ctypes.c_int(n_dm), ctypes.byref(envs),
            ctypes.cast(shl_pair_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(pair_loc.data.ptr, ctypes.c_void_p),
            ctypes.c_int(len(shl_pair_idx)),
            ctypes.c_void_p(envs.ao_loc),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('dm_to_Rt kernel failed')

    if dm_ndim == 2:
        out = out[0]
    return out

def _Rt_to_dm(mol, dm_xyz, shl_pair_idx, pair_loc, envs=None, out=None):
    ao_loc = mol.ao_loc
    nao = ao_loc[-1]
    dm_ndim = dm_xyz.ndim
    dm_xyz_size = dm_xyz.shape[-1]
    dm_xyz = dm_xyz.reshape(-1,dm_xyz_size)
    n_dm = len(dm_xyz)
    out = ndarray((n_dm, nao, nao), buffer=out)
    out[:] = 0.

    if envs is None:
        # on CPU
        dm = np.zeros((n_dm, nao, nao))
        dm_xyz = cp.asnumpy(dm_xyz)
        pair_loc = np.asarray(cp.asnumpy(pair_loc), dtype=np.int32)
        shl_pair_idx = np.asarray(cp.asnumpy(shl_pair_idx), dtype=np.int32)
        _env = _scale_sp_ctr_coeff(mol)
        libvhf_md.jengine_dot_Et(
            dm.ctypes, dm_xyz.ctypes,
            ctypes.c_int(n_dm), ctypes.c_int(dm_xyz_size),
            ao_loc.ctypes, pair_loc.ctypes,
            shl_pair_idx.ctypes, ctypes.c_int(len(shl_pair_idx)),
            ctypes.c_int(mol.nbas), mol._bas.ctypes, _env.ctypes)
        out.set(dm)
    else:
        dm_xyz = cp.asarray(dm_xyz)
        pair_loc = cp.asarray(pair_loc, dtype=np.int32)
        shl_pair_idx = cp.asarray(shl_pair_idx, dtype=np.int32)
        err = libvhf_md.Rt_to_dm(
            ctypes.cast(out.data.ptr, ctypes.c_void_p),
            ctypes.cast(dm_xyz.data.ptr, ctypes.c_void_p),
            ctypes.c_int(n_dm), ctypes.byref(envs),
            ctypes.cast(shl_pair_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(pair_loc.data.ptr, ctypes.c_void_p),
            ctypes.c_int(len(shl_pair_idx)),
            ctypes.c_void_p(envs.ao_loc),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('Rt_to_dm kernel failed')

    out = transpose_sum(out)
    if dm_ndim == 1:
        out = out[0]
    return out
