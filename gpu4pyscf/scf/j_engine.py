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
from pyscf.gto import ATOM_OF, ANG_OF, NPRIM_OF, PTR_EXP, PTR_COEFF, PTR_COORD
from gpu4pyscf import __config__
from gpu4pyscf.lib.rys import _get_boys_table
from gpu4pyscf.lib.cupy_helper import load_library, transpose_sum, asarray
from gpu4pyscf.__config__ import shm_size
from gpu4pyscf.lib import logger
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

def get_j(mol, dm, hermi=1, vhfopt=None, verbose=None):
    r'''Compute the Coulomb (J) matrix on the current GPU.

    Quartets containing h or higher shells are evaluated on the CPU.

    Parameters
    ----------
    mol : pyscf.gto.Mole
        Mole object that defines the basis set and molecular geometry.
    dm : ndarray or sequence of ndarray
        Density matrix or a sequence of density matrices. If multiple density
        matrices are provided, each is screened and contracted independently
        using the same optimizer and precision setting.
    hermi : int, optional
        Symmetry of the density matrix:
        - ``0``: no symmetry
        - ``1``: Hermitian
        - ``2``: anti-Hermitian
    vhfopt : gpu4pyscf.scf.j_engine._VHFOpt object, optional
        The optimizer sets the absolute error target per J matrix element
        to 10 times direct_scf_tol at build time. Each call uses the current
        density to screen integrals and select the arithmetic precision.
        Set vhfopt.mixed_precision to select the contraction precision.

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
    sparse_ao = hermi == 1 and vhfopt._ao_data is not None and dms.dtype == np.float64
    if sparse_ao:
        dms = vhfopt._ao_transform(dms, False)
    else:
        dms = vhfopt.apply_coeff_C_mat_CT(dms)
    if hermi != 1:
        dms = transpose_sum(dms)
        dms *= .5

    vj = vhfopt.get_j(dms, log)
    #:vj = cp.einsum('pi,npq,qj->nij', vhfopt.coeff, cp.asarray(vj), vhfopt.coeff)
    if sparse_ao:
        vj = vhfopt._ao_transform(vj, True)
    else:
        vj = vhfopt.apply_coeff_CT_mat_C(vj)
    vj = vj.reshape(dm.shape)
    log.timer('vj', *cput0)
    return vj

class _VHFOpt(jk._VHFOpt):
    """Optimizer for four-center Coulomb contractions.

    Attributes
    ----------
    mixed_precision : bool
        False executes FP32+FP64 kernels.
        True executes FP32+ffloat+FP64 kernels.
    """

    mixed_precision = __config__.mixed_precision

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
        norms = _ao_norm(mol)
        # Statistical L2 screening bound: preserve contraction amplification
        # norms.max()**2 while scaling inter-atomic pair accumulation as sqrt(nao),
        # with a floor of 40 for coherent same-atom shell-pair sums.
        self._log_cutoff = math.log(self.j_tol / (max(40.0, math.sqrt(mol.nao)) * norms.max()**2))

        self._ao_data = None if self.h_shls else _sparse_ao(mol)
        # The source in tile_bounds[..+0] ~ q_cond * _fp32_norm, which includes
        # a scale = shell-pair multiplicity * 1/j_tol.
        scale = np.sqrt(2 / self.j_tol)
        self._fp32_norm = cp.asarray(norms * scale)
        self._prepare_pair_buckets(mol)
        log.timer('Initialize q_cond', *cput0)
        return self

    def _prepare_pair_buckets(self, mol):
        # Merge (li, lj) groups with equal Hermite order lij = li + lj into at most
        # 2*lmax+1 buckets. Keep the Morton and exponent keys for sorting,
        # and compute geometry only for active pairs during each J build.
        lij_groups = {}
        for (li, lj), (p_ij, q_ij) in self.bas_pair_cache.items():
            if p_ij.size > 0:
                lij_groups.setdefault(li + lj, []).append((p_ij, q_ij))
        active_lijs = sorted(lij_groups.keys())
        self._1dm_lijs = active_lijs
        # Only the general kernel needs a launch scheme.
        self._1dm_tasks = []
        for ia, lij in enumerate(active_lijs):
            for lkl in active_lijs[:ia + 1]:
                unrolled = lij <= 6 and lij + lkl < 10
                scheme = (0,) * 6
                if not unrolled:
                    scheme = _md_j_engine_quartets_scheme((lij, 0, lkl, 0))
                self._1dm_tasks.append((lij, lkl, unrolled and lkl <= 4, scheme))
        # Compute 3x3 principal-axis rotation of atom coordinates once on CPU.
        coords = np.asarray(mol.atom_coords(), dtype=np.float64)
        if len(coords) >= 3:
            centered = coords - coords.mean(axis=0)
            cov = centered.T @ centered
            eigvals, eigvecs = np.linalg.eigh(cov)
            pca_rot = eigvecs[:, ::-1].T.copy()
        else:
            pca_rot = np.eye(3, dtype=np.float64)
        rot_coords = coords @ pca_rot.T
        c_min = rot_coords.min(axis=0) - 1e-3
        c_span = np.maximum(rot_coords.max(axis=0) - c_min + 1e-3, 1e-3)
        c_inv = 1.0 / c_span
        pca_rot_gpu = cp.asarray(pca_rot.ravel(), dtype=cp.float64)

        stream = cp.cuda.get_current_stream()
        p_list, q_list, binfo_list = [], [], []
        bucket_meta = []
        off = 0
        self.dm_xyz_size = 0
        for b_idx, lij in enumerate(active_lijs):
            parts = lij_groups[lij]
            p_b = cp.concatenate([x[0] for x in parts]).astype(cp.int32, copy=False)
            q_b = cp.concatenate([x[1] for x in parts]).astype(cp.float32, copy=False)
            n_b = int(p_b.size)
            # Adaptive per-bucket 2D (q, qd) resolution (H15 + H23): 16x16 / 32x32 / 64x64
            # keeps enough pairs per cell for 3D PCA Morton spatial coherence (warp_asymp).
            bshift = 4 if n_b < 2048 else (5 if n_b < 100000 else 6)
            binfo_list.append(cp.full(n_b, (bshift << 4) | b_idx, dtype=cp.uint8))
            nf3 = (lij + 1) * (lij + 2) * (lij + 3) // 6
            self.dm_xyz_size += n_b * nf3
            bucket_meta.append((nf3, lij))
            p_list.append(p_b)
            q_list.append(q_b)
            off += n_b

        self._1dm_n_tot = off
        self._1dm_n_buckets = len(active_lijs)
        if off > 0:
            self._1dm_all_pairs = cp.concatenate(p_list)
            self._1dm_all_q = cp.concatenate(q_list)
            self._1dm_all_binfo = cp.concatenate(binfo_list)
            self._1dm_all_morton = cp.empty(off, dtype=cp.uint32)
            err = libvhf_md.MD_morton_keys(
                ctypes.c_void_p(self._1dm_all_morton.data.ptr),
                ctypes.c_void_p(self._1dm_all_pairs.data.ptr), ctypes.byref(self.rys_envs),
                ctypes.c_void_p(pca_rot_gpu.data.ptr),
                ctypes.c_double(float(c_min[0])), ctypes.c_double(float(c_min[1])), ctypes.c_double(float(c_min[2])),
                ctypes.c_double(float(c_inv[0])), ctypes.c_double(float(c_inv[1])), ctypes.c_double(float(c_inv[2])),
                ctypes.c_int(off), ctypes.c_void_p(stream.ptr))
            if err:
                raise RuntimeError('MD_morton_keys failed')
            self._1dm_global_q_max = float(self._1dm_all_q.max())
            self._1dm_bucket_meta = cp.asarray(np.asarray(bucket_meta, dtype=np.int32).ravel())
            self._1dm_max_blk32 = sum((int(x.size) + 31) // 32 for x in p_list)
            self._1dm_max_tiles = sum(((int(x.size) + 15) // 16) if lij <= 6 else 0
                                      for x, lij in zip(p_list, active_lijs))
        else:
            self._1dm_all_pairs = cp.zeros(0, dtype=cp.int32)
            self._1dm_all_q = cp.zeros(0, dtype=cp.float32)
            self._1dm_all_binfo = cp.zeros(0, dtype=cp.uint8)
            self._1dm_all_morton = cp.zeros(0, dtype=cp.uint32)
            self._1dm_global_q_max = -700.0
            self._1dm_bucket_meta = cp.zeros(0, dtype=cp.int32)
            self._1dm_max_blk32 = 0
            self._1dm_max_tiles = 0
        self._1dm_ws = None

    def _ensure_1dm_ws(self):
        if self._1dm_ws is not None:
            return self._1dm_ws
        n_tot = self._1dm_n_tot
        nb = self._1dm_n_buckets
        n_max_blks = max(1, (n_tot + 255) // 256)
        max_hier = max(1, self._1dm_max_blk32 * 63)
        max_tiles = max(1, self._1dm_max_tiles)
        nbas = self.sorted_mol.nbas
        ws = {
            'dm_cond': cp.empty(nbas * nbas, dtype=cp.float32),
            'ao_loc': cp.asarray(self.sorted_mol.ao_loc, dtype=cp.int32),
            'work_qd': cp.empty(max(1, n_tot), dtype=cp.float32),
            'work_keys': cp.empty(max(1, n_tot), dtype=cp.uint64),
            'work_blk_max': cp.empty(n_max_blks + 1, dtype=cp.float32),
            'd_bucket_counts': cp.empty(16, dtype=cp.int32),
            'd_meta': cp.empty(8 + 4 * max(1, nb), dtype=cp.int32),
            'h_meta': np.empty(8 + 4 * max(1, nb), dtype=cp.int32),
            'd_bucket_rt': cp.empty(6 * max(1, nb), dtype=cp.int32),
            'out_pairs': cp.empty(max(1, n_tot), dtype=cp.int32),
            'out_loc': cp.empty(n_tot + 1, dtype=cp.int32),
            'out_group_offsets': cp.empty(nb + 1, dtype=cp.int32),
            'out_pair_groups': cp.empty((max(1, nb), 6), dtype=cp.int32),
            'out_pdata': cp.empty(max(1, n_tot * 5), dtype=cp.float64),
            'out_q_hier': cp.empty(max_hier, dtype=cp.float32),
            'out_qd_hier': cp.empty(max_hier, dtype=cp.float32),
            'dm_xyz': cp.empty(max(1, self.dm_xyz_size), dtype=cp.float64),
            'vj_xyz': cp.empty(max(1, self.dm_xyz_size), dtype=cp.float64),
            'tile_bounds': cp.empty((max_tiles, 3), dtype=cp.float64),
            'precision_bounds': cp.empty((max_tiles, 3), dtype=cp.float32),
            'split': cp.empty((max(1, self.dm_xyz_size), 2), dtype=cp.float32),
            'n_max_blks': n_max_blks,
        }
        self._1dm_ws = ws
        return ws

    def _get_j_1dm_compact(self, dms, vj):
        mol = self.sorted_mol
        nao = mol.ao_loc[-1]
        if self._1dm_n_tot == 0:
            return
        ws = self._ensure_1dm_ws()
        stream = cp.cuda.get_current_stream()
        err = libvhf_md.MD_condense_log_absmax_f32(
            ctypes.c_void_p(ws['dm_cond'].data.ptr),
            ctypes.c_void_p(dms.data.ptr),
            ctypes.c_void_p(ws['ao_loc'].data.ptr),
            ctypes.c_int(mol.nbas), ctypes.c_int(nao),
            ctypes.c_void_p(stream.ptr))
        if err:
            raise RuntimeError('MD_condense_log_absmax_f32 failed')

        nb = self._1dm_n_buckets
        h_meta = ws['h_meta']
        keys = ws['work_keys'][:self._1dm_n_tot]
        err = libvhf_md.MD_prepare_pair_sort_keys(
            ctypes.c_void_p(keys.data.ptr),
            ctypes.c_void_p(ws['d_bucket_counts'].data.ptr),
            ctypes.c_void_p(ws['work_qd'].data.ptr),
            ctypes.c_void_p(ws['work_blk_max'].data.ptr),
            ctypes.c_void_p(self._1dm_all_pairs.data.ptr),
            ctypes.c_void_p(self._1dm_all_q.data.ptr),
            ctypes.c_void_p(self._1dm_all_morton.data.ptr),
            ctypes.c_void_p(self._1dm_all_binfo.data.ptr),
            ctypes.c_void_p(ws['dm_cond'].data.ptr),
            ctypes.c_int(self._1dm_n_tot),
            ctypes.c_int(ws['n_max_blks']),
            ctypes.c_float(self._log_cutoff),
            ctypes.c_float(self._1dm_global_q_max),
            ctypes.c_void_p(stream.ptr))
        if err:
            raise RuntimeError('MD_prepare_pair_sort_keys failed')
        sorted_idx = cp.argsort(keys)
        rys_envs = self.rys_envs
        err = libvhf_md.MD_compact_active_pairs(
            h_meta.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_void_p(ws['d_meta'].data.ptr),
            ctypes.c_void_p(ws['d_bucket_rt'].data.ptr),
            ctypes.c_void_p(ws['out_pairs'].data.ptr),
            ctypes.c_void_p(ws['out_loc'].data.ptr),
            ctypes.c_void_p(ws['out_group_offsets'].data.ptr),
            ctypes.c_void_p(ws['out_pair_groups'].data.ptr),
            ctypes.c_void_p(ws['out_pdata'].data.ptr),
            ctypes.c_void_p(ws['out_q_hier'].data.ptr),
            ctypes.c_void_p(ws['out_qd_hier'].data.ptr),
            ctypes.c_void_p(sorted_idx.data.ptr),
            ctypes.c_void_p(self._1dm_all_pairs.data.ptr),
            ctypes.byref(rys_envs),
            ctypes.c_void_p(self._1dm_all_q.data.ptr),
            ctypes.c_void_p(ws['work_qd'].data.ptr),
            ctypes.c_void_p(self._1dm_all_binfo.data.ptr),
            ctypes.c_void_p(ws['d_bucket_counts'].data.ptr),
            ctypes.c_void_p(self._1dm_bucket_meta.data.ptr),
            ctypes.c_int(self._1dm_n_tot),
            ctypes.c_int(nb),
            ctypes.c_int(self._1dm_max_blk32),
            ctypes.c_void_p(stream.ptr))
        if err:
            raise RuntimeError('MD_compact_active_pairs failed to prepare active pairs and geometry')

        has_work = int(h_meta[0])
        total_p = int(h_meta[1])
        total_xyz = int(h_meta[2])
        ntile = int(h_meta[4])
        max_pairs = int(h_meta[5])
        low_pairs = int(h_meta[6])
        if not has_work or total_p == 0 or total_xyz == 0:
            return

        active_pairs = ws['out_pairs'][:total_p]
        active_loc = ws['out_loc'][:total_p + 1]
        dm_xyz = ws['dm_xyz'][:total_xyz].reshape(1, total_xyz)
        vj_xyz = ws['vj_xyz'][:total_xyz].reshape(1, total_xyz)
        vj_xyz.fill(0.)

        _Et_dot_dm(dm_xyz, dms, rys_envs, active_pairs, active_loc,
                   low_pairs, ws['out_group_offsets'])

        bmeta = {}
        for b_idx, lij in enumerate(self._1dm_lijs):
            m_b = int(h_meta[8 + 4 * b_idx + 0])
            p_off = int(h_meta[8 + 4 * b_idx + 1])
            h_off = int(h_meta[8 + 4 * b_idx + 2])
            t_off = int(h_meta[8 + 4 * b_idx + 3])
            if m_b > 0:
                bmeta[lij] = (m_b, p_off, h_off, t_off)

        boys = _get_boys_table()
        split = None
        precision_bounds = None
        if ntile > 0:
            tile_bounds = ws['tile_bounds'][:ntile]
            precision_bounds = ws['precision_bounds'][:ntile]
            split = ws['split'][:total_xyz]
            err = libvhf_md.MD_j_pair_norm(
                ctypes.c_void_p(tile_bounds.data.ptr), ctypes.byref(rys_envs),
                ctypes.c_void_p(active_pairs.data.ptr), ctypes.c_void_p(active_loc.data.ptr),
                ctypes.c_void_p(dm_xyz.data.ptr), ctypes.c_void_p(self._fp32_norm.data.ptr),
                ctypes.c_void_p(ws['out_pair_groups'].data.ptr), nb, max_pairs,
                ctypes.c_void_p(stream.ptr), ctypes.c_void_p(split.data.ptr))
            if err:
                raise RuntimeError('MD_j_pair_norm failed')
            sorted_tile_ids = cp.argsort(tile_bounds[:, 1])
            err = libvhf_md.MD_j_precision_bounds(
                ctypes.c_void_p(precision_bounds.data.ptr), ctypes.c_void_p(tile_bounds.data.ptr),
                ctypes.c_void_p(sorted_tile_ids.data.ptr), ntile, ctypes.c_void_p(stream.ptr))
            if err:
                raise RuntimeError('MD_j_precision_bounds failed')

        pb_ptr = precision_bounds.data.ptr if precision_bounds is not None else 0
        split_ptr = split.data.ptr if split is not None else 0

        task_rows = []
        for lij, lkl, supports_mixed, scheme in self._1dm_tasks:
            if lij not in bmeta or lkl not in bmeta:
                continue
            m_ij, p_ij, h_ij, t_ij = bmeta[lij]
            m_kl, p_kl, h_kl, t_kl = bmeta[lkl]
            use_mixed = supports_mixed and precision_bounds is not None
            task_rows.append((lij, lkl, m_ij, m_kl, p_ij, p_kl, h_ij, h_kl,
                              t_ij, t_kl, use_mixed, *scheme))
        if task_rows:
            tasks = np.asarray(task_rows, dtype=np.int32)
            err = libvhf_md.MD_build_j(
                ctypes.c_void_p(vj_xyz.data.ptr),
                ctypes.c_void_p(dm_xyz.data.ptr),
                ctypes.c_int(len(tasks)),
                tasks.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_void_p(ws['out_pairs'].data.ptr),
                ctypes.c_void_p(ws['out_loc'].data.ptr),
                ctypes.c_void_p(ws['out_qd_hier'].data.ptr),
                ctypes.c_void_p(ws['out_q_hier'].data.ptr),
                ctypes.c_void_p(ws['out_pdata'].data.ptr),
                ctypes.c_float(self._log_cutoff),
                boys, ctypes.c_void_p(stream.ptr),
                ctypes.c_void_p(split_ptr),
                ctypes.c_void_p(pb_ptr), ctypes.c_int(self.mixed_precision))
            if err:
                raise RuntimeError('MD_build_j failed')

        _jengine_dot_Et(vj, vj_xyz, rys_envs, active_pairs, active_loc,
                        low_pairs, ws['out_group_offsets'])

    def get_j(self, dms, verbose):
        if callable(dms):
            dms = dms()
        assert dms.ndim == 3 and dms.shape[1] == self.sorted_mol.ao_loc[-1]
        assert self.mol.omega == 0

        # Reuse the single-density workspace and screen each density separately.
        vj = cp.zeros_like(dms)
        for i in range(len(dms)):
            self._get_j_1dm_compact(dms[i:i+1], vj[i:i+1])
        if self.h_shls:
            log = logger.new_logger(self.mol, verbose)
            self._contract_high_l(dms.get(), 1, log, vj=vj)
        return vj

    def _ao_transform(self, mat, inverse):
        ptr, idx, coeff = self._ao_data[inverse]
        n = len(ptr)-1
        out = cp.empty((len(mat), n, n))
        err = libvhf_md.MD_j_ao(
            ctypes.c_void_p(out.data.ptr), ctypes.c_void_p(mat.data.ptr),
            ctypes.c_void_p(ptr.data.ptr), ctypes.c_void_p(idx.data.ptr),
            ctypes.c_void_p(coeff.data.ptr), n, mat.shape[-1], len(mat),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err:
            raise RuntimeError('MD_j_ao failed')
        return out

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
RT_TMP_REGISTERS = 31
RT2_IDX_CACHE_SIZE = 35 * 56
def _md_j_engine_quartets_scheme(ls, shm_size=SHM_SIZE):
    li, lj, lk, ll = ls
    order = li + lj + lk + ll
    lij = li + lj
    lkl = lk + ll
    nf3ij = (lij+1)*(lij+2)*(lij+3)//6
    nf3kl = (lkl+1)*(lkl+2)*(lkl+3)//6
    Rt_size = (order+1)*(order+2)*(order+3)//6
    gout_stride_min = max(
        _nearest_power2(int((nf3ij+VJ_IJ_REGISTERS-1) / VJ_IJ_REGISTERS), False),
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
    ij_size = 5 + nf3ij
    kl_size = 5 + nf3kl
    # Small high-angular-momentum pair lists need enough blocks to fill the GPU.
    tilex = tiley = 1 if order >= 10 else 2
    # vj_cache reuses the ij cache and recurrence workspace.
    vj_cache_reserve = threads - nsq*unit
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

def _Et_dot_dm(rt, dm, envs, pairs, pair_loc, low_pairs, group_offsets, *, mixed=False):
    err = libvhf_md.GEt_dot_dm(
        ctypes.c_void_p(rt.data.ptr), ctypes.c_void_p(dm.data.ptr),
        ctypes.byref(envs), ctypes.c_void_p(pairs.data.ptr),
        ctypes.c_void_p(pair_loc.data.ptr), len(pairs), low_pairs,
        len(dm) if dm.ndim == 3 else 1, rt.shape[-1], ctypes.c_int(mixed),
        ctypes.c_void_p(group_offsets.data.ptr), len(group_offsets)-1,
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err:
        raise RuntimeError('GEt_dot_dm failed')

def _jengine_dot_Et(vj, rt, envs, pairs, pair_loc, low_pairs, group_offsets):
    err = libvhf_md.Gjengine_dot_Et(
        ctypes.c_void_p(vj.data.ptr), ctypes.c_void_p(rt.data.ptr),
        ctypes.byref(envs), ctypes.c_void_p(pairs.data.ptr),
        ctypes.c_void_p(pair_loc.data.ptr), len(pairs), low_pairs,
        len(vj) if vj.ndim == 3 else 1, rt.shape[-1],
        ctypes.c_void_p(group_offsets.data.ptr), len(group_offsets)-1,
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err:
        raise RuntimeError('Gjengine_dot_Et failed')

def _cpu_pair_blocks(xyz, pair_loc, group_offsets):
    # CPU Et uses [pair, component]. GPU contractions use [component, pair].
    offsets = cp.asnumpy(group_offsets)
    for p0, p1 in zip(offsets[:-1], offsets[1:]):
        if p1 > p0:
            block = xyz[:, pair_loc[p0]:pair_loc[p1]]
            yield block.reshape(len(xyz), p1-p0, -1), block.reshape(len(xyz), -1, p1-p0)

def _Et_dot_dm_cpu(mol, dm, shl_pair_idx, pair_loc, group_offsets):
    pair_loc = np.asarray(cp.asnumpy(pair_loc), dtype=np.int32)
    shl_pair_idx = np.asarray(cp.asnumpy(shl_pair_idx), dtype=np.int32)
    dm = cp.asnumpy(dm)
    dm_xyz = np.empty((len(dm), pair_loc[-1]))
    ao_loc = mol.ao_loc
    # Match the scaled s and p normalization coefficients on the GPU.
    env = _scale_sp_ctr_coeff(mol)
    libvhf_md.Et_dot_dm(
        dm_xyz.ctypes, dm.ctypes, ctypes.c_int(len(dm)), ctypes.c_int(pair_loc[-1]),
        ao_loc.ctypes, pair_loc.ctypes, shl_pair_idx.ctypes, ctypes.c_int(len(shl_pair_idx)),
        ctypes.c_int(mol.nbas), mol._bas.ctypes, env.ctypes)
    for pairs, components in _cpu_pair_blocks(dm_xyz, pair_loc, group_offsets):
        components[:] = pairs.transpose(0, 2, 1)
    return asarray(dm_xyz)

def _jengine_dot_Et_cpu(mol, dm_xyz, shl_pair_idx, pair_loc, group_offsets):
    pair_loc = np.asarray(cp.asnumpy(pair_loc), dtype=np.int32)
    shl_pair_idx = np.asarray(cp.asnumpy(shl_pair_idx), dtype=np.int32)
    dm_xyz = cp.asnumpy(dm_xyz)
    for pairs, components in _cpu_pair_blocks(dm_xyz, pair_loc, group_offsets):
        pairs[:] = components.transpose(0, 2, 1)
    ao_loc = mol.ao_loc
    dm = np.zeros((len(dm_xyz), ao_loc[-1], ao_loc[-1]))
    env = _scale_sp_ctr_coeff(mol)
    libvhf_md.jengine_dot_Et(
        dm.ctypes, dm_xyz.ctypes, ctypes.c_int(len(dm)), ctypes.c_int(pair_loc[-1]),
        ao_loc.ctypes, pair_loc.ctypes, shl_pair_idx.ctypes, ctypes.c_int(len(shl_pair_idx)),
        ctypes.c_int(mol.nbas), mol._bas.ctypes, env.ctypes)
    return transpose_sum(asarray(dm))
