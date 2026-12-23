# Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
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

import math
import unittest
import cupy as cp
import numpy as np
import pyscf
from pyscf import dft, lib
from gpu4pyscf import __config__
from gpu4pyscf.scf import j_engine, jk
from pyscf.scf.hf import get_jk

def test_j_engine():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        basis='def2-tzvp',
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)
    dm = dm.dot(dm.T)

    vj1 = j_engine.get_j(mol, dm).get()
    ref = get_jk(mol, dm, with_k=False)[0]
    assert abs(lib.fp(vj1) - -2327.4715195591784) < 1e-9
    assert abs(vj1 - ref).max() < 1e-9

    mol.omega = 0.2
    vj1 = j_engine.get_j(mol, dm).get()
    ref = get_jk(mol, dm, hermi=1, with_k=False)[0]
    assert abs(vj1 - ref).max() < 1e-9
    assert abs(lib.fp(vj1) -  1163.932604635460) < 5e-10

    mol.omega = -0.2
    vj1 = j_engine.get_j(mol, dm).get()
    ref = get_jk(mol, dm, hermi=1, with_k=False)[0]
    assert abs(vj1 - ref).max() < 5e-9
    assert abs(lib.fp(vj1) - -3491.404124194866) < 1e-9

def test_j_screen_density():
    # The overlap of these normalized s functions is smaller than the
    # original pair cutoff. A large off-diagonal density makes it significant.
    r = 8.125
    mol = pyscf.M(atom=[('He', (0, 0, 0)), ('He', (0, 0, r))], unit='Bohr',
                  basis=[[0, [1., 1.]]], verbose=0)
    opt = j_engine._VHFOpt(mol, direct_scf_tol=1e-14).build()
    eri = math.exp(-r*r/2) * math.erf(r/2) / (r/2)
    for d in (0., 256., -1e-6, -256.):
        dm = cp.array([[0., d], [d, 0.]])
        vj = j_engine.get_j(mol, dm, vhfopt=opt)
        assert abs(vj[0, 0] - 2*d*eri) < 1e-13

def test_j_mixed_precision():
    # This small density is eligible for FP32 at the selected tolerance.
    mol = pyscf.M(atom='He 0 0 0', basis=[[0, [1., 1.]]], verbose=0)
    mf = mol.RHF().to_gpu()
    mf.direct_scf_tol = 1e-12
    dm = cp.array([[1.9e-6]])
    ref = 2 * dm / math.sqrt(math.pi)
    with lib.temporary_env(__config__, mixed_precision=False):
        mixed = mf.get_j(mol, dm, mixed_precision=True)
        full = mf.get_j(mol, dm)
    # Reuse the same optimizer after changing the global default.
    with lib.temporary_env(__config__, mixed_precision=True):
        cp.testing.assert_array_equal(mf.get_j(mol, dm, mixed_precision=False), full)
        cp.testing.assert_array_equal(mf.get_j(mol, dm), mixed)
        batch = cp.stack((dm, -dm))
        cp.testing.assert_array_equal(mf.get_j(mol, batch), cp.stack((mixed, -mixed)))
        cp.testing.assert_array_equal(mf.get_j(mol, batch, mixed_precision=False),
                                      cp.stack((full, -full)))
    assert abs(full - ref).max() < 1e-19
    assert abs(mixed - full).max() < 1e-11

def test_j_optimizer_reset():
    mol = pyscf.M(atom='He 0 0 0', basis='def2-svp', verbose=0)
    opt = j_engine._VHFOpt(mol, direct_scf_tol=1e-14)

    def check(mol):
        a = np.random.default_rng(42).uniform(-.1, .1, (mol.nao, mol.nao))
        dm = cp.asarray(a + a.T)
        vj = j_engine.get_j(mol, dm, vhfopt=opt, mixed_precision=True)
        ref = j_engine.get_j(mol, cp.stack((dm, -dm)), vhfopt=opt, mixed_precision=False)
        assert abs(vj - ref[0]).max() < 1e-11

    check(mol)
    mol = pyscf.M(atom='O 0 0 0; He 0 1.5 0', basis='cc-pvtz', verbose=0)
    opt.reset(mol)
    check(mol)


def test_j_long_range():
    # A uniformly occupied spherical f shell gives a Coulomb potential
    # of charge/r at this separation, up to an exponentially small tail.
    r = 350.
    mol = pyscf.M(atom=[('He', (0, 0, 0)), ('He', (0, 0, r))], unit='Bohr',
                  basis=[[0, [1., 1.]], [3, [1., 1.]]], verbose=0)
    opt = j_engine._VHFOpt(mol, direct_scf_tol=1e-12).build()
    assert opt._fp32_norm is not None
    dm = cp.zeros((mol.nao, mol.nao))
    for charge in (2., 1e-5):
        dm[-7:, -7:] = cp.eye(7) * (charge / 7)
        vj = j_engine.get_j(mol, dm, vhfopt=opt, mixed_precision=True)
        assert abs(vj[0, 0] - charge/r) < opt.j_tol

def test_j_screen_sum():
    # Each contribution is tiny, but their sum is larger than the J tolerance.
    mol = pyscf.M(atom='He 0 0 0', basis=[[0, [1., 1.]]] * 8, verbose=0)
    opt = j_engine._VHFOpt(mol, direct_scf_tol=1e-14).build()
    assert opt.j_tol == 1e-13
    for d in (1.9e-6, 5e-15, -5e-15):
        dm = cp.full((mol.nao, mol.nao), d)
        ref = 2 * dm.sum() / np.sqrt(np.pi)
        assert abs(j_engine.get_j(mol, dm, vhfopt=opt) - ref).max() < 1e-13

def test_j_boys_interpolation():
    # Two normalized s densities at a Boys table interval boundary, where
    # rounding the cubic coefficient to FP32 gives an error above 1e-13.
    alpha, r = 512., 1./64
    mol = pyscf.M(atom=[('He', (0, 0, 0)), ('He', (0, 0, r))], unit='Bohr',
                  basis=[[0, [alpha, 1.]]], verbose=0)
    opt = j_engine._VHFOpt(mol, direct_scf_tol=1e-14).build()
    vj = j_engine.get_j(mol, cp.diag(cp.array([0., 2.])), vhfopt=opt)
    ref = 2 * math.erf(math.sqrt(alpha) * r) / r
    assert abs(vj[0, 0] - ref) < 1e-13

def test_scf_get_j_omega():
    mol = pyscf.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    mf = mol.RHF().to_gpu()
    dm = np.eye(mol.nao)
    for omega in (.3, -.3, .3):
        ref = get_jk(mol, dm, with_k=False, omega=omega)[0]
        vj = mf.get_j(mol, dm, omega=omega)
        assert mol.omega == 0
        assert isinstance(vj, np.ndarray)
        assert abs(vj - ref).max() < 1e-9

    mol.omega = .4
    dm_gpu = cp.asarray(dm)
    for omega in (None, 0.):
        ref = get_jk(mol, dm, with_k=False, omega=omega)[0]
        vj = mf.get_j(mol, dm_gpu, omega=omega)
        assert mol.omega == .4
        assert isinstance(vj, cp.ndarray)
        assert abs(vj.get() - ref).max() < 1e-9

def test_j_engine_one_density_tail():
    """Exercise the one-DM (fd|ps) tail with 2 pairs and 8 ij threads.

    Inactive ij lanes must participate in block-wide reductions without reading
    past the corresponding pair-location entries.
    """
    mol = pyscf.M(
        atom='''
        O  0.000000  0.000000  0.000000
        H  0.758602  0.000000  0.504284
        H  0.758602  0.000000 -0.504284
        ''',
        basis='def2-tzvp',
        charge=1,
        spin=1,
        verbose=0,
    )
    spin_dm = dft.UKS(mol).get_init_guess()
    dm = spin_dm[0] + spin_dm[1]

    # Give pair_loc a distinct CUDA allocation boundary so a memory checker can
    # detect tail reads that spare capacity in CuPy's memory pool may hide.
    with cp.cuda.using_allocator(None):
        vj = j_engine.get_j(mol, dm).get()
    ref = get_jk(mol, dm, with_k=False)[0]
    assert abs(vj - ref).max() < 1e-9

def test_j_engine_8fold_symmetry():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        basis='def2-tzvp',
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)
    dm = dm.dot(dm.T)

    old_scheme = j_engine._md_j_engine_quartets_scheme
    # break alignment between tilex and tiley to test 8-fold symmetry.
    def custom_scheme(*args, **kwargs):
        out = list(old_scheme(*args, **kwargs))
        out[0] = out[0] // 2
        out[2] = out[2] * 2
        out[3] = max(out[3] // 15 * 3 + 1, 5)
        out[4] = max(out[3] - 3, 2)
        return tuple(out)

    try:
        j_engine._md_j_engine_quartets_scheme = custom_scheme
        vj = j_engine.get_j(mol, dm)
    finally:
        j_engine._md_j_engine_quartets_scheme = old_scheme
    vj1 = vj.get()
    ref = get_jk(mol, dm, with_k=False)[0]
    assert abs(lib.fp(vj1) - -2327.4715195591784) < 1e-9
    assert abs(vj1 - ref).max() < 1e-9

def test_j_engine_multiple_dms():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        basis='def2-tzvp',
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    for n in range(2, 10):
        dm = np.random.rand(n, nao, nao)
        dm = dm + dm.transpose(0, 2, 1)
        vj = j_engine.get_j(mol, dm)
        vj1 = vj.get()
        ref = get_jk(mol, dm, with_k=False)[0]
        assert abs(vj1 - ref).max() < 1e-9

    mol.omega = 0.2
    dm = np.random.rand(2, nao, nao)
    dm = dm + dm.transpose(0, 2, 1)
    vj = j_engine.get_j(mol, dm)
    vj1 = vj.get()
    ref = get_jk(mol, dm, with_k=False)[0]
    assert abs(vj1 - ref).max() < 1e-9

    mol.omega = -0.2
    dm = np.random.rand(2, nao, nao)
    dm = dm + dm.transpose(0, 2, 1)
    vj = j_engine.get_j(mol, dm)
    vj1 = vj.get()
    ref = get_jk(mol, dm, with_k=False)[0]
    assert abs(vj1 - ref).max() < 1e-9

def test_j_engine_integral_screen():
    basis = ([[0,[2**x,1]] for x in range(-1, 5)] +
             [[1,[2**x,1]] for x in range(-1, 2)] +
             [[3,[2**x,1]] for x in range(-1, 1)]
            )
    mol = pyscf.M(
        atom = '''
O  -9.2037 -0.1259  6.4262 
H -11.7768  0.2184  7.9561 
H -11.7819 -1.0073  7.9636
H -11.2190 -0.1224  5.3389
N  -9.2130 -0.1182  8.6103 
C  -7.7662 -0.1219  8.6103 
C  -7.2447 -0.1180 10.0438 
O  -7.9744 -0.1125 11.0321 
H  -7.4164 -1.0206  8.0911 
H  -7.4110  0.2317  8.0835  
H  -9.6852 -0.1162  9.5099 
N  -5.9251 -0.1205 10.2766 
C  -5.4305 -0.1166 11.6362 
C  -3.9051 -0.1205 11.6362 
O  -3.2258 -0.1262 10.6126 
H  -5.7987  0.2177 12.1423  
H  -5.8042 -1.0067 12.1503 
        ''',
        basis=basis,
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)*.1 - .05
    dm = dm.dot(dm.T)
    ref = jk.get_jk(mol, dm)[0].get()

    vj = j_engine.get_j(mol, dm)
    vj1 = vj.get()
    assert abs(vj1 - ref).max() < 1e-9

def test_sparse_dm():
    basis = ([[0,[2**x,1]] for x in range(-1, 5)] +
             [[1,[2**x,1]] for x in range(-1, 3)] +
             [[3,[2**x,1]] for x in range(-1, 3)]
            )
    mol = pyscf.M(
        atom = '''
O  -9.2037 -0.1259  6.4262
H -11.7768  0.2184  7.9561
H -11.7819 -1.0073  7.9636
H -11.2190 -0.1224  5.3389
N  -9.2130 -0.1182  8.6103
C  -7.7662 -0.1219  8.6103
C  -7.2447 -0.1180 10.0438
O  -7.9744 -0.1125 11.0321
H  -7.4164 -1.0206  8.0911
H  -7.4110  0.2317  8.0835
H  -9.6852 -0.1162  9.5099
N  -5.9251 -0.1205 10.2766
C  -5.4305 -0.1166 11.6362
C  -3.9051 -0.1205 11.6362
O  -3.2258 -0.1262 10.6126
H  -5.7987  0.2177 12.1423
H  -5.8042 -1.0067 12.1503
        ''',
        basis=basis,
        unit='B',)

    dm = np.eye(mol.nao)
    ref = jk.get_jk(mol, dm)[0].get()

    vj1 = j_engine.get_j(mol, dm).get()
    assert abs(vj1 - ref).max() < 1e-9

    dm = np.array([dm, dm])
    vj1 = j_engine.get_j(mol, dm).get()
    assert abs(vj1 - ref).max() < 1e-9

    mol.cart = True
    mol.build(0, 0)
    dm = np.eye(mol.nao)
    ref = jk.get_jk(mol, dm)[0].get()

    vj1 = j_engine.get_j(mol, dm).get()
    assert abs(vj1 - ref).max() < 1e-9

def test_general_contraction():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        ''',
        basis=('ccpvdz', [[3, [2., 1., .5], [1., .5, 1.]]]),
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)
    dm = dm.dot(dm.T)

    vj = j_engine.get_j(mol, dm)
    ref = jk.get_jk(mol, dm)[0]
    assert abs(vj - ref).max() < 1e-9

def test_irregular_angular_momemtum():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        ''',
        basis=[[0, [2., 1., .5], [1., .5, 1.]], [3, [.5, 1]], [5, [.5, 1]]],
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)
    dm = dm.dot(dm.T)

    vj = j_engine.get_j(mol, dm)
    ref = jk.get_jk(mol, dm)[0]
    assert abs(vj - ref).max() < 1e-9

    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        ''',
        basis=[[1, [2., 1., .5], [1., .5, 1.]]],
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)
    dm = dm.dot(dm.T)

    vj = j_engine.get_j(mol, dm)
    ref = jk.get_jk(mol, dm)[0]
    assert abs(vj - ref).max() < 1e-9
