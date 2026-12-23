# Optimizations for multigrid v3

## Plane and line clipping

The matrix kernels convert the cached bounds to inclusive grid indices with
`ceil(lower * mesh)` and `floor(upper * mesh)`. The box still contains points
outside the sphere, especially near its corners.

For each fixed `b`, [`clip_mid_axis_range`](../../gpu4pyscf/lib/multigrid/multigrid_v3/utils.cuh)
restricts `c` to lines that intersect the sphere. The cross section shrinks
as the plane moves away from $P$. For each surviving `(b, c)`, the kernel
clips the inner `a` loop to the segment inside the sphere.

## Density-matrix screening and lazy tile flushes

[`mg_compute_dm_shl_l1`](../../gpu4pyscf/lib/multigrid/multigrid_v3/drivers.cu)
precomputes the $L_1$ norm of each `(bvk_cell, ish, jsh)` density-matrix block
in `float32`. In [`eval_density_v2.cu`](../../gpu4pyscf/lib/multigrid/multigrid_v3/eval_density_v2.cu),
[`eval_tau_v2.cu`](../../gpu4pyscf/lib/multigrid/multigrid_v3/eval_tau_v2.cu),
[`eval_lda_strain_grad.cu`](../../gpu4pyscf/lib/multigrid/multigrid_v3/eval_lda_strain_grad.cu),
and [`eval_mgga_strain_grad.cu`](../../gpu4pyscf/lib/multigrid/multigrid_v3/eval_mgga_strain_grad.cu),
zero blocks exit immediately and non-zero blocks shrink `e_cutoff` (clamped to
the static basis cutoff) with angular-momentum and derivative cushions; gradient
kernels also tighten `[a_start..c_stop]` via
[`tighten_pair_abc_bounds`](../../gpu4pyscf/lib/multigrid/multigrid_v3/utils.cuh).

The density and tau kernels defer zeroing `rho_cache` / `tau_cache` until a
pair batch survives on the current `c` slab, skip the flush loop for untouched
slabs, and guard each global `atomicAdd` on non-zero entries.
