# Optimizations for multigrid v3

## Plane and line clipping

The matrix kernels convert the cached bounds to inclusive grid indices with
`ceil(lower * mesh)` and `floor(upper * mesh)`. The box still contains points
outside the sphere, especially near its corners.

For each fixed `b`, [`clip_mid_axis_range`](../../gpu4pyscf/lib/multigrid/multigrid_v3/utils.cuh)
restricts `c` to lines that intersect the sphere. The cross section shrinks
as the plane moves away from $P$. For each surviving `(b, c)`, the kernel
clips the inner `a` loop to the segment inside the sphere.
