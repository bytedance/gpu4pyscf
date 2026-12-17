
#include <stdio.h>
#include "gvhf-rys/vhf.cuh"
#include "gvhf-md/boys.cu"
#include "gvhf-md/md_j.cuh"

// F_m(x-h) = sum_n h^n F_{m+n}(x) / n!. With 32 intervals per unit,
// |h| <= 1/64 and truncating at n = 6 costs less than 4.7e-17 relative.
struct BoysTaylor {
    double c[4][1920];
    float tail[3][1920];
    double exp_half[1920];
    constexpr BoysTaylor(int m) : c{}, tail{}, exp_half{} {
        for (int i = 0; i < 1920; ++i) {
            double x = (i + .5) * 0.03125;
            // At x <= 60 the positive exponential series has relative tail
            // below 1.3e-20 after term 144. The Boys series converges faster.
            double e = 1., f = 1.;
            for (int k = 144; k > 0; --k) {
                e = 1. + x * e / k;
                f = 1. + x * f / (m + 6.5 + k);
            }
            e = .5 / e;
            exp_half[i] = e;
            f *= e / (m + 6.5);
            double fact = 720.; // 6!
            for (int n = 6; n > 0; --n) {
                if (n >= 4) tail[n-4][i] = f / fact;
                else c[n][i] = f / fact;
                f = (x * f + e) / (m + n - .5);
                fact /= n;
            }
            c[0][i] = f;
        }
    }
};

template<int M>
DEVICE_CONST const BoysTaylor boys_taylor(M);

template<int M>
__device__ static void boys_unrolled(double *out, double p2, double q2, double rr,
                                     double omega, double fac)
{
    // p2 and q2 are the inverse pair exponents.
    // Beyond the final midpoint, the relative upper gamma tail is below
    // 1.2e-16 through order nine. There theta^(n+1/2) F_n(theta*rr)
    // depends only on rr, so cap theta to keep every lane on the same path.
    double inv_theta = p2 + q2;
    if (omega != 0) {
        double s = rsqrt(inv_theta);
        boys_fn(out, s*s, rr, omega, fac*s, M, 0, 1);
        return;
    }
    double sqrt_theta = rsqrt(fmax(inv_theta, rr * (1./59.984375)));
    double theta = sqrt_theta * sqrt_theta;
    double t = theta * rr;
    fac *= sqrt_theta;
    int i = (int)(32*t);
    // Every midpoint is an exactly representable multiple of 1/64.
    double h = (i * 0.03125f + 0.015625f) - t;
    // Use the same small argument h to recover exp(-t)/2 for the recurrence.
    double coeff[7];
    coeff[0] = 1.;
#pragma unroll
    for (int n = 1; n <= 6; ++n) {
        coeff[n] = coeff[n-1] / n;
    }
    float eh = coeff[6];
    // |h|^4/4! < 2.5e-9. Keep the small tail in float and
    // apply all four powers of h in double precision.
    float fh = boys_taylor<M>.tail[2][i];
#pragma unroll
    for (int n = 5; n >= 4; --n) {
        fh = boys_taylor<M>.tail[n-4][i] + (float)h * fh;
        eh = (float)coeff[n] + (float)h * eh;
    }
    double f = fh;
    double e = eh;
#pragma unroll
    for (int n = 3; n >= 0; --n) {
        f = boys_taylor<M>.c[n][i] + h*f;
        e = coeff[n] + h*e;
    }
    out[M] = f;
    e *= boys_taylor<M>.exp_half[i];
#pragma unroll
    for (int n = M-1; n >= 0; --n) {
        f = fma(t, f, e) * (1. / (n + .5));
        out[n] = f;
    }
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        out[n] *= fac;
        fac *= -2. * theta;
    }
}

__host__ __device__ static constexpr int nf3(int l)
{
    return (l+1)*(l+2)*(l+3)/6;
}

// Hermite components have z varying fastest, then y, then x.
struct Component {
    int x, y, z;
};

template<int L>
struct HermiteComponents {
    Component xyz[nf3(L)];
    __host__ __device__ constexpr HermiteComponents() : xyz{} {
        int i = 0;
        for (int x = 0; x <= L; ++x) {
            for (int y = 0; y <= L-x; ++y) {
                for (int z = 0; z <= L-x-y; ++z) {
                    xyz[i++] = {x,y,z};
                }
            }
        }
    }
};

template<int L>
__device__ static constexpr int addr(int x, int y, int z)
{
    int l = L - x;
    return nf3(L) - nf3(l) + (l+1)*(l+2)/2 - (l-y+1)*(l-y+2)/2 + z;
}

template<int M>
__device__ static inline void hermite_R(double *r, double *f, double x, double y, double z)
{
    constexpr HermiteComponents<M> terms;
    r[0] = f[M];
    // Work backwards so the lower components of R^(n+1) are still live.
#pragma unroll
    for (int n = M-1; n >= 0; --n) {
#pragma unroll
        for (int i = nf3(M)-1; i > 0; --i) {
            Component a = terms.xyz[i];
            if (a.x + a.y + a.z > M-n) continue;
            // Prefer a first derivative, then a second derivative, to
            // avoid non-unit multipliers on mixed components.
            if (a.x && (!a.y || a.x <= a.y) && (!a.z || a.x <= a.z)) {
                r[i] = x * r[addr<M>(a.x-1, a.y, a.z)];
                if (a.x > 1) r[i] += (a.x-1) * r[addr<M>(a.x-2, a.y, a.z)];
            } else if (a.y && (!a.z || a.y <= a.z)) {
                r[i] = y * r[addr<M>(a.x, a.y-1, a.z)];
                if (a.y > 1) r[i] += (a.y-1) * r[addr<M>(a.x, a.y-2, a.z)];
            } else {
                r[i] = z * r[i-1];
                if (a.z > 1) r[i] += (a.z-1) * r[i-2];
            }
        }
        r[0] = f[n];
    }
}

// Index of a first, second or third derivative along the specified axes.
template<int L>
__device__ static constexpr int derivative(int i, int j=-1, int k=-1)
{
    return addr<L>((i==0)+(j==0)+(k==0), (i==1)+(j==1)+(k==1), (i==2)+(j==2)+(k==2));
}

// Restore the factorials of repeated indices for the cubic tensor.
__device__ static constexpr int cubic_factor(int i, int j, int k)
{
    return (i == j ? 2 : 1) * (1 + (i == k) + (j == k));
}

// Contract the source polynomial before forming the target derivatives.
// p points from the target to the source, so odd target orders change sign.
// Write the source as c + g.p + H:pp/2 + C:ppp/6, with symmetric H and C.
template<int SRC, int DST>
__device__ static inline void contract_polynomial(double *out, const double *d,
                                                 const double *f, double x, double y, double z)
{
    double p[3] = {x, y, z};
    double g[3], h[3][3] = {}, cp[3][3] = {}, hp[3] = {}, cpp[3] = {};
    double a = 0., b = 0., c = 0.;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        g[i] = d[derivative<SRC>(i)];
        a += p[i] * g[i];
        if (SRC >= 2) {
            double trace = 0.;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                h[i][j] = (i == j ? 2. : 1.) * d[derivative<SRC>(i,j)];
                hp[i] += h[i][j] * p[j];
                if (SRC == 3) {
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        double v = cubic_factor(i,j,k) * d[derivative<SRC>(i,j,k)];
                        cp[i][j] += v * p[k];
                        if (j == k) trace += v;
                    }
                    cpp[i] += cp[i][j] * p[j];
                }
            }
            a += .5 * h[i][i];
            b += p[i] * (hp[i] + trace);
            hp[i] += .5 * trace;
            cpp[i] *= .5;
            c += p[i] * cpp[i];
        }
    }
    b *= .5;
    c *= 1./3.;
    // T_m = d(grad) F_m. Differentiate using grad F_m = p F_(m+1).
    double t[4], w[3][3], grad[3][3];
#pragma unroll
    for (int m = 0; m <= DST; ++m) {
        t[m] = d[0] * f[m] + a * f[m+1];
        if (SRC >= 2) t[m] += b * f[m+2];
        if (SRC == 3) t[m] += c * f[m+3];
    }
    out[0] += t[0];
#pragma unroll
    for (int m = 0; m < DST; ++m) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            w[m][i] = g[i] * f[m+1];
            if (SRC >= 2) w[m][i] += hp[i] * f[m+2];
            if (SRC == 3) w[m][i] += cpp[i] * f[m+3];
            grad[m][i] = p[i] * t[m+1] + w[m][i];
            if (m == 0) out[derivative<DST>(i)] -= grad[m][i];
        }
    }
    double hess[3][3], v[3][3];
#pragma unroll
    for (int m = 0; m < DST-1; ++m) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j <= i; ++j) {
                v[i][j] = h[i][j] * f[m+2];
                if (SRC == 3) v[i][j] += cp[i][j] * f[m+3];
                double r = v[i][j] + p[i] * grad[m+1][j] + p[j] * w[m+1][i];
                hess[i][j] = i == j ? r + t[m+1] : r;
                if (m == 0) out[derivative<DST>(i,j)] += hess[i][j];
            }
        }
    }
    if (DST == 3) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j <= i; ++j) {
#pragma unroll
                for (int k = 0; k <= j; ++k) {
                    double r = p[i] * hess[j][k] + p[j] * (p[k] * w[2][i] + v[i][k])
                             + p[k] * v[i][j];
                    if (i == j) r += grad[1][k];
                    if (i == k) r += grad[1][j];
                    if (j == k) r += w[1][i];
                    if (SRC == 3) r += cubic_factor(i,j,k) * d[derivative<SRC>(i,j,k)] * f[3];
                    out[derivative<DST>(i,j,k)] -= r;
                }
            }
        }
    }
}

__host__ __device__ static constexpr int ij_reduction_width(int l)
{
    return l >= 3 ? 8 : (l ? 4 : 1);
}

// A 16-lane row reduces C independent components. Each exchange splits
// their ownership between the two halves and keeps the same addition tree.
template<int C>
__device__ static inline void reduce_row(double *out, double *values, int count, bool valid)
{
    setup_context();
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int W = N/C;
    int tx = threadIdx_x;
#pragma unroll
    for (int split = C/2; split > 0; split /= 2) {
        int offset = W * split;
        bool high = tx & offset;
#pragma unroll
        for (int i = 0; i < split; ++i) {
            double a = values[i];
            double b = values[i+split];
            double send = high ? a : b;
#ifdef USE_SYCL
            double other = sycl::permute_group_by_xor(item.get_sub_group(), send, offset);
#else
            double other = __shfl_xor_sync(~lane_mask_t(0), send, offset, N);
#endif
            values[i] = (high ? b : a) + other;
        }
    }
    double v = values[0];
    for (int offset = W/2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(~lane_mask_t(0), v, offset, W);
    }
    if (valid && tx % W == 0 && tx/W < count) {
        atomicAdd(out+tx/W, v);
    }
}

template<int LIJ, int LKL, int TILEY>
#if CUDA_VERSION >= 12040
__global__ __maxnreg__((LIJ <= 2 || (LIJ == 3 && LKL == 0)) ? 128 : 255) static
#else
__global__ static
#endif
void md_j_unrolled_kernel(RysIntEnvVars envs, JKMatrix jk, MDBoundsInfo bounds,
                          float *q_cond_ij, float *q_cond_kl)
{
    setup_context();
    constexpr int M = LIJ + LKL;
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int KL = TILEY*N;
    constexpr HermiteComponents<LIJ> ij;
    constexpr HermiteComponents<LKL> kl;
    int tx = threadIdx_x;
    int ty = threadIdx_y;
    int tid = tx + N*ty;
    int ij0 = blockIdx_x * N;
    int kl_block = blockIdx_y + gridDim_y * blockIdx_z;
    int kl0 = kl_block * KL;
    if (kl0 >= bounds.npairs_kl) return;
    bool same = LIJ == LKL && bounds.pair_ij_mapping == bounds.pair_kl_mapping;
    if (q_cond_ij[ij0] + q_cond_kl[kl0] < bounds.cutoff || (same && ij0 < kl0)) {
        return;
    }

    // Each warp evaluates the same list of kl batches. Screen before
    // staging the centers so small density updates can skip entire blocks.
    uint64_t active = 0;
#pragma unroll
    for (int off = 0; off < TILEY; off += WARP_SIZE) {
        int batch = off + tid % WARP_SIZE;
        int start = kl0 + batch*N;
        bool keep = batch < TILEY && start < bounds.npairs_kl && !(same && ij0 < start);
        if (keep) {
            keep = !(bounds.qd_ij_max[blockIdx_x] + q_cond_kl[start] < bounds.cutoff &&
                     bounds.qd_kl_max[kl_block*TILEY+batch] + q_cond_ij[ij0] < bounds.cutoff);
        }
        lane_mask_t mask = __ballot_sync(~lane_mask_t(0), keep);
        active |= (uint64_t)mask << off;
    }
    if (!active) return;

    DYNAMIC_SHARED_PTR(double, Rq);
    double *Rp = Rq + 5*KL;
    int task_ij = ij0 + tx;
    bool valid_ij = task_ij < bounds.npairs_ij;
    int ij_loc = bounds.pair_ij_loc[valid_ij ? task_ij : ij0];
    for (int i = tid; i < KL; i += N*N) {
        if (active & (uint64_t(1) << (i/N))) {
            load_pair<true>(Rq+i, KL, envs, bounds.pair_kl_mapping, kl0+i, bounds.npairs_kl);
        }
    }
    if (ty == 0) {
        load_pair<true>(Rp+tx, N, envs, bounds.pair_ij_mapping, task_ij, bounds.npairs_ij);
        Rp[tx+4*N] *= PI_FAC;
    }
    double vj_ij[nf3(LIJ)] = {};
    __syncthreads();
    for (int batch = 0; batch < TILEY && active; ++batch, active >>= 1) {
        if (!(active & 1)) continue;
        int start = kl0 + batch*N;
        int task_kl = start + ty;
        bool valid_kl = task_kl < bounds.npairs_kl;
        int kl_loc = bounds.pair_kl_loc[valid_kl ? task_kl : kl0];
        int j = batch*N + ty;
        double fac = Rp[tx+4*N] * Rq[j+4*KL];
        if (same) {
            if (task_ij == task_kl) fac *= .5;
            else if (task_ij < task_kl) fac = 0.;
        }
        double x = Rp[tx] - Rq[j];
        double y = Rp[tx+N] - Rq[j+KL];
        double z = Rp[tx+2*N] - Rq[j+2*KL];
        double f[2*(M+1)], r[nf3(M)];
        boys_unrolled<M>(f, Rp[tx+3*N], Rq[j+3*KL], x*x+y*y+z*z, jk.omega, fac);
        constexpr int C = LKL ? 4 : 1;
        double vj_kl[(nf3(LKL)+C-1)/C*C] = {};
        constexpr bool polynomial = (LIJ == 1 && LKL == 1) ||
                                    (LIJ == 2 && (LKL == 1 || LKL == 2)) ||
                                    (LIJ == 3 && (LKL == 2 || LKL == 3));
        if (polynomial && jk.omega == 0) {
            contract_polynomial<LKL, LIJ>(vj_ij, jk.dm+kl_loc, f, -x, -y, -z);
            contract_polynomial<LIJ, LKL>(vj_kl, jk.dm+ij_loc, f, x, y, z);
        } else {
            hermite_R<M>(r, f, x, y, z);
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) {
                Component a = ij.xyz[i];
#pragma unroll
                for (int k = 0; k < nf3(LKL); ++k) {
                    Component b = kl.xyz[k];
                    double s = r[addr<M>(a.x+b.x, a.y+b.y, a.z+b.z)];
                    if ((b.x + b.y + b.z) & 1) s = -s;
                    vj_kl[k] += s * jk.dm[ij_loc+i];
                    vj_ij[i] += s * jk.dm[kl_loc+k];
                }
            }
        }
#pragma unroll
        for (int k = 0; k < nf3(LKL); k += C) {
            reduce_row<C>(jk.vj+kl_loc+k, vj_kl+k, nf3(LKL)-k, valid_kl);
        }
    }

    // Transpose the ij sums through the shared cache so the same row
    // reduction can be used. XOR the coordinates to avoid bank conflicts.
    constexpr int B = ij_reduction_width(LIJ);
    bool valid = ij0+ty < bounds.npairs_ij;
    int loc = bounds.pair_ij_loc[valid ? ij0+ty : ij0];
#pragma unroll
    for (int i = 0; i < nf3(LIJ); i += B) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < B && i+j < nf3(LIJ); ++j) {
            Rq[ty*N+(tx^ty)+j*N*N] = vj_ij[i+j];
        }
        __syncthreads();
        double v[B] = {};
#pragma unroll
        for (int j = 0; j < B && i+j < nf3(LIJ); ++j) {
            v[j] = Rq[tx*N+(tx^ty)+j*N*N];
        }
        reduce_row<B>(jk.vj+loc+i, v, nf3(LIJ)-i, valid);
    }
}

template<int LIJ, int LKL, int TILEY>
static int launch_md_j(RysIntEnvVars *envs, JKMatrix *jk, MDBoundsInfo *bounds,
                       float *q_cond_ij, float *q_cond_kl, cudaStream_t stream)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int kl = TILEY*N;
    constexpr int cache = 5*(kl+N);
    constexpr int reduction = ij_reduction_width(LIJ)*N*N;
    constexpr int bytes = (cache > reduction ? cache : reduction) * sizeof(double);
    auto blocks = md_j_grid((bounds->npairs_ij + N-1)/N, (bounds->npairs_kl + kl-1)/kl);
    auto threads = make_block(N, N);
    LAUNCH_KERNEL((md_j_unrolled_kernel<LIJ, LKL, TILEY>), blocks, threads, bytes, stream,
                  *envs, *jk, *bounds, q_cond_ij, q_cond_kl);
    return 1;
}

int md_j_unrolled(RysIntEnvVars *envs, JKMatrix *jk, MDBoundsInfo *bounds,
                  float *q_cond_ij, float *q_cond_kl, double omega, cudaStream_t stream)
{
#define LAUNCH(I, K, T) case I*11+K: return launch_md_j<I, K, T>(envs, jk, bounds, q_cond_ij, q_cond_kl, stream)
    switch (bounds->lij*11 + bounds->lkl) {
    LAUNCH(0, 0, 30);
    LAUNCH(1, 0, 23);
    LAUNCH(1, 1, 10);
    LAUNCH(2, 0, 16);
    LAUNCH(2, 1, 30);
    LAUNCH(2, 2, 14);
    LAUNCH(3, 0, 46);
    LAUNCH(3, 1, 24);
    LAUNCH(3, 2, 11);
    LAUNCH(3, 3, 4);
    LAUNCH(3, 4, 1);
    LAUNCH(4, 0, 36);
    LAUNCH(4, 1, 18);
    LAUNCH(4, 2, 4);
    LAUNCH(4, 3, 4);
    LAUNCH(4, 4, 1);
    LAUNCH(5, 0, 26);
    LAUNCH(5, 1, 4);
    LAUNCH(5, 2, 1);
    LAUNCH(5, 3, 1);
    LAUNCH(5, 4, 1);
    LAUNCH(6, 0, 4);
    LAUNCH(6, 1, 1);
    LAUNCH(6, 2, 1);
    LAUNCH(6, 3, 1);
    default: return 0;
    }
#undef LAUNCH
}
