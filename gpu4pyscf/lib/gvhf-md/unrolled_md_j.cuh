#pragma once
#include <stdio.h>
#include <type_traits>
#include "gvhf-rys/vhf.cuh"
#include "gvhf-md/boys.cu"
#include "gvhf-md/md_j.cuh"

// Last Boys grid midpoint below T = 60 (grid spacing 1/32). For orders
// through nine the relative upper gamma tail here is below 1.2e-16.
// Beyond this point theta^(n+1/2) F_n(theta*rr) depends only on rr
// to this accuracy. Capping theta avoids a separate asymptotic branch.
constexpr double MD_J_BOYS_T_CAP = 60. - 1./64.;
constexpr double MD_PI_32 = 5.56832799683170784528;           // pi^(3/2)
constexpr double MD_TWO_OVER_SQRT_PI = 1.12837916709551257390; // 2 / sqrt(pi)

/**
 * Generate Coulomb recurrence seeds after moving the pair weights into the density loads and J
 * stores.
 *
 * @param[in]  tables   Boys interpolation tables indexed by total order.
 * @param[out] out      Orders 0..M with 2/sqrt(pi) and sym_fac included.
 * @param[in]  p2       Reciprocal ij exponent sum.
 * @param[in]  q2       Reciprocal kl exponent sum.
 * @param[in]  rr       Squared distance between Gaussian product centers.
 * @param[in]  sym_fac  Quartet weight including symmetry and lane validity.
 */
template<int M>
__device__ __forceinline__ static void boys_unrolled_wscaled(
    const BoysTaylor *tables, double (&out)[M + 1], double p2, double q2, double rr, double sym_fac)
{
    static_assert(M >= 0 && M < 10, "boys_unrolled_wscaled supports M < 10");
    double inv_theta = p2 + q2;
    constexpr double T_ASYMP_F64[10] = {
        34.0, 38.0, 41.5, 44.5, 47.5, 50.0, 52.5, 55.0, 57.5, 59.5
    };
    if (__all_sync(~lane_mask_t(0), rr > T_ASYMP_F64[M] * inv_theta)) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
        double inv_r;
        asm("rsqrt.approx.ftz.f64 %0, %1;" : "=d"(inv_r) : "d"(rr));
        double err_r = fma(-rr, inv_r * inv_r, 1.0);
        inv_r = fma(inv_r, err_r * fma(0.375, err_r, 0.5), inv_r);
#else
        double inv_r = rsqrt(rr);
#endif
        double inv_rr = inv_r * inv_r;
        double val = sym_fac * inv_r;
        out[0] = val;
#pragma unroll
        for (int n = 1; n <= M; ++n) {
            val *= -(double)(2 * n - 1) * inv_rr;
            out[n] = val;
        }
        return;
    }
    double arg_inv = fmax(inv_theta, rr * (1.0 / MD_J_BOYS_T_CAP));
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
    double sqrt_theta;
    asm("rsqrt.approx.ftz.f64 %0, %1;" : "=d"(sqrt_theta) : "d"(arg_inv));
    double err_r = fma(-arg_inv, sqrt_theta * sqrt_theta, 1.0);
    sqrt_theta = fma(sqrt_theta, err_r * fma(0.375, err_r, 0.5), sqrt_theta);
#else
    double sqrt_theta = rsqrt(arg_inv);
#endif
    double theta = sqrt_theta * sqrt_theta;
    double t = theta * rr;
    {
        const BoysTaylor &table = tables[M];
        int bi = (int)(32.0 * t);
        double h = (bi * 0.03125f + 0.015625f) - t;
        constexpr double coeff[7] = {
            1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0
        };
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
        float4 tail4 = __ldg(reinterpret_cast<const float4 *>(&table.tail[bi]));
        float fh = tail4.y + (float)h * (tail4.z + (float)h * tail4.w);
        float eh = (float)coeff[4] + (float)h * ((float)coeff[5] + (float)h * (float)coeff[6]);
        double fv = fh;
        double ev = eh;
#pragma unroll
        for (int n = 3; n >= 0; --n) {
            fv = __ldg(&table.c[n][bi]) + h * fv;
            ev = coeff[n] + h * ev;
        }
        ev *= __ldg(&table.exp_half[bi]);
#else
        auto tail = table.tail[bi];
        float fh = tail.c[1] + (float)h * (tail.c[2] + (float)h * tail.c[3]);
        float eh = (float)coeff[4] + (float)h * ((float)coeff[5] + (float)h * (float)coeff[6]);
        double fv = fh;
        double ev = eh;
#pragma unroll
        for (int n = 3; n >= 0; --n) {
            fv = table.c[n][bi] + h * fv;
            ev = coeff[n] + h * ev;
        }
        ev *= table.exp_half[bi];
#endif
        out[M] = fv;
#pragma unroll
        for (int n = M - 1; n >= 0; --n) {
            fv = fma(t, fv, ev) * (1.0 / (n + 0.5));
            out[n] = fv;
        }
    }
    double fac = (sym_fac * MD_TWO_OVER_SQRT_PI) * sqrt_theta;
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        out[n] *= fac;
        fac *= -2.0 * theta;
    }
}

/**
 * Generate prefactor-weighted Coulomb seeds for the direct FP64 contraction.
 *
 * @param[in]  tables  Boys interpolation tables indexed by total order.
 * @param[out] out     Orders 0..M including sqrt(theta) and powers of -2*theta.
 * @param[in]  p2      Reciprocal ij exponent sum.
 * @param[in]  q2      Reciprocal kl exponent sum.
 * @param[in]  rr      Squared distance between Gaussian product centers.
 * @param[in]  fac     Multiplicative prefactor for the radial sequence.
 */
template<int M>
__device__ static void boys_unrolled(const BoysTaylor *tables, double *out, double p2, double q2, double rr,
                                     double fac)
{
    // p2 and q2 are the inverse pair exponents.
    double inv_theta = p2 + q2;
    // Warp-uniform asymptotic far-field fast-path: when all 32 lanes satisfy
    // t = rr / (p2 + q2) > T_ASYMP_F64[M], the upper gamma tail is < 1e-16 and
    // F_n(t) * (-2*theta)^n * sqrt(theta) * fac reduces to (sqrt(pi)/2) * fac / R
    // scaled by -(2n-1)/R^2 with zero Boys table lookups or Horner evaluations.
    constexpr double T_ASYMP_F64[13] = {
        36.0, 40.0, 43.0, 46.0, 49.0, 51.0, 54.0, 56.0, 58.0, 60.0, 62.0, 64.0, 66.0
    };
    if (__all_sync(~lane_mask_t(0), rr > T_ASYMP_F64[M] * inv_theta)) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
        double inv_r;
        asm("rsqrt.approx.ftz.f64 %0, %1;" : "=d"(inv_r) : "d"(rr));
        double err_r = fma(-rr, inv_r * inv_r, 1.0);
        inv_r = fma(inv_r, err_r * fma(0.375, err_r, 0.5), inv_r);
#else
        double inv_r = rsqrt(rr);
#endif
        double inv_rr = inv_r * inv_r;
        double val = fac * 0.88622692545275801365 * inv_r;
        out[0] = val;
#pragma unroll
        for (int n = 1; n <= M; ++n) {
            val *= -(double)(2*n - 1) * inv_rr;
            out[n] = val;
        }
        return;
    }
    constexpr double t_cap = (M <= 9 ? 60.0 : double(44 + 2 * M)) - 1.0 / 64.0;
    double arg_inv = fmax(inv_theta, rr * (1.0 / t_cap));
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(USE_SYCL)
    double sqrt_theta;
    asm("rsqrt.approx.ftz.f64 %0, %1;" : "=d"(sqrt_theta) : "d"(arg_inv));
    double err_r = fma(-arg_inv, sqrt_theta * sqrt_theta, 1.0);
    sqrt_theta = fma(sqrt_theta, err_r * fma(0.375, err_r, 0.5), sqrt_theta);
#else
    double sqrt_theta = rsqrt(arg_inv);
#endif
    double theta = sqrt_theta * sqrt_theta;
    double t = theta * rr;
    fac *= sqrt_theta;
    boys_taylor(tables[M], out, t, M, 1);
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        out[n] *= fac;
        fac *= -2. * theta;
    }
}

/**
 * Count all three-dimensional Hermite components through order l.
 *
 * @param[in] l  Maximum total degree.
 * @return The tetrahedral count (l+1)(l+2)(l+3)/6.
 */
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
    /** Build the inverse of addr<L> at compile time, with z varying fastest. */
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

/**
 * Index the ordering used by HermiteComponents<L>, with z varying fastest.
 *
 * @param[in] x  Derivative order along x.
 * @param[in] y  Derivative order along y.
 * @param[in] z  Derivative order along z.
 * @return Zero-based component index for x+y+z <= L.
 */
template<int L>
__device__ static constexpr int addr(int x, int y, int z)
{
    int l = L - x;
    return nf3(L) - nf3(l) + (l+1)*(l+2)/2 - (l-y+1)*(l-y+2)/2 + z;
}

/**
 * Build the Hermite tensor in place from radial seeds. Traverse components backwards so a
 * recurrence level can reuse its input storage.
 *
 * @param[out] r  [nf3(M)] Hermite integrals in addr<M> order.
 * @param[in]  f  [M+1] Radial seeds including exponent powers.
 * @param[in]  x  x component of Pij - Pkl.
 * @param[in]  y  y component of Pij - Pkl.
 * @param[in]  z  z component of Pij - Pkl.
 */
template<int M, typename T>
__device__ static inline void hermite_R(T *r, const T *f, T x, T y, T z)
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

/**
 * Map a list of derivative axes to the packed Hermite component.
 *
 * @param[in] i  First axis (0, 1, 2 for x, y, z).
 * @param[in] j  Second axis, or -1 to omit.
 * @param[in] k  Third axis, or -1 to omit.
 * @param[in] l  Fourth axis, or -1 to omit.
 * @return Index in the order-L tensor. Repeated axes increase that derivative order.
 */
template<int L>
__device__ static constexpr int derivative(int i, int j=-1, int k=-1, int l=-1)
{
    return addr<L>((i==0)+(j==0)+(k==0)+(l==0),
                   (i==1)+(j==1)+(k==1)+(l==1),
                   (i==2)+(j==2)+(k==2)+(l==2));
}

/**
 * Restore the factorial multiplicity of a monomial when taking tensor derivatives.
 *
 * The factors for xyz, xxy and xxx are 1, 2 and 6. For xxyz, xxyy, xxxy and xxxx they are 2, 4, 6
 * and 24.
 *
 * @param[in] i  First axis (0, 1, 2 for x, y, z).
 * @param[in] j  Second Cartesian axis.
 * @param[in] k  Third Cartesian axis.
 * @return Product of factorials of the axis repetition counts.
 */
__device__ static constexpr int cubic_factor(int i, int j, int k)
{
    return (i == j ? 2 : 1) * (1 + (i == k) + (j == k));
}

/**
 * Restore the factorial multiplicity of a monomial when taking tensor derivatives.
 *
 * The factors for xyz, xxy and xxx are 1, 2 and 6. For xxyz, xxyy, xxxy and xxxx they are 2, 4, 6
 * and 24.
 *
 * @param[in] i  First axis (0, 1, 2 for x, y, z).
 * @param[in] j  Second Cartesian axis.
 * @param[in] k  Third Cartesian axis.
 * @param[in] l  Fourth Cartesian axis.
 * @return Product of factorials of the axis repetition counts.
 */
__device__ static constexpr int quartic_factor(int i, int j, int k, int l)
{
    return cubic_factor(i,j,k) * (1 + (i == l) + (j == l) + (k == l));
}

/**
 * Cache the contraction over two equal tensor indices for reuse across partner pairs.
 *
 * @param[out] out               Three trace components, one per Cartesian axis.
 * @param[in]  d                 Cubic Hermite density for one pair.
 * @param[in]  stride            Output component spacing in elements.
 * @param[in]  component_stride  Input spacing between Hermite components.
 */
__device__ static inline void cubic_trace(double *out, const double *d, int stride, int component_stride)
{
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        double a = 0.;
#pragma unroll
        for (int j = 0; j < 3; ++j)
            a += cubic_factor(i,j,j) * d[derivative<3>(i,j,j)*component_stride];
        out[i*stride] = a;
    }
}

/**
 * Supply the factor used to recover cubic terms from derivatives.
 * @return One third in the contraction arithmetic type.
 */
template<class T>
__device__ static inline T third_factor() { return T(1./3.); }

/**
 * Contract the source polynomial before differentiating at the target. The displacement points
 * from target to source, so reversing the contraction reverses its sign.
 *
 * p points from the target to the source, so odd target orders change sign. For the quartic tensor
 * Q the trace terms multiply F_2 and F_3. Project Q on p one index at a time, reusing each partial
 * derivative for the next lower degree (Euler's identity for homogeneous terms).
 *
 * @param[in,out] out     Target Hermite accumulators.
 * @param[in]     d       Source density in Hermite component order.
 * @param[in]     f       Scaled radial seeds through SRC + DST.
 * @param[in]     x       Source minus target x coordinate.
 * @param[in]     y       Source minus target y coordinate.
 * @param[in]     z       Source minus target z coordinate.
 * @param[in]     pre     Optional precomputed cubic trace of the source.
 * @param[in]     stride  Spacing between trace components in pre.
 */
template<int SRC, int DST, class T, bool SPH_DST = false, bool SPH_SRC = false>
__device__ static inline void contract_polynomial(T *out, const T *d,
                                                 const T *f, T x, T y, T z,
                                                 const T *pre=nullptr, int stride=0)
{
    T p[3] = {x, y, z};
    T g[3] = {}, h[3][3] = {}, cp[3][3] = {}, hp[3] = {}, cpp[3] = {};
    T qp[SRC == 4 ? 3 : 1][3][3] = {}, qpp[3][3] = {}, qppp[3] = {};
    T a = {}, b = {}, c = {}, q = {};
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        if constexpr (!SPH_SRC) {
            g[i] = d[derivative<SRC>(i)];
            a += p[i] * g[i];
        }
        if constexpr (SRC >= 2) {
            T trace = {}, qtrace_p = {};
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if constexpr (!SPH_SRC) {
                    h[i][j] = (i == j ? 2 : 1) * d[derivative<SRC>(i,j)];
                    hp[i] += h[i][j] * p[j];
                }
                if constexpr (SRC >= 3) {
                    T qtrace = {};
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        if constexpr (!SPH_SRC || SRC == 3) {
                            T v = cubic_factor(i,j,k) * d[derivative<SRC>(i,j,k)];
                            cp[i][j] += v * p[k];
                            if constexpr (!SPH_SRC) {
                                if ((SRC != 3 || !pre) && j == k) trace += v;
                            }
                        }
                        if constexpr (SRC == 4) {
#pragma unroll
                            for (int l = 0; l < 3; ++l) {
                                T u = quartic_factor(i,j,k,l) * d[derivative<SRC>(i,j,k,l)];
                                qp[i][j][k] += u * p[l];
                                if constexpr (!SPH_SRC) {
                                    if (k == l) qtrace += u;
                                }
                            }
                            qpp[i][j] += qp[i][j][k] * p[k];
                        }
                    }
                    if constexpr (!SPH_SRC || SRC == 3) cpp[i] += cp[i][j] * p[j];
                    if constexpr (SRC == 4) {
                        qpp[i][j] *= .5f;
                        qppp[i] += qpp[i][j] * p[j];
                        if constexpr (!SPH_SRC) {
                            cp[i][j] += .5f * qtrace;
                            qtrace_p += p[j] * qtrace;
                            if (i == j) b += .25f * qtrace;
                        }
                    }
                }
            }
            if constexpr (!SPH_SRC) {
                if (SRC == 3 && pre) trace = pre[i*stride];
                a += .5f * h[i][i];
                b += p[i] * (hp[i] + trace);
                hp[i] += .5f * trace;
            }
            if constexpr (!SPH_SRC || SRC == 3) cpp[i] *= .5f;
            if constexpr (SRC == 4) {
                if constexpr (!SPH_SRC) {
                    c += p[i] * (cpp[i] + .75f * qtrace_p);
                    cpp[i] += .5f * qtrace_p;
                }
                qppp[i] *= third_factor<T>();
                q += p[i] * qppp[i];
            } else {
                c += p[i] * cpp[i];
            }
        }
    }
    if constexpr (!SPH_SRC) b *= .5f;
    if constexpr (!SPH_SRC || SRC == 3) c *= third_factor<T>();
    if constexpr (SRC == 4) q *= .25f;
    // T_m = d(grad) F_m. Differentiate using grad F_m = p F_(m+1).
    T t[5], w[4][3], grad[4][3];
    constexpr int m_t0 = SPH_DST ? DST : 0;
#pragma unroll
    for (int m = m_t0; m <= DST; ++m) {
        if constexpr (SPH_SRC) {
            t[m] = (SRC == 3) ? c * f[m+3] : q * f[m+4];
        } else {
            t[m] = d[0] * f[m] + a * f[m+1];
            if constexpr (SRC >= 2) t[m] += b * f[m+2];
            if constexpr (SRC >= 3) t[m] += c * f[m+3];
            if constexpr (SRC == 4) t[m] += q * f[m+4];
        }
    }
    if constexpr (!SPH_DST) out[0] += t[0];
    constexpr int m_w0 = SPH_DST ? DST - 1 : 0;
#pragma unroll
    for (int m = m_w0; m < DST; ++m) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            if constexpr (SPH_SRC) {
                w[m][i] = (SRC == 3) ? cpp[i] * f[m+3] : qppp[i] * f[m+4];
            } else {
                w[m][i] = g[i] * f[m+1];
                if constexpr (SRC >= 2) w[m][i] += hp[i] * f[m+2];
                if constexpr (SRC >= 3) w[m][i] += cpp[i] * f[m+3];
                if constexpr (SRC == 4) w[m][i] += qppp[i] * f[m+4];
            }
            grad[m][i] = p[i] * t[m+1] + w[m][i];
            if constexpr (!SPH_DST) {
                if (m == 0) out[derivative<DST>(i)] -= grad[m][i];
            }
        }
    }
    T hess[3][3][3], v[3][3][3];
    constexpr int m_v0 = SPH_DST ? (DST >= 2 ? DST - 2 : 0) : 0;
#pragma unroll
    for (int m = m_v0; m < DST-1; ++m) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j <= i; ++j) {
                if constexpr (SPH_SRC) {
                    v[m][i][j] = (SRC == 3) ? cp[i][j] * f[m+3] : qpp[i][j] * f[m+4];
                } else {
                    v[m][i][j] = h[i][j] * f[m+2];
                    if constexpr (SRC >= 3) v[m][i][j] += cp[i][j] * f[m+3];
                    if constexpr (SRC == 4) v[m][i][j] += qpp[i][j] * f[m+4];
                }
                T r = v[m][i][j] + p[i] * grad[m+1][j] + p[j] * w[m+1][i];
                hess[m][i][j] = (!SPH_DST && i == j) ? r + t[m+1] : r;
                if constexpr (!SPH_DST || DST == 2) {
                    if (m == 0) out[derivative<DST>(i,j)] += hess[m][i][j];
                }
            }
        }
    }
    T third[3][3][3], dw[3][3][3], u[3][3][3];
    constexpr int m_30 = SPH_DST ? (DST >= 3 ? DST - 3 : 0) : 0;
#pragma unroll
    for (int m = m_30; m < DST-2; ++m) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j <= i; ++j) {
#pragma unroll
                for (int k = 0; k <= j; ++k) {
                    T g3 = {};
                    if constexpr (SPH_SRC) {
                        g3 = (SRC == 3) ? cubic_factor(i,j,k) * d[derivative<3>(i,j,k)] * f[m+3]
                                        : qp[i][j][k] * f[m+4];
                    } else {
                        if constexpr (SRC >= 3) g3 = cubic_factor(i,j,k) * d[derivative<SRC>(i,j,k)] * f[m+3];
                        if constexpr (SRC == 4) g3 += qp[i][j][k] * f[m+4];
                    }
                    T h3 = p[j] * (p[k] * w[m+2][i] + v[m+1][i][k]) + p[k] * v[m+1][i][j];
                    if constexpr (!SPH_DST) {
                        if (j == k) h3 += w[m+1][i];
                    }
                    T r = p[i] * hess[m+1][j][k] + h3;
                    if constexpr (!SPH_DST) {
                        if (i == j) r += grad[m+1][k];
                        if (i == k) r += grad[m+1][j];
                    }
                    if (m == 0) {
                        if constexpr (!SPH_DST || DST == 3) out[derivative<DST>(i,j,k)] -= r + g3;
                    } else {
                        u[i][j][k] = g3;
                        dw[i][j][k] = h3 + g3;
                        third[i][j][k] = r + g3;
                    }
                }
            }
        }
    }
    if constexpr (DST == 4) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
#pragma unroll
            for (int j = 0; j <= i; ++j) {
#pragma unroll
                for (int k = 0; k <= j; ++k) {
#pragma unroll
                    for (int l = 0; l <= k; ++l) {
                        T r = p[i] * third[j][k][l] + p[j] * dw[i][k][l]
                                 + p[k] * (p[l] * v[2][i][j] + u[i][j][l]) + p[l] * u[i][j][k];
                        if constexpr (!SPH_DST) {
                            if (i == j) r += hess[1][k][l];
                            if (i == k) r += hess[1][j][l];
                            if (i == l) r += hess[1][j][k];
                            if (j == k) r += p[l]*w[2][i] + v[1][i][l];
                            if (j == l) r += p[k]*w[2][i] + v[1][i][k];
                            if (k == l) r += v[1][i][j];
                        }
                        if constexpr (SRC == 4) r += quartic_factor(i,j,k,l)*d[derivative<SRC>(i,j,k,l)]*f[4];
                        out[derivative<DST>(i,j,k,l)] += r;
                    }
                }
            }
        }
    }
}

// Number of Hermite components reduced together for each ij pair.
// A wider group uses more lanes in reduce_row but needs one N x N
// shared-memory transpose per component. Limit the workspace to 16 KiB
// at N = 16. For LIJ = 2, the 10 components are processed in groups of 4, 4, 2.
//                                     LIJ   0  1  2  3  4  5  6
static constexpr int ij_reduction_width[] = {1, 4, 4, 8, 8, 8, 8};

/**
 * Reduce a group of components across 16 lanes and atomically add valid results. A zero stride
 * combines contributions at one address.
 *
 * Each exchange splits component ownership between the two halves of a 16-lane row while
 * preserving the addition tree.
 *
 * @param[in,out] out     First global FP64 destination.
 * @param[in,out] values  Lane partials overwritten during the butterfly reduction.
 * @param[in]     count   Number of valid components in the group.
 * @param[in]     valid   Allow global writes for a real output pair.
 * @param[in]     stride  Output component spacing in elements.
 */
template<int C>
__device__ static inline void reduce_row(double *out, double *values, int count, bool valid, int stride)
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
        atomicAdd(out+stride*(tx/W), v);
    }
}

// Select the contraction order for full-range FP64. The polynomial path
// contracts the source density before taking target derivatives, avoiding
// the full Hermite R tensor. For short contractions the setup can cost
// more than building R once and reusing it in both directions.
//
// LIJ    Eligible LKL among unrolled cases
// 1      1
// 2      1, 2
// 3, 4   2, 3, 4
// other  none
//
// Range-separated FP64 always uses R. The mixed kernels refine this
// selection separately for FP32 and ffloat.
template<int LIJ, int LKL>
static constexpr bool use_polynomial = (LIJ == 1 && LKL == 1) ||
                                       (LIJ == 2 && (LKL == 1 || LKL == 2)) ||
                                       (LIJ == 3 && LKL >= 2) ||
                                       (LIJ == 4 && LKL >= 2);

/**
 * Reuse the signed Hermite integral for both density contractions.
 *
 * @param[in,out] vj_ij  Partial J for the ij Hermite components.
 * @param[in,out] vj_kl  Partial J for the kl Hermite components.
 * @param[in]     r      Hermite tensor through order LIJ + LKL.
 * @param[in]     dm_ij  Contiguous ij density components.
 * @param[in]     dm_kl  Contiguous kl density components.
 */
template<int LIJ, int LKL, class T>
__device__ static inline void contract_hermite(T *vj_ij, T *vj_kl, const T *r,
                                               const T *dm_ij, const T *dm_kl)
{
    constexpr int M = LIJ + LKL;
    constexpr HermiteComponents<LIJ> ij;
    constexpr HermiteComponents<LKL> kl;
#pragma unroll
    for (int i = 0; i < nf3(LIJ); ++i) {
        Component a = ij.xyz[i];
#pragma unroll
        for (int k = 0; k < nf3(LKL); ++k) {
            Component b = kl.xyz[k];
            T s = r[addr<M>(a.x+b.x, a.y+b.y, a.z+b.z)];
            if ((b.x + b.y + b.z) & 1) s = -s;
            vj_kl[k] += s * dm_ij[i];
            vj_ij[i] += s * dm_kl[k];
        }
    }
}

/**
 * Trade kl reuse against grid parallelism by halving the ij batch until the estimated grid reaches
 * 2160 blocks or reuse reaches one.
 *
 * @param[in] npairs_ij  Number of active ij pairs.
 * @param[in] npairs_kl  Number of active kl pairs.
 * @param[in] kl_width   Number of kl pairs per block.
 * @param[in] max_tilex  Upper limit on sequential ij tiles.
 * @param[in] same       Halve the block estimate for exchange symmetry.
 * @return Number of ij tiles per block.
 */
static inline int choose_rt_tilex(int npairs_ij, int npairs_kl, int kl_width, int max_tilex, bool same)
{
    if (max_tilex <= 1) return 1;
    int ntiles_ij = (npairs_ij + 15) >> 4;
    int ny = (npairs_kl + kl_width - 1) / kl_width;
    int tx = max_tilex;
    if (tx > ntiles_ij) tx = ntiles_ij > 0 ? ntiles_ij : 1;
    while (tx > 1) {
        int nx = (ntiles_ij + tx - 1) / tx;
        long long est_ctas = (long long)nx * (long long)ny;
        if (same) est_ctas = (est_ctas + 1) >> 1;
        if (est_ctas >= 2160) break;
        tx >>= 1;
    }
    return tx < 1 ? 1 : tx;
}

/**
 * Evaluate the FP64 contribution for a quartet, including tiles outside the mixed-precision error
 * budget.
 *
 * The polynomial path can skip either direction independently. The full Hermite path reuses the
 * same tensor for both outputs.
 *
 * @param[in]     jk          Boys tables and original density for unstaged inputs.
 * @param[in,out] vj_ij       Partial J for the ij Hermite components.
 * @param[in,out] vj_kl       Partial J for the kl Hermite components.
 * @param[in]     ij_loc      Offset of the first ij component in jk.dm.
 * @param[in]     kl_loc      Offset of the first kl component in jk.dm.
 * @param[in]     p2          Reciprocal ij exponent sum.
 * @param[in]     q2          Reciprocal kl exponent sum.
 * @param[in]     x           x component of Pij - Pkl.
 * @param[in]     y           y component of Pij - Pkl.
 * @param[in]     z           z component of Pij - Pkl.
 * @param[in]     fac         Multiplicative prefactor for the radial sequence.
 * @param[in]     tr_i        Optional three-component trace of the cubic ij density.
 * @param[in]     tr_k        Optional three-component trace of the cubic kl density.
 * @param[in]     bounds      Active pair ranges, geometry, tile maxima and log cutoff.
 * @param[in]     dij_pre     Staged ij density, or null to read jk.dm.
 * @param[in]     dij_stride  Distance in doubles between staged ij components.
 * @param[in]     dkl_pre     Staged kl density, or null to read jk.dm.
 * @param[in]     dkl_stride  Distance in doubles between staged kl components.
 * @param[in]     do_vij      Request the Dkl to Jij contribution.
 * @param[in]     do_vkl      Request the Dij to Jkl contribution.
 */
template<int LIJ, int LKL, int KL>
__device__ static inline void contract_fp64(const MDMatrix &jk, double *vj_ij, double *vj_kl,
        int ij_loc, int kl_loc, double p2, double q2, double x, double y, double z,
        double fac, const double *tr_i, const double *tr_k, const MDBoundsInfo &bounds,
        const double *dij_pre = nullptr, int dij_stride = 1,
        const double *dkl_pre = nullptr, int dkl_stride = 1,
        bool do_vij = true, bool do_vkl = true)
{
    constexpr int M = LIJ + LKL;
    constexpr int N = MD_J_TILE_THREADS;
    if constexpr (LIJ >= 4 && !use_polynomial<LIJ, LKL>) {
        // High-L Hermite path (4,0), (4,1), (5,0..4), (6,0..3): compute Boys and
        // Hermite R before loading density components, and stream dij/dkl from
        // shared memory when available to avoid holding 70-168 density registers.
        double f[M+1], r[nf3(M)];
        boys_unrolled<M>(jk.boys, f, p2, q2, x*x+y*y+z*z, fac);
        hermite_R<M>(r, f, x, y, z);
        constexpr HermiteComponents<LIJ> ij;
        constexpr HermiteComponents<LKL> kl;
        double dkl_buf[nf3(LKL)];
        if (dkl_pre) {
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) dkl_buf[k] = dkl_pre[k * dkl_stride];
        } else {
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) dkl_buf[k] = jk.dm[kl_loc+k*bounds.npairs_kl];
        }
#pragma unroll
        for (int i = 0; i < nf3(LIJ); ++i) {
            Component a = ij.xyz[i];
            double di = dij_pre ? dij_pre[i * dij_stride] : jk.dm[ij_loc+i*bounds.npairs_ij];
            double acc_i = 0.;
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) {
                Component b = kl.xyz[k];
                double s = r[addr<M>(a.x+b.x, a.y+b.y, a.z+b.z)];
                if ((b.x + b.y + b.z) & 1) s = -s;
                vj_kl[k] += s * di;
                acc_i += s * dkl_buf[k];
            }
            vj_ij[i] += acc_i;
        }
        return;
    }
    double f[M+1];
    boys_unrolled<M>(jk.boys, f, p2, q2, x*x+y*y+z*z, fac);
    if constexpr (use_polynomial<LIJ, LKL>) {
        if (do_vij) {
            double dkl[nf3(LKL)];
            if (dkl_pre) {
#pragma unroll
                for (int k = 0; k < nf3(LKL); ++k) dkl[k] = dkl_pre[k * dkl_stride];
            } else {
#pragma unroll
                for (int k = 0; k < nf3(LKL); ++k) dkl[k] = jk.dm[kl_loc+k*bounds.npairs_kl];
            }
            contract_polynomial<LKL, LIJ>(vj_ij, dkl, f, -x, -y, -z,
                                          LKL == 3 ? tr_k : nullptr, KL);
        }
        if (do_vkl) {
            double dij_buf[nf3(LIJ)];
            const double *dij = dij_buf;
            if (dij_pre && dij_stride == 1) {
                dij = dij_pre;
            } else if (dij_pre) {
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) dij_buf[i] = dij_pre[i * dij_stride];
            } else {
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) dij_buf[i] = jk.dm[ij_loc+i*bounds.npairs_ij];
            }
            contract_polynomial<LIJ, LKL>(vj_kl, dij, f, x, y, z,
                                          LIJ == 3 ? tr_i : nullptr, N);
        }
    } else {
        double dij_buf[nf3(LIJ)], dkl[nf3(LKL)];
        const double *dij = dij_buf;
        if (dij_pre && dij_stride == 1) {
            dij = dij_pre;
        } else if (dij_pre) {
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) dij_buf[i] = dij_pre[i * dij_stride];
        } else {
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) dij_buf[i] = jk.dm[ij_loc+i*bounds.npairs_ij];
        }
        if (dkl_pre) {
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) dkl[k] = dkl_pre[k * dkl_stride];
        } else {
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) dkl[k] = jk.dm[kl_loc+k*bounds.npairs_kl];
        }
        double r[nf3(M)];
        hermite_R<M>(r, f, x, y, z);
        contract_hermite<LIJ, LKL>(vj_ij, vj_kl, r, dij, dkl);
    }
}

/**
 * Compute the requested directions with preweighted densities. The caller applies the remaining
 * target weight on output.
 *
 * @param[in]     jk          Boys tables for the radial recurrence.
 * @param[in,out] vj_ij       Partial J for the ij Hermite components.
 * @param[in,out] vj_kl       Partial J for the kl Hermite components.
 * @param[in]     p2          Reciprocal ij exponent sum.
 * @param[in]     q2          Reciprocal kl exponent sum.
 * @param[in]     x           x component of Pij - Pkl.
 * @param[in]     y           y component of Pij - Pkl.
 * @param[in]     z           z component of Pij - Pkl.
 * @param[in]     sym_fac     Quartet weight including symmetry and lane validity.
 * @param[in]     tr_i        Optional three-component trace of the cubic ij density.
 * @param[in]     tr_k        Optional three-component trace of the cubic kl density.
 * @param[in]     dij_pre     Weighted ij density for the Jkl update.
 * @param[in]     dij_stride  Distance in doubles between staged ij components.
 * @param[in]     dkl_pre     Weighted kl density for the Jij update.
 * @param[in]     dkl_stride  Distance in doubles between staged kl components.
 * @param[in]     do_vij      Request the Dkl to Jij contribution.
 * @param[in]     do_vkl      Request the Dij to Jkl contribution.
 */
template<int LIJ, int LKL, int KL>
__device__ static inline void contract_fp64_wscaled(
        const MDMatrix &jk, double *vj_ij, double *vj_kl,
        double p2, double q2, double x, double y, double z,
        double sym_fac, const double *tr_i, const double *tr_k,
        const double *dij_pre, int dij_stride,
        const double *dkl_pre, int dkl_stride,
        bool do_vij, bool do_vkl)
{
    constexpr int M = LIJ + LKL;
    constexpr int N = MD_J_TILE_THREADS;
    double f[M + 1];
    boys_unrolled_wscaled<M>(jk.boys, f, p2, q2, x * x + y * y + z * z, sym_fac);
    if constexpr (use_polynomial<LIJ, LKL>) {
        if (do_vij) {
            double dkl[nf3(LKL)];
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) dkl[k] = dkl_pre[k * dkl_stride];
            contract_polynomial<LKL, LIJ>(vj_ij, dkl, f, -x, -y, -z,
                                          LKL == 3 ? tr_k : nullptr, KL);
        }
        if (do_vkl) {
            if (dij_stride == 1) {
                contract_polynomial<LIJ, LKL>(vj_kl, dij_pre, f, x, y, z,
                                              LIJ == 3 ? tr_i : nullptr, N);
            } else {
                double dij_buf[nf3(LIJ)];
#pragma unroll
                for (int i = 0; i < nf3(LIJ); ++i) dij_buf[i] = dij_pre[i * dij_stride];
                contract_polynomial<LIJ, LKL>(vj_kl, dij_buf, f, x, y, z,
                                              LIJ == 3 ? tr_i : nullptr, N);
            }
        }
    } else {
        double r[nf3(M)];
        hermite_R<M>(r, f, x, y, z);
        constexpr HermiteComponents<LIJ> ij;
        constexpr HermiteComponents<LKL> kl;
        if (do_vij && do_vkl) {
            double dkl_buf[nf3(LKL)];
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) dkl_buf[k] = dkl_pre[k * dkl_stride];
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) {
                Component a = ij.xyz[i];
                double di = dij_pre[i * dij_stride];
                double acc_i = 0.;
#pragma unroll
                for (int k = 0; k < nf3(LKL); ++k) {
                    Component b = kl.xyz[k];
                    double s = r[addr<M>(a.x + b.x, a.y + b.y, a.z + b.z)];
                    if ((b.x + b.y + b.z) & 1) s = -s;
                    vj_kl[k] += s * di;
                    acc_i += s * dkl_buf[k];
                }
                vj_ij[i] += acc_i;
            }
        } else if (do_vij) {
            double dkl_buf[nf3(LKL)];
#pragma unroll
            for (int k = 0; k < nf3(LKL); ++k) dkl_buf[k] = dkl_pre[k * dkl_stride];
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) {
                Component a = ij.xyz[i];
                double acc_i = 0.;
#pragma unroll
                for (int k = 0; k < nf3(LKL); ++k) {
                    Component b = kl.xyz[k];
                    double s = r[addr<M>(a.x + b.x, a.y + b.y, a.z + b.z)];
                    if ((b.x + b.y + b.z) & 1) s = -s;
                    acc_i += s * dkl_buf[k];
                }
                vj_ij[i] += acc_i;
            }
        } else if (do_vkl) {
#pragma unroll
            for (int i = 0; i < nf3(LIJ); ++i) {
                Component a = ij.xyz[i];
                double di = dij_pre[i * dij_stride];
#pragma unroll
                for (int k = 0; k < nf3(LKL); ++k) {
                    Component b = kl.xyz[k];
                    double s = r[addr<M>(a.x + b.x, a.y + b.y, a.z + b.z)];
                    if ((b.x + b.y + b.z) & 1) s = -s;
                    vj_kl[k] += s * di;
                }
            }
        }
    }
}

/**
 * Split the kl output into shuffle groups and suppress stores for the padded tail.
 *
 * Power-of-two groups allow shuffle reductions. Only valid components reach atomicAdd.
 *
 * @verbatim
 * LKL   nf3   Components per call
 *  0      1   1
 *  1      4   4
 *  2     10   8 + 2
 *  3     20   16 + 4
 *  4     35   16 + 16 + 3 (last group padded to 4)
 * @endverbatim
 *
 * @param[in,out] out               First global kl component.
 * @param[in,out] vj_kl             Lane partials used as reduction scratch.
 * @param[in]     valid_kl          Allow writes for a kl pair inside the active range.
 * @param[in]     component_stride  Output spacing in elements between Hermite components.
 */
template<int LKL>
__device__ static inline void reduce_kl(double *out, double *vj_kl, bool valid_kl, int component_stride)
{
        constexpr int C = LKL >= 3 ? 16 : LKL == 2 ? 8 : LKL ? 4 : 1;
#pragma unroll
    for (int k = 0; k+C <= nf3(LKL); k += C) {
        reduce_row<C>(out+k*component_stride, vj_kl+k, C, valid_kl, component_stride);
    }
    constexpr int rem = nf3(LKL) % C;
    if constexpr (rem) {
        constexpr int k = nf3(LKL) - rem;
        reduce_row<(rem == 2 ? 2 : 4)>(out+k*component_stride, vj_kl+k, rem, valid_kl, component_stride);
    }
}

/**
 * Reduce a group of components across 16 lanes and atomically add valid results. A zero stride
 * combines contributions at one address.
 *
 * @param[in,out] out     First global FP64 destination.
 * @param[in,out] values  Lane partials overwritten during the butterfly reduction.
 * @param[in]     count   Number of valid components in the group.
 * @param[in]     valid   Allow global writes for a real output pair.
 * @param[in]     stride  Output component spacing in elements.
 */
template<int C, int SHIFT>
__device__ static inline void reduce_row_f32(double *out, float *values, int count, bool valid, int stride)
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
            float a = values[i];
            float b = values[i+split];
            float send = high ? a : b;
#ifdef USE_SYCL
            float other = sycl::permute_group_by_xor(item.get_sub_group(), send, offset);
#else
            float other = __shfl_xor_sync(~lane_mask_t(0), send, offset, N);
#endif
            values[i] = (high ? b : a) + other;
        }
    }
    float v = values[0];
    for (int offset = W/2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(~lane_mask_t(0), v, offset, W);
    }
    if (valid && tx % W == 0 && tx/W < count) {
        constexpr double unscale = 1.0 / double(1U << SHIFT);
        atomicAdd(out+stride*(tx/W), (double)v * unscale);
    }
}

/**
 * Split the kl output into shuffle groups and suppress stores for the padded tail.
 *
 * @param[in,out] out               First global kl component.
 * @param[in,out] vj_kl             Lane partials used as reduction scratch.
 * @param[in]     valid_kl          Allow writes for a kl pair inside the active range.
 * @param[in]     component_stride  Output spacing in elements between Hermite components.
 */
template<int LKL, int SHIFT>
__device__ static inline void reduce_kl_f32(double *out, float *vj_kl, bool valid_kl, int component_stride)
{
    constexpr int C = LKL >= 3 ? 16 : LKL == 2 ? 8 : LKL ? 4 : 1;
#pragma unroll
    for (int k = 0; k+C <= nf3(LKL); k += C) {
        reduce_row_f32<C, SHIFT>(out+k*component_stride, vj_kl+k, C, valid_kl, component_stride);
    }
    constexpr int rem = nf3(LKL) % C;
    if constexpr (rem) {
        constexpr int k = nf3(LKL) - rem;
        reduce_row_f32<(rem == 2 ? 2 : 4), SHIFT>(out+k*component_stride, vj_kl+k, rem, valid_kl, component_stride);
    }
}

/**
 * Reduce across the ij lanes and add each component to its owner in shared memory.
 *
 * @param[in,out] shm_base   First output plane of this component group.
 * @param[in]     j          Pair index within the staged kl batch.
 * @param[in]     vj_stride  Padded shared-memory row length in elements.
 * @param[in,out] values     Lane partials overwritten during the butterfly reduction.
 * @param[in]     count      Number of valid components in the group.
 */
template<int C, typename T>
__device__ static inline void reduce_row_shm(T *shm_base, int j, int vj_stride, T *values, int count)
{
    setup_context();
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int W = N / C;
    int tx = threadIdx_x;
#pragma unroll
    for (int split = C / 2; split > 0; split /= 2) {
        int offset = W * split;
        bool high = tx & offset;
#pragma unroll
        for (int i = 0; i < split; ++i) {
            T a = values[i];
            T b = values[i + split];
            T send = high ? a : b;
#ifdef USE_SYCL
            T other = sycl::permute_group_by_xor(item.get_sub_group(), send, offset);
#else
            T other = __shfl_xor_sync(~lane_mask_t(0), send, offset, N);
#endif
            values[i] = (high ? b : a) + other;
        }
    }
    T v = values[0];
#pragma unroll
    for (int offset = W / 2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(~lane_mask_t(0), v, offset, W);
    }
    if (tx % W == 0 && tx / W < count) {
        shm_base[(tx / W) * vj_stride + j] += v;
    }
}

/**
 * Accumulate kl partials across ij visits before the block writes global J.
 *
 * @param[in,out] vj_kl_sh   Shared kl output planes.
 * @param[in]     j          Pair index within the staged kl batch.
 * @param[in]     vj_stride  Padded shared-memory row length in elements.
 * @param[in,out] vj_kl      Lane partials used as reduction scratch.
 */
template<int LKL, typename T>
__device__ static inline void reduce_kl_shm(T *vj_kl_sh, int j, int vj_stride, T *vj_kl)
{
    constexpr int C = LKL >= 3 ? 16 : LKL == 2 ? 8 : LKL ? 4 : 1;
#pragma unroll
    for (int k = 0; k + C <= nf3(LKL); k += C) {
        reduce_row_shm<C, T>(vj_kl_sh + k * vj_stride, j, vj_stride, vj_kl + k, C);
    }
    constexpr int rem = nf3(LKL) % C;
    if constexpr (rem) {
        constexpr int k = nf3(LKL) - rem;
        reduce_row_shm<(rem == 2 ? 2 : 4), T>(vj_kl_sh + k * vj_stride, j, vj_stride, vj_kl + k, rem);
    }
}

/**
 * Transpose partial Jij through shared memory so a row reduction combines all kl lanes for the
 * same ij pair.
 *
 * @param[in,out] jk      Density and Boys inputs with J accumulated into jk.vj.
 * @param[in]     bounds  Active pair ranges, geometry, tile maxima and log cutoff.
 * @param[out]    Rq      Reusable shared scratch for up to MAX_B tile planes.
 * @param[in]     vj_ij   Per-thread partial ij components.
 * @param[in]     ij0     First ij pair of this tile within the bucket.
 * @param[in]     tx      Lane along the ij dimension.
 * @param[in]     ty      Lane along the kl dimension.
 */
template<int LIJ, int MAX_B = 16>
__device__ static inline void reduce_ij(const MDMatrix &jk, const MDBoundsInfo &bounds,
                                      double *Rq, double *vj_ij, int ij0, int tx, int ty)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int B = ij_reduction_width[LIJ] <= MAX_B ? ij_reduction_width[LIJ] : MAX_B;
    bool valid = ij0+ty < bounds.npairs_ij;
    int loc = bounds.pair_ij_loc[0] + (valid ? ij0+ty : ij0);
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
        reduce_row<B>(jk.vj+loc+i*bounds.npairs_ij, v, nf3(LIJ)-i, valid, bounds.npairs_ij);
    }
}
