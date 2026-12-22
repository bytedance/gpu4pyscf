#pragma once
#include <type_traits>
#include "gvhf-md/unrolled_md_j.cuh"

namespace md_sep1d {

// Pure register-indexed FP64 Boys evaluation for omega == 0 up to M = 12 (0 local memory!).
template<int M>
__device__ __forceinline__ static void boys_omega0_f64(
    const BoysTaylor *tables, double (&out)[M + 1], double p2, double q2, double rr, double fac)
{
    double inv_theta = p2 + q2;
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
            val *= -(double)(2 * n - 1) * inv_rr;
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
    fac *= sqrt_theta;
#pragma unroll
    for (int n = 0; n <= M; ++n) {
        out[n] *= fac;
        fac *= -2.0 * theta;
    }
}

template <int I, int END, typename Fn>
__device__ __forceinline__ static void static_for(Fn &&fn)
{
    if constexpr (I < END) {
        fn(std::integral_constant<int, I>{});
        static_for<I + 1, END>(fn);
    }
}

template <int M, typename T>
__device__ __forceinline__ static void eval_1d_hermite_next(
    T (&c_prev)[M / 2 + 1], T (&c_curr)[M / 2 + 1], T x, int p)
{
    T c_next[M / 2 + 1];
#pragma unroll
    for (int a = 0; a <= M / 2; ++a) {
        T val = T(0);
        if (a <= (p - 1) / 2) val += x * c_curr[a];
        if (a >= 1 && (a - 1) <= (p - 2) / 2) val += T(p - 1) * c_prev[a - 1];
        c_next[a] = val;
    }
#pragma unroll
    for (int a = 0; a <= M / 2; ++a) {
        c_prev[a] = c_curr[a];
        c_curr[a] = c_next[a];
    }
}

// Single-pass 1D-Hermite separable contraction for FP32_ONLY (LIJ >= 5, LKL <= 2 -> STACK:0):
template <int L, int K>
__device__ __forceinline__ static void contract_sep1d_f32(
    float *vj_ij, float *vkl, const float *B,
    float xpq, float ypq, float zpq,
    const float *dij_sh_tx, int dij_stride,
    const float *dkl_sh_j, int dkl_stride,
    bool do_vij = true, bool do_vkl = true)
{
    constexpr int M = L + K;
    constexpr HermiteComponents<K> kl_comp;
    if (B[0] == 0.f) { xpq = 0.f; ypq = 0.f; zpq = 0.f; }

    float dkl_signed[nf3(K)];
    if (do_vij) {
#pragma unroll
        for (int k = 0; k < nf3(K); ++k) {
            Component b = kl_comp.xyz[k];
            float dk = dkl_sh_j[k * dkl_stride];
            dkl_signed[k] = ((b.x + b.y + b.z) & 1) ? -dk : dk;
        }
    }

    float cx_prev[M / 2 + 1] = {};
    float cx_curr[M / 2 + 1] = {};
    cx_prev[0] = 1.f;
    cx_curr[0] = xpq;

    static_for<0, M + 1>([&](auto p_ic) {
        constexpr int P = decltype(p_ic)::value;
        float cx_use[M / 2 + 1];
        if constexpr (P == 0) {
            cx_use[0] = 1.f;
        } else if constexpr (P == 1) {
            cx_use[0] = xpq;
        } else {
            eval_1d_hermite_next<M>(cx_prev, cx_curr, xpq, P);
#pragma unroll
            for (int a = 0; a <= P / 2; ++a) cx_use[a] = cx_curr[a];
        }

        constexpr int S_MAX_X = M - P;
        float Bx[S_MAX_X + 1];
#pragma unroll
        for (int s = 0; s <= S_MAX_X; ++s) {
            float acc = 0.f;
#pragma unroll
            for (int a = 0; a <= P / 2; ++a) acc += cx_use[a] * B[P - a + s];
            Bx[s] = acc;
        }

        float cy_prev[M / 2 + 1] = {};
        float cy_curr[M / 2 + 1] = {};
        cy_prev[0] = 1.f;
        cy_curr[0] = ypq;

        static_for<0, S_MAX_X + 1>([&](auto q_ic) {
            constexpr int Q = decltype(q_ic)::value;
            float cy_use[M / 2 + 1];
            if constexpr (Q == 0) {
                cy_use[0] = 1.f;
            } else if constexpr (Q == 1) {
                cy_use[0] = ypq;
            } else {
                eval_1d_hermite_next<M>(cy_prev, cy_curr, ypq, Q);
#pragma unroll
                for (int b = 0; b <= Q / 2; ++b) cy_use[b] = cy_curr[b];
            }

            constexpr int E_LO = (P - L > 0) ? (P - L) : 0;
            constexpr int E_HI = (P < K) ? P : K;
            constexpr bool HAS_PAIR = (E_LO <= E_HI) && ((Q - L) <= K);
            if constexpr (HAS_PAIR) {
                constexpr int R_MAX = M - P - Q;
                float R_r[R_MAX + 1];
                {
                    float Bxy[R_MAX + 1];
#pragma unroll
                    for (int s = 0; s <= R_MAX; ++s) {
                        float acc = 0.f;
#pragma unroll
                        for (int b = 0; b <= Q / 2; ++b) acc += cy_use[b] * Bx[Q - b + s];
                        Bxy[s] = acc;
                    }
                    float cz_prev[M / 2 + 1] = {};
                    float cz_curr[M / 2 + 1] = {};
                    cz_prev[0] = 1.f;
                    cz_curr[0] = zpq;
                    static_for<0, R_MAX + 1>([&](auto r_ic) {
                        constexpr int R = decltype(r_ic)::value;
                        if constexpr (R == 0) {
                            R_r[0] = Bxy[0];
                        } else if constexpr (R == 1) {
                            R_r[1] = zpq * Bxy[1];
                        } else {
                            eval_1d_hermite_next<M>(cz_prev, cz_curr, zpq, R);
                            float acc = 0.f;
#pragma unroll
                            for (int c = 0; c <= R / 2; ++c) acc += cz_curr[c] * Bxy[R - c];
                            R_r[R] = acc;
                        }
                    });
                }

                static_for<E_LO, E_HI + 1>([&](auto e_ic) {
                    constexpr int E = decltype(e_ic)::value;
                    constexpr int T = P - E;
                    constexpr int F_LO = (Q - (L - T) > 0) ? (Q - (L - T)) : 0;
                    constexpr int F_HI = (Q < K - E) ? Q : (K - E);
                    if constexpr (F_LO <= F_HI) {
                        static_for<F_LO, F_HI + 1>([&](auto f_ic) {
                            constexpr int F = decltype(f_ic)::value;
                            constexpr int U = Q - F;
                            constexpr int V_MAX = L - T - U;
                            constexpr int G_MAX = K - E - F;
                            static_for<0, V_MAX + 1>([&](auto v_ic) {
                                constexpr int V = decltype(v_ic)::value;
                                constexpr int I_IDX = addr<L>(T, U, V);
                                float di = do_vkl ? dij_sh_tx[I_IDX * dij_stride] : 0.f;
                                float acc_i = 0.f;
                                static_for<0, G_MAX + 1>([&](auto g_ic) {
                                    constexpr int G = decltype(g_ic)::value;
                                    constexpr int K_IDX = addr<K>(E, F, G);
                                    float r_val = R_r[V + G];
                                    if (do_vkl) {
                                        if constexpr (((E + F + G) & 1) != 0) {
                                            vkl[K_IDX] -= di * r_val;
                                        } else {
                                            vkl[K_IDX] += di * r_val;
                                        }
                                    }
                                    if (do_vij) acc_i += dkl_signed[K_IDX] * r_val;
                                });
                                if (do_vij) vj_ij[I_IDX] += acc_i;
                            });
                        });
                    }
                });
            }
        });
    });
}

// Two-pass zero-spill FP32 slices for (5,3), (5,4), (6,3):
template <int L, int K, int E_MIN_SLICE, int E_MAX_SLICE, int K_START, int K_LEN>
__device__ __forceinline__ static void pass1_slice_sep1d_f32(
    float *vkl_slice,
    const float *dij_sh_tx, int dij_stride,
    const float *B, float xpq, float ypq, float zpq)
{
    constexpr int M = L + K;
    constexpr int P_MIN = E_MIN_SLICE;
    constexpr int P_MAX = L + E_MAX_SLICE;

    float cx_prev[M / 2 + 1] = {};
    float cx_curr[M / 2 + 1] = {};
    cx_prev[0] = 1.f;
    cx_curr[0] = xpq;

    static_for<0, P_MAX + 1>([&](auto p_ic) {
        constexpr int P = decltype(p_ic)::value;
        float cx_use[M / 2 + 1];
        if constexpr (P == 0) {
            cx_use[0] = 1.f;
        } else if constexpr (P == 1) {
            cx_use[0] = xpq;
        } else {
            eval_1d_hermite_next<M>(cx_prev, cx_curr, xpq, P);
#pragma unroll
            for (int a = 0; a <= P / 2; ++a) cx_use[a] = cx_curr[a];
        }

        if constexpr (P >= P_MIN) {
            constexpr int S_MAX_X = M - P;
            float Bx[S_MAX_X + 1];
#pragma unroll
            for (int s = 0; s <= S_MAX_X; ++s) {
                float acc = 0.f;
#pragma unroll
                for (int a = 0; a <= P / 2; ++a) acc += cx_use[a] * B[P - a + s];
                Bx[s] = acc;
            }

            float cy_prev[M / 2 + 1] = {};
            float cy_curr[M / 2 + 1] = {};
            cy_prev[0] = 1.f;
            cy_curr[0] = ypq;

            static_for<0, S_MAX_X + 1>([&](auto q_ic) {
                constexpr int Q = decltype(q_ic)::value;
                float cy_use[M / 2 + 1];
                if constexpr (Q == 0) {
                    cy_use[0] = 1.f;
                } else if constexpr (Q == 1) {
                    cy_use[0] = ypq;
                } else {
                    eval_1d_hermite_next<M>(cy_prev, cy_curr, ypq, Q);
#pragma unroll
                    for (int b = 0; b <= Q / 2; ++b) cy_use[b] = cy_curr[b];
                }

                constexpr int E_LO = (P - L > E_MIN_SLICE) ? (P - L) : E_MIN_SLICE;
                constexpr int E_HI = (P < E_MAX_SLICE) ? P : E_MAX_SLICE;
                constexpr bool HAS_PAIR = (E_LO <= E_HI) && ((Q - L) <= K);
                if constexpr (HAS_PAIR) {
                    constexpr int R_MAX = M - P - Q;
                    float R_r[R_MAX + 1];
                    {
                        float Bxy[R_MAX + 1];
#pragma unroll
                        for (int s = 0; s <= R_MAX; ++s) {
                            float acc = 0.f;
#pragma unroll
                            for (int b = 0; b <= Q / 2; ++b) acc += cy_use[b] * Bx[Q - b + s];
                            Bxy[s] = acc;
                        }
                        float cz_prev[M / 2 + 1] = {};
                        float cz_curr[M / 2 + 1] = {};
                        cz_prev[0] = 1.f;
                        cz_curr[0] = zpq;
                        static_for<0, R_MAX + 1>([&](auto r_ic) {
                            constexpr int R = decltype(r_ic)::value;
                            if constexpr (R == 0) {
                                R_r[0] = Bxy[0];
                            } else if constexpr (R == 1) {
                                R_r[1] = zpq * Bxy[1];
                            } else {
                                eval_1d_hermite_next<M>(cz_prev, cz_curr, zpq, R);
                                float acc = 0.f;
#pragma unroll
                                for (int c = 0; c <= R / 2; ++c) acc += cz_curr[c] * Bxy[R - c];
                                R_r[R] = acc;
                            }
                        });
                    }

                    static_for<E_LO, E_HI + 1>([&](auto e_ic) {
                        constexpr int E = decltype(e_ic)::value;
                        constexpr int T = P - E;
                        constexpr int F_LO = (Q - (L - T) > 0) ? (Q - (L - T)) : 0;
                        constexpr int F_HI = (Q < K - E) ? Q : (K - E);
                        if constexpr (F_LO <= F_HI) {
                            static_for<F_LO, F_HI + 1>([&](auto f_ic) {
                                constexpr int F = decltype(f_ic)::value;
                                constexpr int U = Q - F;
                                constexpr int V_MAX = L - T - U;
                                constexpr int G_MAX = K - E - F;
                                static_for<0, V_MAX + 1>([&](auto v_ic) {
                                    constexpr int V = decltype(v_ic)::value;
                                    constexpr int I_IDX = addr<L>(T, U, V);
                                    float dv = dij_sh_tx[I_IDX * dij_stride];
                                    static_for<0, G_MAX + 1>([&](auto g_ic) {
                                        constexpr int G = decltype(g_ic)::value;
                                        constexpr int K_IDX = addr<K>(E, F, G);
                                        if constexpr (K_IDX >= K_START && K_IDX < K_START + K_LEN) {
                                            if constexpr (((E + F + G) & 1) != 0) {
                                                vkl_slice[K_IDX - K_START] -= dv * R_r[V + G];
                                            } else {
                                                vkl_slice[K_IDX - K_START] += dv * R_r[V + G];
                                            }
                                        }
                                    });
                                });
                            });
                        }
                    });
                }
            });
        }
    });
}

template <int L, int K, int T_MIN_SLICE, int T_MAX_SLICE, int I_START, int I_LEN>
__device__ __forceinline__ static void pass2_slice_sep1d_f32(
    float (&vij)[I_LEN],
    const float *dkl_sh_j, int dkl_stride,
    const float *B, float xpq, float ypq, float zpq)
{
    constexpr int M = L + K;
    constexpr int P_MIN = T_MIN_SLICE;
    constexpr int P_MAX = K + T_MAX_SLICE;
    constexpr HermiteComponents<K> kl_comp;

    float dkl_signed[nf3(K)];
#pragma unroll
    for (int k = 0; k < nf3(K); ++k) {
        Component b = kl_comp.xyz[k];
        float dk = dkl_sh_j[k * dkl_stride];
        dkl_signed[k] = ((b.x + b.y + b.z) & 1) ? -dk : dk;
    }

    float cx_prev[M / 2 + 1] = {};
    float cx_curr[M / 2 + 1] = {};
    cx_prev[0] = 1.f;
    cx_curr[0] = xpq;

    static_for<0, P_MAX + 1>([&](auto p_ic) {
        constexpr int P = decltype(p_ic)::value;
        float cx_use[M / 2 + 1];
        if constexpr (P == 0) {
            cx_use[0] = 1.f;
        } else if constexpr (P == 1) {
            cx_use[0] = xpq;
        } else {
            eval_1d_hermite_next<M>(cx_prev, cx_curr, xpq, P);
#pragma unroll
            for (int a = 0; a <= P / 2; ++a) cx_use[a] = cx_curr[a];
        }

        if constexpr (P >= P_MIN) {
            constexpr int S_MAX_X = M - P;
            float Bx[S_MAX_X + 1];
#pragma unroll
            for (int s = 0; s <= S_MAX_X; ++s) {
                float acc = 0.f;
#pragma unroll
                for (int a = 0; a <= P / 2; ++a) acc += cx_use[a] * B[P - a + s];
                Bx[s] = acc;
            }

            float cy_prev[M / 2 + 1] = {};
            float cy_curr[M / 2 + 1] = {};
            cy_prev[0] = 1.f;
            cy_curr[0] = ypq;

            static_for<0, S_MAX_X + 1>([&](auto q_ic) {
                constexpr int Q = decltype(q_ic)::value;
                float cy_use[M / 2 + 1];
                if constexpr (Q == 0) {
                    cy_use[0] = 1.f;
                } else if constexpr (Q == 1) {
                    cy_use[0] = ypq;
                } else {
                    eval_1d_hermite_next<M>(cy_prev, cy_curr, ypq, Q);
#pragma unroll
                    for (int b = 0; b <= Q / 2; ++b) cy_use[b] = cy_curr[b];
                }

                constexpr int T_LO = (P - K > T_MIN_SLICE) ? (P - K) : T_MIN_SLICE;
                constexpr int T_HI = (P < T_MAX_SLICE) ? P : T_MAX_SLICE;
                constexpr bool HAS_PAIR = (T_LO <= T_HI) && ((Q - K) <= L);
                if constexpr (HAS_PAIR) {
                    constexpr int R_MAX = M - P - Q;
                    float R_r[R_MAX + 1];
                    {
                        float Bxy[R_MAX + 1];
#pragma unroll
                        for (int s = 0; s <= R_MAX; ++s) {
                            float acc = 0.f;
#pragma unroll
                            for (int b = 0; b <= Q / 2; ++b) acc += cy_use[b] * Bx[Q - b + s];
                            Bxy[s] = acc;
                        }
                        float cz_prev[M / 2 + 1] = {};
                        float cz_curr[M / 2 + 1] = {};
                        cz_prev[0] = 1.f;
                        cz_curr[0] = zpq;
                        static_for<0, R_MAX + 1>([&](auto r_ic) {
                            constexpr int R = decltype(r_ic)::value;
                            if constexpr (R == 0) {
                                R_r[0] = Bxy[0];
                            } else if constexpr (R == 1) {
                                R_r[1] = zpq * Bxy[1];
                            } else {
                                eval_1d_hermite_next<M>(cz_prev, cz_curr, zpq, R);
                                float acc = 0.f;
#pragma unroll
                                for (int c = 0; c <= R / 2; ++c) acc += cz_curr[c] * Bxy[R - c];
                                R_r[R] = acc;
                            }
                        });
                    }

                    static_for<T_LO, T_HI + 1>([&](auto t_ic) {
                        constexpr int T = decltype(t_ic)::value;
                        constexpr int E = P - T;
                        constexpr int U_LO = (Q - (K - E) > 0) ? (Q - (K - E)) : 0;
                        constexpr int U_HI = (Q < L - T) ? Q : (L - T);
                        if constexpr (U_LO <= U_HI) {
                            static_for<U_LO, U_HI + 1>([&](auto u_ic) {
                                constexpr int U = decltype(u_ic)::value;
                                constexpr int F = Q - U;
                                constexpr int V_MAX = L - T - U;
                                constexpr int G_MAX = K - E - F;
                                static_for<0, G_MAX + 1>([&](auto g_ic) {
                                    constexpr int G = decltype(g_ic)::value;
                                    constexpr int K_IDX = addr<K>(E, F, G);
                                    float dk = dkl_signed[K_IDX];
                                    static_for<0, V_MAX + 1>([&](auto v_ic) {
                                        constexpr int V = decltype(v_ic)::value;
                                        constexpr int I_IDX = addr<L>(T, U, V);
                                        if constexpr (I_IDX >= I_START && I_IDX < I_START + I_LEN) {
                                            vij[I_IDX - I_START] += dk * R_r[V + G];
                                        }
                                    });
                                });
                            });
                        }
                    });
                }
            });
        }
    });
}

template <int LEN>
__device__ __forceinline__ static void sep_reduce_scatter_f64(
    double *vj_kl_base, int vj_stride, const double *vsrc, int tx)
{
    static_assert(LEN >= 1 && LEN <= 16, "LEN must be 1..16");
    constexpr lane_mask_t FULL = ~lane_mask_t(0);
    if constexpr (LEN == 1) {
        double v = vsrc[0];
        v += __shfl_down_sync(FULL, v, 8, 16);
        v += __shfl_down_sync(FULL, v, 4, 16);
        v += __shfl_down_sync(FULL, v, 2, 16);
        v += __shfl_down_sync(FULL, v, 1, 16);
        if (tx == 0) vj_kl_base[0] += v;
    } else if constexpr (LEN <= 8) {
        double c8[8] = {};
#pragma unroll
        for (int k = 0; k < LEN; ++k) c8[k] = vsrc[k];
        double c4[4], c2[2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            double a = c8[2 * j], b = c8[2 * j + 1];
            c4[j] = ((tx & 1) ? b : a) + __shfl_xor_sync(FULL, (tx & 1) ? a : b, 1, 16);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            double a = c4[2 * j], b = c4[2 * j + 1];
            c2[j] = ((tx & 2) ? b : a) + __shfl_xor_sync(FULL, (tx & 2) ? a : b, 2, 16);
        }
        double v = ((tx & 4) ? c2[1] : c2[0]) + __shfl_xor_sync(FULL, (tx & 4) ? c2[0] : c2[1], 4, 16);
        v += __shfl_down_sync(FULL, v, 8, 16);
        if (tx < LEN) vj_kl_base[tx * vj_stride] += v;
    } else {
        double c16[16] = {};
#pragma unroll
        for (int k = 0; k < LEN; ++k) c16[k] = vsrc[k];
        double c8[8], c4[4], c2[2];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            double a = c16[2 * j], b = c16[2 * j + 1];
            c8[j] = ((tx & 1) ? b : a) + __shfl_xor_sync(FULL, (tx & 1) ? a : b, 1, 16);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            double a = c8[2 * j], b = c8[2 * j + 1];
            c4[j] = ((tx & 2) ? b : a) + __shfl_xor_sync(FULL, (tx & 2) ? a : b, 2, 16);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            double a = c4[2 * j], b = c4[2 * j + 1];
            c2[j] = ((tx & 4) ? b : a) + __shfl_xor_sync(FULL, (tx & 4) ? a : b, 4, 16);
        }
        double v = ((tx & 8) ? c2[1] : c2[0]) + __shfl_xor_sync(FULL, (tx & 8) ? c2[0] : c2[1], 8, 16);
        if (tx < LEN) vj_kl_base[tx * vj_stride] += v;
    }
}

template <int L, int K, int E_MIN_SLICE, int E_MAX_SLICE, int K_START, int K_LEN>
__device__ __forceinline__ static void pass1_slice_sep1d_f64(
    double *vj_kl_sh, int j, int vj_stride,
    const double *dij_sh_tx, int dij_stride,
    const double *B, double xpq, double ypq, double zpq, int tx)
{
    constexpr int M = L + K;
    constexpr int P_MIN = E_MIN_SLICE;
    constexpr int P_MAX = L + E_MAX_SLICE;

    double vkl[K_LEN] = {};
    double cx_prev[M / 2 + 1] = {};
    double cx_curr[M / 2 + 1] = {};
    cx_prev[0] = 1.;
    cx_curr[0] = xpq;

    static_for<0, P_MAX + 1>([&](auto p_ic) {
        constexpr int P = decltype(p_ic)::value;
        double cx_use[M / 2 + 1];
        if constexpr (P == 0) {
            cx_use[0] = 1.;
        } else if constexpr (P == 1) {
            cx_use[0] = xpq;
        } else {
            eval_1d_hermite_next<M>(cx_prev, cx_curr, xpq, P);
#pragma unroll
            for (int a = 0; a <= P / 2; ++a) cx_use[a] = cx_curr[a];
        }

        if constexpr (P >= P_MIN) {
            constexpr int S_MAX_X = M - P;
            double Bx[S_MAX_X + 1];
#pragma unroll
            for (int s = 0; s <= S_MAX_X; ++s) {
                double acc = 0.;
#pragma unroll
                for (int a = 0; a <= P / 2; ++a) acc += cx_use[a] * B[P - a + s];
                Bx[s] = acc;
            }

            double cy_prev[M / 2 + 1] = {};
            double cy_curr[M / 2 + 1] = {};
            cy_prev[0] = 1.;
            cy_curr[0] = ypq;

            static_for<0, S_MAX_X + 1>([&](auto q_ic) {
                constexpr int Q = decltype(q_ic)::value;
                double cy_use[M / 2 + 1];
                if constexpr (Q == 0) {
                    cy_use[0] = 1.;
                } else if constexpr (Q == 1) {
                    cy_use[0] = ypq;
                } else {
                    eval_1d_hermite_next<M>(cy_prev, cy_curr, ypq, Q);
#pragma unroll
                    for (int b = 0; b <= Q / 2; ++b) cy_use[b] = cy_curr[b];
                }

                constexpr int E_LO = (P - L > E_MIN_SLICE) ? (P - L) : E_MIN_SLICE;
                constexpr int E_HI = (P < E_MAX_SLICE) ? P : E_MAX_SLICE;
                constexpr bool HAS_PAIR = (E_LO <= E_HI) && ((Q - L) <= K);
                if constexpr (HAS_PAIR) {
                    constexpr int R_MAX = M - P - Q;
                    double R_r[R_MAX + 1];
                    {
                        double Bxy[R_MAX + 1];
#pragma unroll
                        for (int s = 0; s <= R_MAX; ++s) {
                            double acc = 0.;
#pragma unroll
                            for (int b = 0; b <= Q / 2; ++b) acc += cy_use[b] * Bx[Q - b + s];
                            Bxy[s] = acc;
                        }
                        double cz_prev[M / 2 + 1] = {};
                        double cz_curr[M / 2 + 1] = {};
                        cz_prev[0] = 1.;
                        cz_curr[0] = zpq;
                        static_for<0, R_MAX + 1>([&](auto r_ic) {
                            constexpr int R = decltype(r_ic)::value;
                            if constexpr (R == 0) {
                                R_r[0] = Bxy[0];
                            } else if constexpr (R == 1) {
                                R_r[1] = zpq * Bxy[1];
                            } else {
                                eval_1d_hermite_next<M>(cz_prev, cz_curr, zpq, R);
                                double acc = 0.;
#pragma unroll
                                for (int c = 0; c <= R / 2; ++c) acc += cz_curr[c] * Bxy[R - c];
                                R_r[R] = acc;
                            }
                        });
                    }

                    static_for<E_LO, E_HI + 1>([&](auto e_ic) {
                        constexpr int E = decltype(e_ic)::value;
                        constexpr int T = P - E;
                        constexpr int F_LO = (Q - (L - T) > 0) ? (Q - (L - T)) : 0;
                        constexpr int F_HI = (Q < K - E) ? Q : (K - E);
                        if constexpr (F_LO <= F_HI) {
                            static_for<F_LO, F_HI + 1>([&](auto f_ic) {
                                constexpr int F = decltype(f_ic)::value;
                                constexpr int U = Q - F;
                                constexpr int V_MAX = L - T - U;
                                constexpr int G_MAX = K - E - F;
                                static_for<0, V_MAX + 1>([&](auto v_ic) {
                                    constexpr int V = decltype(v_ic)::value;
                                    constexpr int I_IDX = addr<L>(T, U, V);
                                    double dv = dij_sh_tx[I_IDX * dij_stride];
                                    static_for<0, G_MAX + 1>([&](auto g_ic) {
                                        constexpr int G = decltype(g_ic)::value;
                                        constexpr int K_IDX = addr<K>(E, F, G);
                                        if constexpr (K_IDX >= K_START && K_IDX < K_START + K_LEN) {
                                            if constexpr (((E + F + G) & 1) != 0) {
                                                vkl[K_IDX - K_START] -= dv * R_r[V + G];
                                            } else {
                                                vkl[K_IDX - K_START] += dv * R_r[V + G];
                                            }
                                        }
                                    });
                                });
                            });
                        }
                    });
                }
            });
        }
    });

    if constexpr (K_LEN <= 16) {
        sep_reduce_scatter_f64<K_LEN>(vj_kl_sh + K_START * vj_stride + j, vj_stride, vkl, tx);
    } else {
        sep_reduce_scatter_f64<16>(vj_kl_sh + K_START * vj_stride + j, vj_stride, vkl, tx);
        sep_reduce_scatter_f64<K_LEN - 16>(vj_kl_sh + (K_START + 16) * vj_stride + j, vj_stride, vkl + 16, tx);
    }
}

template <int L, int K, int T_MIN_SLICE, int T_MAX_SLICE, int I_START, int I_LEN>
__device__ __forceinline__ static void pass2_slice_sep1d_f64(
    double (&vij)[I_LEN],
    const double *dkl_signed_sh_j, int dkl_stride,
    const double *B, double xpq, double ypq, double zpq)
{
    constexpr int M = L + K;
    constexpr int P_MIN = T_MIN_SLICE;
    constexpr int P_MAX = K + T_MAX_SLICE;

    double cx_prev[M / 2 + 1] = {};
    double cx_curr[M / 2 + 1] = {};
    cx_prev[0] = 1.;
    cx_curr[0] = xpq;

    static_for<0, P_MAX + 1>([&](auto p_ic) {
        constexpr int P = decltype(p_ic)::value;
        double cx_use[M / 2 + 1];
        if constexpr (P == 0) {
            cx_use[0] = 1.;
        } else if constexpr (P == 1) {
            cx_use[0] = xpq;
        } else {
            eval_1d_hermite_next<M>(cx_prev, cx_curr, xpq, P);
#pragma unroll
            for (int a = 0; a <= P / 2; ++a) cx_use[a] = cx_curr[a];
        }

        if constexpr (P >= P_MIN) {
            constexpr int S_MAX_X = M - P;
            double Bx[S_MAX_X + 1];
#pragma unroll
            for (int s = 0; s <= S_MAX_X; ++s) {
                double acc = 0.;
#pragma unroll
                for (int a = 0; a <= P / 2; ++a) acc += cx_use[a] * B[P - a + s];
                Bx[s] = acc;
            }

            double cy_prev[M / 2 + 1] = {};
            double cy_curr[M / 2 + 1] = {};
            cy_prev[0] = 1.;
            cy_curr[0] = ypq;

            static_for<0, S_MAX_X + 1>([&](auto q_ic) {
                constexpr int Q = decltype(q_ic)::value;
                double cy_use[M / 2 + 1];
                if constexpr (Q == 0) {
                    cy_use[0] = 1.;
                } else if constexpr (Q == 1) {
                    cy_use[0] = ypq;
                } else {
                    eval_1d_hermite_next<M>(cy_prev, cy_curr, ypq, Q);
#pragma unroll
                    for (int b = 0; b <= Q / 2; ++b) cy_use[b] = cy_curr[b];
                }

                constexpr int T_LO = (P - K > T_MIN_SLICE) ? (P - K) : T_MIN_SLICE;
                constexpr int T_HI = (P < T_MAX_SLICE) ? P : T_MAX_SLICE;
                constexpr bool HAS_PAIR = (T_LO <= T_HI) && ((Q - K) <= L);
                if constexpr (HAS_PAIR) {
                    constexpr int R_MAX = M - P - Q;
                    double R_r[R_MAX + 1];
                    {
                        double Bxy[R_MAX + 1];
#pragma unroll
                        for (int s = 0; s <= R_MAX; ++s) {
                            double acc = 0.;
#pragma unroll
                            for (int b = 0; b <= Q / 2; ++b) acc += cy_use[b] * Bx[Q - b + s];
                            Bxy[s] = acc;
                        }
                        double cz_prev[M / 2 + 1] = {};
                        double cz_curr[M / 2 + 1] = {};
                        cz_prev[0] = 1.;
                        cz_curr[0] = zpq;
                        static_for<0, R_MAX + 1>([&](auto r_ic) {
                            constexpr int R = decltype(r_ic)::value;
                            if constexpr (R == 0) {
                                R_r[0] = Bxy[0];
                            } else if constexpr (R == 1) {
                                R_r[1] = zpq * Bxy[1];
                            } else {
                                eval_1d_hermite_next<M>(cz_prev, cz_curr, zpq, R);
                                double acc = 0.;
#pragma unroll
                                for (int c = 0; c <= R / 2; ++c) acc += cz_curr[c] * Bxy[R - c];
                                R_r[R] = acc;
                            }
                        });
                    }

                    static_for<T_LO, T_HI + 1>([&](auto t_ic) {
                        constexpr int T = decltype(t_ic)::value;
                        constexpr int E = P - T;
                        constexpr int U_LO = (Q - (K - E) > 0) ? (Q - (K - E)) : 0;
                        constexpr int U_HI = (Q < L - T) ? Q : (L - T);
                        if constexpr (U_LO <= U_HI) {
                            static_for<U_LO, U_HI + 1>([&](auto u_ic) {
                                constexpr int U = decltype(u_ic)::value;
                                constexpr int F = Q - U;
                                constexpr int V_MAX = L - T - U;
                                constexpr int G_MAX = K - E - F;
                                static_for<0, G_MAX + 1>([&](auto g_ic) {
                                    constexpr int G = decltype(g_ic)::value;
                                    constexpr int K_IDX = addr<K>(E, F, G);
                                    double dk = dkl_signed_sh_j[K_IDX * dkl_stride];
                                    static_for<0, V_MAX + 1>([&](auto v_ic) {
                                        constexpr int V = decltype(v_ic)::value;
                                        constexpr int I_IDX = addr<L>(T, U, V);
                                        if constexpr (I_IDX >= I_START && I_IDX < I_START + I_LEN) {
                                            vij[I_IDX - I_START] += dk * R_r[V + G];
                                        }
                                    });
                                });
                            });
                        }
                    });
                }
            });
        }
    });
}

template <int LEN>
__device__ __forceinline__ static void flush_vij_slice_f64(
    const MDMatrix &jk, const MDBoundsInfo &bounds,
    double *scratch, const double (&vij)[LEN], int ij0, int i_start, int tx, int ty, bool active_vij = true)
{
    constexpr int N = MD_J_TILE_THREADS;
    constexpr int B = 4;
    bool valid = active_vij && (ij0 + ty < bounds.npairs_ij);
    int loc = bounds.pair_ij_loc[0] + ((ij0 + ty < bounds.npairs_ij) ? ij0 + ty : ij0);
#pragma unroll
    for (int i = 0; i < LEN; i += B) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < B && i + j < LEN; ++j) {
            scratch[ty * N + (tx ^ ty) + j * N * N] = vij[i + j];
        }
        __syncthreads();
        double v[B] = {};
#pragma unroll
        for (int j = 0; j < B && i + j < LEN; ++j) {
            v[j] = scratch[tx * N + (tx ^ ty) + j * N * N];
        }
        reduce_row<B>(jk.vj + loc + (i_start + i) * bounds.npairs_ij, v, LEN - i, valid, bounds.npairs_ij);
    }
}

} // namespace md_sep1d
