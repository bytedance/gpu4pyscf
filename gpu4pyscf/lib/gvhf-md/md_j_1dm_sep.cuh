#pragma once
#include <type_traits>
#include "gvhf-md/unrolled_md_j.cuh"

namespace md_sep1d {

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
template <int LIJ, int LKL>
__device__ __forceinline__ static void contract_sep1d_f32(
    float *vj_ij, float *vkl, const float *B,
    float xpq, float ypq, float zpq,
    const float *dij_sh_tx, int dij_stride,
    const float *dkl_sh_j, int dkl_stride,
    bool do_vij = true, bool do_vkl = true)
{
    constexpr int M = LIJ + LKL;
    constexpr HermiteComponents<LKL> kl_comp;
    if (B[0] == 0.f) { xpq = 0.f; ypq = 0.f; zpq = 0.f; }

    float dkl_signed[nf3(LKL)];
    if (do_vij) {
#pragma unroll
        for (int k = 0; k < nf3(LKL); ++k) {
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

            constexpr int E_LO = (P - LIJ > 0) ? (P - LIJ) : 0;
            constexpr int E_HI = (P < LKL) ? P : LKL;
            constexpr bool HAS_PAIR = (E_LO <= E_HI) && ((Q - LIJ) <= LKL);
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
                    constexpr int F_LO = (Q - (LIJ - T) > 0) ? (Q - (LIJ - T)) : 0;
                    constexpr int F_HI = (Q < LKL - E) ? Q : (LKL - E);
                    if constexpr (F_LO <= F_HI) {
                        static_for<F_LO, F_HI + 1>([&](auto f_ic) {
                            constexpr int F = decltype(f_ic)::value;
                            constexpr int U = Q - F;
                            constexpr int V_MAX = LIJ - T - U;
                            constexpr int G_MAX = LKL - E - F;
                            static_for<0, V_MAX + 1>([&](auto v_ic) {
                                constexpr int V = decltype(v_ic)::value;
                                constexpr int I_IDX = addr<LIJ>(T, U, V);
                                float di = do_vkl ? dij_sh_tx[I_IDX * dij_stride] : 0.f;
                                float acc_i = 0.f;
                                static_for<0, G_MAX + 1>([&](auto g_ic) {
                                    constexpr int G = decltype(g_ic)::value;
                                    constexpr int K_IDX = addr<LKL>(E, F, G);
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

// Two-pass zero-spill FP32 slices for (5,3), (5,4), (6,3) (M = 8, 9 < 10):
template <int LIJ, int LKL, int E_MIN_SLICE, int E_MAX_SLICE, int K_START, int K_LEN>
__device__ __forceinline__ static void pass1_slice_sep1d_f32(
    float *vkl_slice,
    const float *dij_sh_tx, int dij_stride,
    const float *B, float xpq, float ypq, float zpq)
{
    constexpr int M = LIJ + LKL;
    constexpr int P_MIN = E_MIN_SLICE;
    constexpr int P_MAX = LIJ + E_MAX_SLICE;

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

                constexpr int E_LO = (P - LIJ > E_MIN_SLICE) ? (P - LIJ) : E_MIN_SLICE;
                constexpr int E_HI = (P < E_MAX_SLICE) ? P : E_MAX_SLICE;
                constexpr bool HAS_PAIR = (E_LO <= E_HI) && ((Q - LIJ) <= LKL);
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
                        constexpr int F_LO = (Q - (LIJ - T) > 0) ? (Q - (LIJ - T)) : 0;
                        constexpr int F_HI = (Q < LKL - E) ? Q : (LKL - E);
                        if constexpr (F_LO <= F_HI) {
                            static_for<F_LO, F_HI + 1>([&](auto f_ic) {
                                constexpr int F = decltype(f_ic)::value;
                                constexpr int U = Q - F;
                                constexpr int V_MAX = LIJ - T - U;
                                constexpr int G_MAX = LKL - E - F;
                                static_for<0, V_MAX + 1>([&](auto v_ic) {
                                    constexpr int V = decltype(v_ic)::value;
                                    constexpr int I_IDX = addr<LIJ>(T, U, V);
                                    float dv = dij_sh_tx[I_IDX * dij_stride];
                                    static_for<0, G_MAX + 1>([&](auto g_ic) {
                                        constexpr int G = decltype(g_ic)::value;
                                        constexpr int K_IDX = addr<LKL>(E, F, G);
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

template <int LIJ, int LKL, int T_MIN_SLICE, int T_MAX_SLICE, int I_START, int I_LEN>
__device__ __forceinline__ static void pass2_slice_sep1d_f32(
    float (&vij)[I_LEN],
    const float *dkl_sh_j, int dkl_stride,
    const float *B, float xpq, float ypq, float zpq)
{
    constexpr int M = LIJ + LKL;
    constexpr int P_MIN = T_MIN_SLICE;
    constexpr int P_MAX = LKL + T_MAX_SLICE;
    constexpr HermiteComponents<LKL> kl_comp;

    float dkl_signed[nf3(LKL)];
#pragma unroll
    for (int k = 0; k < nf3(LKL); ++k) {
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

                constexpr int T_LO = (P - LKL > T_MIN_SLICE) ? (P - LKL) : T_MIN_SLICE;
                constexpr int T_HI = (P < T_MAX_SLICE) ? P : T_MAX_SLICE;
                constexpr bool HAS_PAIR = (T_LO <= T_HI) && ((Q - LKL) <= LIJ);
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
                        constexpr int U_LO = (Q - (LKL - E) > 0) ? (Q - (LKL - E)) : 0;
                        constexpr int U_HI = (Q < LIJ - T) ? Q : (LIJ - T);
                        if constexpr (U_LO <= U_HI) {
                            static_for<U_LO, U_HI + 1>([&](auto u_ic) {
                                constexpr int U = decltype(u_ic)::value;
                                constexpr int F = Q - U;
                                constexpr int V_MAX = LIJ - T - U;
                                constexpr int G_MAX = LKL - E - F;
                                static_for<0, G_MAX + 1>([&](auto g_ic) {
                                    constexpr int G = decltype(g_ic)::value;
                                    constexpr int K_IDX = addr<LKL>(E, F, G);
                                    float dk = dkl_signed[K_IDX];
                                    static_for<0, V_MAX + 1>([&](auto v_ic) {
                                        constexpr int V = decltype(v_ic)::value;
                                        constexpr int I_IDX = addr<LIJ>(T, U, V);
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

// Both directions contract a source density of order LSRC into a contiguous
// slice of the order-LDST output. Components are ordered by x, then y, then z.
// The kl phase is applied to the kl density on load or to the kl output below.
template<int LSRC, int LDST, int START, int LEN>
__device__ __forceinline__ static void contract_slice_f64(
    double (&out)[LEN], const double *dm, int stride,
    const double *B, double x, double y, double z)
{
    constexpr int M = LSRC + LDST;
    constexpr HermiteComponents<LDST> dst;
    constexpr int first_x = dst.xyz[START].x;
    constexpr int last_x = dst.xyz[START + LEN - 1].x;
    double cx_prev[M / 2 + 1] = {};
    double cx[M / 2 + 1] = {1.};

    // P and Q are the combined x and y orders. Keep them constant so
    // the compiler can size Bx and Bxy and resolve the density indices.
#pragma unroll
    for (int p = 1; p < first_x; ++p) eval_1d_hermite_next<M>(cx_prev, cx, x, p);
    static_for<first_x, LSRC + last_x + 1>([&](auto p) {
        constexpr int P = decltype(p)::value;
        if constexpr (P > 0) eval_1d_hermite_next<M>(cx_prev, cx, x, P);
        double Bx[M - P + 1];
#pragma unroll
        for (int n = 0; n <= M - P; ++n) {
            double sum = 0.;
#pragma unroll
            for (int a = 0; a <= P / 2; ++a) sum += cx[a] * B[P - a + n];
            Bx[n] = sum;
        }

        double cy_prev[M / 2 + 1] = {};
        double cy[M / 2 + 1] = {1.};
        static_for<0, M - P + 1>([&](auto q) {
            constexpr int Q = decltype(q)::value;
            constexpr int Z = M - P - Q;
            if constexpr (Q > 0) eval_1d_hermite_next<M>(cy_prev, cy, y, Q);
            double Bxy[Z + 1];
#pragma unroll
            for (int n = 0; n <= Z; ++n) {
                double sum = 0.;
#pragma unroll
                for (int b = 0; b <= Q / 2; ++b) sum += cy[b] * Bx[Q - b + n];
                Bxy[n] = sum;
            }

            // Generate R[P,Q,:] and consume it before advancing Q.
            double R[Z + 1];
            double cz_prev[M / 2 + 1] = {};
            double cz[M / 2 + 1] = {1.};
#pragma unroll
            for (int r = 0; r <= Z; ++r) {
                if (r > 0) eval_1d_hermite_next<M>(cz_prev, cz, z, r);
                double sum = 0.;
#pragma unroll
                for (int c = 0; c <= r / 2; ++c) sum += cz[c] * Bxy[r - c];
                R[r] = sum;
            }

            // Resolve the matching source x,y indices at compile time.
            static_for<0, LEN>([&](auto index) {
                constexpr int i = decltype(index)::value;
                constexpr Component d = dst.xyz[START + i];
                constexpr int t = P - d.x;
                constexpr int u = Q - d.y;
                if constexpr (t >= 0 && u >= 0 && t + u <= LSRC) {
#pragma unroll
                    for (int v = 0; v <= LSRC - t - u; ++v) {
                        out[i] += dm[addr<LSRC>(t, u, v) * stride] * R[v + d.z];
                    }
                }
            });
        });
    });
}

template<int LIJ, int LKL, int START, int LEN>
__device__ __forceinline__ static void pass1_slice_sep1d_f64(
    double *vj_kl_sh, int j, int vj_stride,
    const double *dij, int stride, const double *B, double x, double y, double z, int tx)
{
    double vkl[LEN] = {};
    contract_slice_f64<LIJ, LKL, START>(vkl, dij, stride, B, x, y, z);
    constexpr HermiteComponents<LKL> kl;
#pragma unroll
    for (int i = 0; i < LEN; ++i) {
        Component d = kl.xyz[START + i];
        if ((d.x + d.y + d.z) & 1) vkl[i] = -vkl[i];
    }
    double *out = vj_kl_sh + START * vj_stride + j;
    if constexpr (LEN <= 16) {
        sep_reduce_scatter_f64<LEN>(out, vj_stride, vkl, tx);
    } else {
        sep_reduce_scatter_f64<16>(out, vj_stride, vkl, tx);
        sep_reduce_scatter_f64<LEN - 16>(out + 16 * vj_stride, vj_stride, vkl + 16, tx);
    }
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
