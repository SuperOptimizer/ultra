#include "ws.h"

#define WS(T, FWD, BWD)                                                                                                     \
    static void FWD##_stats(const T *w, size_t N, double *mu, double *is)                                                     \
    {                                                                                                                         \
        double m = 0, v = 0;                                                                                                  \
        for (size_t i = 0; i < N; i++) m += (double)w[i];                                                                     \
        m /= (double)N;                                                                                                       \
        for (size_t i = 0; i < N; i++) v += ((double)w[i] - m) * ((double)w[i] - m);                                          \
        *mu = m;                                                                                                              \
        *is = 1 / sqrt(v / (double)N);                                                                                        \
    }                                                                                                                         \
    void FWD(const T *w, size_t N, double a, T *wp)                                                                           \
    {                                                                                                                         \
        double mu, is;                                                                                                        \
        FWD##_stats(w, N, &mu, &is);                                                                                          \
        for (size_t i = 0; i < N; i++) wp[i] = (T)(a * (((double)w[i] - mu) * is));                                          \
    }                                                                                                                         \
    double BWD(const T *w, size_t N, double a, const T *dwp, T *dw)                                                           \
    {                                                                                                                         \
        double mu, is, sd = 0, sdh = 0;                                                                                       \
        FWD##_stats(w, N, &mu, &is);                                                                                          \
        for (size_t i = 0; i < N; i++) { sd += (double)dwp[i]; sdh += (double)dwp[i] * (((double)w[i] - mu) * is); }         \
        const double md = a * sd / (double)N, mdh = a * sdh / (double)N;                                                      \
        for (size_t i = 0; i < N; i++) {                                                                                      \
            const double h = ((double)w[i] - mu) * is;                                                                        \
            dw[i] = (T)((a * (double)dwp[i] - md - h * mdh) * is);                                                            \
        }                                                                                                                     \
        return sdh;                                                                                                           \
    }
WS(float, ws_fwd, ws_bwd)
WS(double, ws_fwd_d, ws_bwd_d)
