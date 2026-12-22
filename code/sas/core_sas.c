/* Age-ranked storage and tracer transport on a HERON reservoir network:
 * forward step (implicit, one safeguarded Newton solve per age bin) and its
 * discrete adjoint for the gradient with respect to the SAS parameters.
 *
 * The flow (end-of-step storages S and step fluxes F) is given; ages do not
 * feed back on it.  Internal edges must run from a lower to a higher
 * reservoir index (acyclic network), so one sweep per step is exact.
 *
 * Age bins have the width h of the model step; bin K-1 lumps all water older
 * than (K-1) h.  State per reservoir i:
 *   s[i][k]  cumulative age-ranked storage, volume younger than (k+1) h
 *            (s[i][K-1] = S_i), and
 *   dm[r][i][k]  solute (tracer r) mass in bin k.
 * Implicit step, per reservoir in index order and per bin k:
 *   s_k + h sum_{e out} F_e Om_e(s_k / S_i) = shift(s^n)_k + h b_i P
 *                                            + h sum_{e in} F_e Om_e(s_src,k / S_src)
 * then per bin j (non-cumulative, Delta = difference over k):
 *   c_j = [ shift(dm^n)_j + h b_i P C_P [j == 0] + sum_{e in} kap_e h F_e dOm_e,j c_src,j ]
 *         / [ ds_j + h sum_{e out} kap_e F_e dOm_e,j ],     dm_j = c_j ds_j.
 * kap_e = 1 moves the tracer with the water, kap_e = 0 leaves it behind (chloride under ET); values in
 * between leave the fraction 1 - kap_e behind.  Passive storage (a mixing volume W0_i that no flux law
 * sees) is handled by the caller: run the ages on S_i + W0_i.
 *
 * SAS families (kind per edge):
 *   0 learned:  Om(u) = g(u) / g(1),  g = HERON monotone network with H units
 *               (params [a(H), w(H), b(H)], first (H+1)/2 softplus units, rest tanh)
 *   1 power:    Om(u) = u^k,  k = exp(p)   (one parameter)
 *   2 uniform:  Om(u) = u                 (no parameters)
 *   3 young:    Om(u) = 1 - (1 - u)^k, k = exp(p)  (young preference with bounded density k at u = 0)
 *   4 gamma:    Om(u) = P(a, u/th) / P(a, 1/th),  P = regularized lower incomplete gamma function,
 *               a = exp(p0), th = exp(p1)  (two parameters; the a-derivative of P is a central difference)
 * Build: gcc -O3 -shared -fPIC -o libsas.so core_sas.c -lm
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define MAXE 32
#define MAXH 32
#define TINY 1e-300

static inline double sp(double z) { return z > 0 ? z + log1p(exp(-z)) : log1p(exp(z)); }
static inline double sig(double z) { return 0.5 * (1.0 + tanh(0.5 * z)); }

typedef struct {
    int kind, H, np;
    double al[MAXH], be[MAXH], bb[MAXH], p0[MAXH], dp0[MAXH], sa[MAXH], sw[MAXH];
    double g1, g1th[3 * MAXH];
    double k;   /* power exponent */
    double a, th, lg, da, lgp, lgm, B, dBa, dBth;   /* gamma */
} Sas;

/* regularized lower incomplete gamma function; lg = lgamma(a) */
static double gam_p(double a, double x, double lg) {
    if (x <= 0) return 0;
    double pre = exp(a * log(x) - x - lg);
    if (x < a + 1) {
        double ap = a, del = 1 / a, sum = del;
        for (int n = 0; n < 2000; n++) { ap += 1; del *= x / ap; sum += del; if (del < sum * 1e-17) break; }
        return sum * pre;
    }
    double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
    for (int n = 1; n < 2000; n++) {
        double an = -n * (n - a); b += 2;
        d = an * d + b; if (fabs(d) < 1e-300) d = 1e-300;
        c = b + an / c; if (fabs(c) < 1e-300) c = 1e-300;
        d = 1 / d; double de = d * c; h *= de;
        if (fabs(de - 1) < 1e-16) break;
    }
    return 1 - pre * h;
}
static inline double gam_d(double a, double x, double lg) { return x > 0 ? exp((a - 1) * log(x) - x - lg) : 0; }

static void sas_setup(Sas *o, int kind, int H, const double *par) {
    o->kind = kind; o->H = H;
    if (kind == 0) {
        o->np = 3 * H;
        o->g1 = 0;
        for (int q = 0; q < H; q++) {
            double a = par[q], w = par[H + q], b = par[2 * H + q];
            int isp = q < (H + 1) / 2;
            o->al[q] = sp(a); o->be[q] = sp(w); o->bb[q] = b;
            o->sa[q] = sig(a); o->sw[q] = sig(w);
            o->p0[q] = isp ? sp(b) : tanh(b);
            o->dp0[q] = isp ? sig(b) : 1 - tanh(b) * tanh(b);
            double z = o->be[q] + b;
            double ph = isp ? sp(z) : tanh(z), dph = isp ? sig(z) : 1 - tanh(z) * tanh(z);
            o->g1 += o->al[q] * (ph - o->p0[q]);
            o->g1th[q] = (ph - o->p0[q]) * o->sa[q];
            o->g1th[H + q] = o->al[q] * dph * 1.0 * o->sw[q];
            o->g1th[2 * H + q] = o->al[q] * (dph - o->dp0[q]);
        }
    } else if (kind == 4) {
        o->np = 2; o->a = exp(par[0]); o->th = exp(par[1]);
        o->da = 1e-5 * o->a;
        o->lg = lgamma(o->a); o->lgp = lgamma(o->a + o->da); o->lgm = lgamma(o->a - o->da);
        double x = 1 / o->th;
        o->B = gam_p(o->a, x, o->lg);
        o->dBa = o->a * (gam_p(o->a + o->da, x, o->lgp) - gam_p(o->a - o->da, x, o->lgm)) / (2 * o->da);
        o->dBth = -gam_d(o->a, x, o->lg) * x;
    } else if (kind == 1 || kind == 3) { o->np = 1; o->k = exp(par[0]); }
    else o->np = 0;
}

/* value and du-derivative */
static inline void sas_eval(const Sas *o, double u, double *v, double *dv) {
    if (u < 0) u = 0;
    if (u > 1) u = 1;
    if (o->kind == 0) {
        double g = 0, gx = 0;
        for (int q = 0; q < o->H; q++) {
            double z = o->be[q] * u + o->bb[q];
            if (q < (o->H + 1) / 2) { g += o->al[q] * (sp(z) - o->p0[q]); gx += o->al[q] * o->be[q] * sig(z); }
            else { double t = tanh(z); g += o->al[q] * (t - o->p0[q]); gx += o->al[q] * o->be[q] * (1 - t * t); }
        }
        *v = g / o->g1; *dv = gx / o->g1;
    } else if (o->kind == 1) {
        double ue = u > 1e-14 ? u : 1e-14;
        *v = pow(u, o->k); *dv = o->k * pow(ue, o->k - 1);
    } else if (o->kind == 3) {
        double w = 1 - u, we = w > 1e-14 ? w : 1e-14;
        *v = 1 - pow(w, o->k); *dv = o->k * pow(we, o->k - 1);
    } else if (o->kind == 4) {
        double ue = u > 1e-14 ? u : 1e-14;
        *v = gam_p(o->a, u / o->th, o->lg) / o->B; *dv = gam_d(o->a, ue / o->th, o->lg) / (o->th * o->B);
    } else { *v = u; *dv = 1; }
}

/* parameter gradient of Om at u, accumulated with weight wgt into out[np] */
static inline void sas_grad(const Sas *o, double u, double wgt, double *out) {
    if (wgt == 0) return;
    if (u < 0) u = 0;
    if (u > 1) u = 1;
    if (o->kind == 0) {
        int H = o->H;
        double g = 0, gth[3 * MAXH];
        for (int q = 0; q < H; q++) {
            int isp = q < (H + 1) / 2;
            double z = o->be[q] * u + o->bb[q];
            double ph = isp ? sp(z) : tanh(z), dph = isp ? sig(z) : 1 - tanh(z) * tanh(z);
            g += o->al[q] * (ph - o->p0[q]);
            gth[q] = (ph - o->p0[q]) * o->sa[q];
            gth[H + q] = o->al[q] * dph * u * o->sw[q];
            gth[2 * H + q] = o->al[q] * (dph - o->dp0[q]);
        }
        double Om = g / o->g1;
        for (int p = 0; p < 3 * H; p++) out[p] += wgt * (gth[p] - Om * o->g1th[p]) / o->g1;
    } else if (o->kind == 1) {
        if (u > 0) out[0] += wgt * o->k * pow(u, o->k) * log(u);
    } else if (o->kind == 3) {
        double w = 1 - u;
        if (w > 0) out[0] -= wgt * o->k * pow(w, o->k) * log(w);
    } else if (o->kind == 4 && u > 0) {
        double x = u / o->th, Om = gam_p(o->a, x, o->lg) / o->B;
        double dAa = o->a * (gam_p(o->a + o->da, x, o->lgp) - gam_p(o->a - o->da, x, o->lgm)) / (2 * o->da);
        out[0] += wgt * (dAa - Om * o->dBa) / o->B;
        out[1] += wgt * (-gam_d(o->a, x, o->lg) * x - Om * o->dBth) / o->B;
    }
}

/* -------------------------------------------------------------------------- */
typedef struct {
    int T, N, E, K, R;
    double h;
    const int *src, *dst, *isout;
    const double *kap;        /* E*R */
    Sas sas[MAXE];
    int poff[MAXE];
} Net;

static void net_setup(Net *m, int T, int N, int E, int K, int R, double h, const int *src, const int *dst,
                      const int *isout, const double *kap, const int *kind, int H, const double *par, const int *poff) {
    m->T = T; m->N = N; m->E = E; m->K = K; m->R = R; m->h = h;
    m->src = src; m->dst = dst; m->isout = isout; m->kap = kap;
    for (int e = 0; e < E; e++) { m->poff[e] = poff[e]; sas_setup(&m->sas[e], kind[e], H, par + poff[e]); }
}

/* index helpers: state arrays hold (T+1) slots when stored, else 2 */
#define SIDX(slot, i, k) (((size_t)(slot) * m->N + (i)) * m->K + (k))
#define MIDX(slot, r, i, k) ((((size_t)(slot) * m->R + (r)) * m->N + (i)) * m->K + (k))

static double solve_bin(const Net *m, int i, double a, double Si, const double *Fn, double s_guess) {
    if (a <= 0) return 0;
    double lo = 0, hi = a, s = s_guess;
    if (!(s > lo && s < hi)) s = 0.5 * a;
    double tl = 4e-16 * (a > 1 ? a : 1);
    for (int it = 0; it < 100; it++) {
        double G = s - a, dG = 1;
        for (int e = 0; e < m->E; e++) if (m->src[e] == i) {
            double v, dv; sas_eval(&m->sas[e], s / Si, &v, &dv);
            G += m->h * Fn[e] * v; dG += m->h * Fn[e] * dv / Si;
        }
        if (fabs(G) < tl) break;
        if (G > 0) hi = s; else lo = s;
        double sn = s - G / dG;
        if (!(sn > lo && sn < hi)) sn = 0.5 * (lo + hi);
        if (fabs(sn - s) < 2e-16 * (s > 1 ? s : 1)) { s = sn; break; }
        s = sn;
    }
    return s;
}

/* Forward run.
 * P[T], b[N], S[(T+1)*N] storages (S[0..N-1] initial), F[T*E] step fluxes, CP[T*R] rain concentration,
 * c0[R*N] concentration of the initial (lumped, old) water.
 * store: 1 -> s_all has (T+1)*N*K and dm_all, c_all have (T+1)*R*N*K entries; 0 -> 2 slots each.
 * Outputs: Cout[T*R] flux-weighted outlet concentration (0 when Q = 0),
 *          Cflux[T*E*R] concentration of each flux (may be NULL). */
int sas_forward(int T, int N, int E, int K, int R, double h, const int *src, const int *dst, const int *isout,
                const double *kap, const int *kind, int H, const double *par, const int *poff,
                const double *P, const double *b, const double *S, const double *F, const double *CP,
                const double *c0, int store, double *s_all, double *dm_all, double *c_all,
                double *Cout, double *Cflux) {
    if (E > MAXE || H > MAXH) return -1;
    Net net, *m = &net;
    net_setup(m, T, N, E, K, R, h, src, dst, isout, kap, kind, H, par, poff);
    double *Om = malloc(sizeof(double) * E * K), *a = malloc(sizeof(double) * K);
    double *num = malloc(sizeof(double) * K);
    /* initial state: all water in the lumped bin */
    for (int i = 0; i < N; i++) {
        for (int k = 0; k < K; k++) s_all[SIDX(0, i, k)] = 0;
        s_all[SIDX(0, i, K - 1)] = S[i];
        for (int r = 0; r < R; r++) {
            for (int k = 0; k < K; k++) { dm_all[MIDX(0, r, i, k)] = 0; c_all[MIDX(0, r, i, k)] = 0; }
            dm_all[MIDX(0, r, i, K - 1)] = c0[r * N + i] * S[i];
            c_all[MIDX(0, r, i, K - 1)] = c0[r * N + i];
        }
    }
    for (int n = 0; n < T; n++) {
        int po = store ? n : n % 2, pn = store ? n + 1 : (n + 1) % 2;
        const double *Fn = F + (size_t)n * E, *Sn1 = S + (size_t)(n + 1) * N;
        for (int i = 0; i < N; i++) {
            double Si = Sn1[i] > 1e-12 ? Sn1[i] : 1e-12;
            for (int k = 0; k < K; k++) {
                double sh = (k == 0) ? 0 : (k == K - 1 ? s_all[SIDX(po, i, K - 1)] : s_all[SIDX(po, i, k - 1)]);
                a[k] = sh + h * b[i] * P[n];
            }
            for (int e = 0; e < E; e++) if (dst[e] == i)
                for (int k = 0; k < K; k++) a[k] += h * Fn[e] * Om[e * K + k];
            double hF = 0;
            for (int e = 0; e < E; e++) if (src[e] == i) hF += h * Fn[e];
            for (int k = 0; k < K; k++) {
                double s = solve_bin(m, i, a[k], Si, Fn, a[k] / (1 + hF / Si));
                s_all[SIDX(pn, i, k)] = s;
            }
            for (int e = 0; e < E; e++) if (src[e] == i)
                for (int k = 0; k < K; k++) {
                    double v, dv; sas_eval(&m->sas[e], s_all[SIDX(pn, i, k)] / Si, &v, &dv); Om[e * K + k] = v;
                }
        }
        /* tracers */
        for (int r = 0; r < R; r++) {
            for (int i = 0; i < N; i++) {
                for (int j = 0; j < K; j++) {
                    double sh;
                    if (j == 0) sh = 0;
                    else if (j < K - 1) sh = dm_all[MIDX(po, r, i, j - 1)];
                    else sh = dm_all[MIDX(po, r, i, K - 2)] + dm_all[MIDX(po, r, i, K - 1)];
                    num[j] = sh + (j == 0 ? h * b[i] * P[n] * CP[n * R + r] : 0);
                }
                for (int e = 0; e < E; e++) if (dst[e] == i) {
                    double w = kap[e * R + r] * h * Fn[e];
                    if (w == 0) continue;
                    int q = src[e];
                    for (int j = 0; j < K; j++) {
                        double dO = Om[e * K + j] - (j ? Om[e * K + j - 1] : 0);
                        num[j] += w * dO * c_all[MIDX(pn, r, q, j)];
                    }
                }
                for (int j = 0; j < K; j++) {
                    double ds = s_all[SIDX(pn, i, j)] - (j ? s_all[SIDX(pn, i, j - 1)] : 0);
                    double D = ds;
                    for (int e = 0; e < E; e++) if (src[e] == i) {
                        double dO = Om[e * K + j] - (j ? Om[e * K + j - 1] : 0);
                        D += kap[e * R + r] * h * Fn[e] * dO;
                    }
                    double c = D > TINY ? num[j] / D : 0;
                    c_all[MIDX(pn, r, i, j)] = c;
                    dm_all[MIDX(pn, r, i, j)] = c * ds;
                }
            }
            double Q = 0, M = 0;
            for (int e = 0; e < E; e++) {
                double Ce = 0;
                for (int j = 0; j < K; j++) {
                    double dO = Om[e * K + j] - (j ? Om[e * K + j - 1] : 0);
                    Ce += dO * c_all[MIDX(pn, r, src[e], j)];
                }
                if (Cflux) Cflux[((size_t)n * E + e) * R + r] = Ce;
                if (isout[e]) { Q += Fn[e]; M += Fn[e] * Ce; }
            }
            Cout[n * R + r] = Q > 0 ? M / Q : 0;
        }
    }
    free(Om); free(a); free(num);
    return 0;
}

/* Adjoint: given the stored forward states and dL/dCout[T*R], returns dL/dpar (grad, length = total params),
 * and, when the pointers are not NULL, dL/dS (Sbar[(T+1)*N], the storages the ages were run on, initial
 * one included) and dL/dkap (kbar[E*R]).  Sbar gives the gradient for passive storage W0_i (ages run on
 * S_i + W0_i: dL/dW0_i = sum_n Sbar[n][i]) and is the tracer source term for a joint flow-tracer adjoint. */
int sas_adjoint(int T, int N, int E, int K, int R, double h, const int *src, const int *dst, const int *isout,
                const double *kap, const int *kind, int H, const double *par, const int *poff,
                const double *P, const double *b, const double *S, const double *F,
                const double *s_all, const double *c_all, const double *gC, double *grad,
                double *Sbar, double *kbar) {
    if (E > MAXE || H > MAXH) return -1;
    Net net, *m = &net;
    net_setup(m, T, N, E, K, R, h, src, dst, isout, kap, kind, H, par, poff);
    size_t NK = (size_t)N * K, RNK = (size_t)R * N * K;
    double *As = calloc(NK, sizeof(double)), *Asp = calloc(NK, sizeof(double));
    double *Adm = calloc(RNK, sizeof(double)), *Admp = calloc(RNK, sizeof(double));
    double *sbar = malloc(sizeof(double) * NK), *dsbar = malloc(sizeof(double) * NK);
    double *cbar = malloc(sizeof(double) * RNK);
    double *Om = malloc(sizeof(double) * E * K), *dOm = malloc(sizeof(double) * E * K);
    double *Ombar = malloc(sizeof(double) * E * K), *dOmbar = malloc(sizeof(double) * E * K);
    double *abar = malloc(sizeof(double) * K);
    for (int n = T - 1; n >= 0; n--) {
        int pn = n + 1;
        const double *Fn = F + (size_t)n * E, *Sn1 = S + (size_t)(n + 1) * N;
        /* recompute Om and its u-derivative at the end-of-step state */
        for (int e = 0; e < E; e++) {
            int i = src[e];
            double Si = Sn1[i] > 1e-12 ? Sn1[i] : 1e-12;
            for (int k = 0; k < K; k++) {
                double v, dv; sas_eval(&m->sas[e], s_all[SIDX(pn, i, k)] / Si, &v, &dv);
                Om[e * K + k] = v; dOm[e * K + k] = dv;
            }
        }
        memcpy(sbar, As, sizeof(double) * NK);
        memset(dsbar, 0, sizeof(double) * NK);
        memset(cbar, 0, sizeof(double) * RNK);
        memset(Ombar, 0, sizeof(double) * E * K);
        memset(dOmbar, 0, sizeof(double) * E * K);
        memset(Asp, 0, sizeof(double) * NK);
        memset(Admp, 0, sizeof(double) * RNK);
        /* outlet concentration */
        double Q = 0;
        for (int e = 0; e < E; e++) if (isout[e]) Q += Fn[e];
        for (int r = 0; r < R; r++) {
            double g = Q > 0 ? gC[n * R + r] / Q : 0;
            if (g == 0) continue;
            for (int e = 0; e < E; e++) if (isout[e]) {
                int i = src[e];
                for (int j = 0; j < K; j++) {
                    double dO = Om[e * K + j] - (j ? Om[e * K + j - 1] : 0);
                    cbar[MIDX(0, r, i, j)] += g * Fn[e] * dO;
                    dOmbar[e * K + j] += g * Fn[e] * c_all[MIDX(pn, r, i, j)];
                }
            }
        }
        /* tracers, reservoirs in reverse order */
        for (int r = 0; r < R; r++) {
            for (int i = N - 1; i >= 0; i--) {
                for (int j = 0; j < K; j++) {
                    double ds = s_all[SIDX(pn, i, j)] - (j ? s_all[SIDX(pn, i, j - 1)] : 0);
                    double c = c_all[MIDX(pn, r, i, j)];
                    double dmb = Adm[MIDX(0, r, i, j)];
                    double cb = cbar[MIDX(0, r, i, j)] + dmb * ds;
                    dsbar[i * K + j] += dmb * c;
                    double D = ds;
                    for (int e = 0; e < E; e++) if (src[e] == i) {
                        double dO = Om[e * K + j] - (j ? Om[e * K + j - 1] : 0);
                        D += kap[e * R + r] * h * Fn[e] * dO;
                    }
                    if (!(D > TINY)) continue;
                    double Nb = cb / D, Db = -cb * c / D;
                    dsbar[i * K + j] += Db;
                    for (int e = 0; e < E; e++) if (src[e] == i) {
                        dOmbar[e * K + j] += Db * kap[e * R + r] * h * Fn[e];
                        if (kbar) {
                            double dO = Om[e * K + j] - (j ? Om[e * K + j - 1] : 0);
                            kbar[e * R + r] += Db * h * Fn[e] * dO;
                        }
                    }
                    /* shift of the previous masses */
                    if (j >= 1 && j < K - 1) Admp[MIDX(0, r, i, j - 1)] += Nb;
                    else if (j == K - 1) { Admp[MIDX(0, r, i, K - 2)] += Nb; Admp[MIDX(0, r, i, K - 1)] += Nb; }
                    for (int e = 0; e < E; e++) if (dst[e] == i) {
                        double w = kap[e * R + r] * h * Fn[e];
                        int q = src[e];
                        double dO = Om[e * K + j] - (j ? Om[e * K + j - 1] : 0);
                        if (kbar) kbar[e * R + r] += Nb * h * Fn[e] * dO * c_all[MIDX(pn, r, q, j)];
                        if (w == 0) continue;
                        dOmbar[e * K + j] += Nb * w * c_all[MIDX(pn, r, q, j)];
                        cbar[MIDX(0, r, q, j)] += Nb * w * dO;
                    }
                }
            }
        }
        /* age-ranked storage, reservoirs in reverse order */
        for (int i = N - 1; i >= 0; i--) {
            double Si = Sn1[i] > 1e-12 ? Sn1[i] : 1e-12;
            /* Delta s -> s */
            for (int k = 0; k < K; k++)
                sbar[i * K + k] += dsbar[i * K + k] - (k + 1 < K ? dsbar[i * K + k + 1] : 0);
            for (int e = 0; e < E; e++) if (src[e] == i) {
                for (int k = 0; k < K; k++) {
                    double ob = Ombar[e * K + k] + dOmbar[e * K + k] - (k + 1 < K ? dOmbar[e * K + k + 1] : 0);
                    double u = s_all[SIDX(pn, i, k)] / Si;
                    sbar[i * K + k] += ob * dOm[e * K + k] / Si;
                    if (Sbar) Sbar[(size_t)(n + 1) * N + i] -= ob * dOm[e * K + k] * u / Si;
                    sas_grad(&m->sas[e], u, ob, grad + poff[e]);
                }
            }
            /* implicit solve */
            for (int k = 0; k < K; k++) {
                double Rs = 1;
                for (int e = 0; e < E; e++) if (src[e] == i) Rs += h * Fn[e] * dOm[e * K + k] / Si;
                abar[k] = sbar[i * K + k] / Rs;
            }
            for (int e = 0; e < E; e++) if (src[e] == i)
                for (int k = 0; k < K; k++) {
                    double u = s_all[SIDX(pn, i, k)] / Si;
                    sas_grad(&m->sas[e], u, -abar[k] * h * Fn[e], grad + poff[e]);
                    if (Sbar) Sbar[(size_t)(n + 1) * N + i] += abar[k] * h * Fn[e] * dOm[e * K + k] * u / Si;
                }
            for (int k = 1; k < K; k++) {
                if (k < K - 1) Asp[i * K + k - 1] += abar[k];
                else Asp[i * K + K - 1] += abar[k];
            }
            for (int e = 0; e < E; e++) if (dst[e] == i)
                for (int k = 0; k < K; k++) Ombar[e * K + k] += abar[k] * h * Fn[e];
        }
        double *t;
        t = As; As = Asp; Asp = t;
        t = Adm; Adm = Admp; Admp = t;
    }
    /* initial state: s[K-1] = S0, dm[K-1] = c0 S0 */
    if (Sbar)
        for (int i = 0; i < N; i++) {
            Sbar[i] += As[i * K + K - 1];
            for (int r = 0; r < R; r++) Sbar[i] += Adm[MIDX(0, r, i, K - 1)] * c_all[MIDX(0, r, i, K - 1)];
        }
    free(As); free(Asp); free(Adm); free(Admp); free(sbar); free(dsbar); free(cbar);
    free(Om); free(dOm); free(Ombar); free(dOmbar); free(abar);
    return 0;
}
