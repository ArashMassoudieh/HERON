/* Sequential loops of the reservoir-network model (forward step and adjoint
 * sweep), for speed. Mirrors the pure-Python reference in model.py exactly;
 * model.py checks the two against each other.
 * Build: gcc -O3 -shared -fPIC -o libcore.so core.c -lm */
#include <math.h>

static inline double sp(double z) { return z > 0 ? z + log1p(exp(-z)) : log1p(exp(z)); }
static inline double sig(double z) { return 0.5 * (1.0 + tanh(0.5 * z)); }

/* flux of edge e at storage s: value and derivative */
static void flux(int e, double s, double pet, int H, const double *al, const double *be,
                 const double *bb, const double *p0, const int *issp, const int *iset,
                 double sref, double qref, double *f, double *df) {
    double x = s / sref, g = 0, gx = 0;
    for (int k = 0; k < H; k++) {
        int j = e * H + k;
        double z = be[j] * x + bb[j];
        if (issp[k]) { g += al[j] * (sp(z) - p0[j]); gx += al[j] * be[j] * sig(z); }
        else { double t = tanh(z); g += al[j] * (t - p0[j]); gx += al[j] * be[j] * (1 - t * t); }
    }
    if (iset[e]) { double t = tanh(g); *f = pet * t; *df = pet * (1 - t * t) * gx / sref; }
    else { *f = qref * g; *df = qref * gx / sref; }
}

/* scheme: 1 implicit, 0 explicit. S has (T+1)*N entries, S[0..N-1] preset.
 * cyclic: some internal edge runs back to a lower index; the sweep is then repeated
 * (nonlinear Gauss-Seidel from zero storage) until no storage changes by more than
 * swtol * max(1, S). */
int simulate(int T, int N, int E, int H, const double *bvec, const double *P, const double *PET, double dt,
             double sref, double qref, const int *src, const int *dst, const int *iset,
             const double *al, const double *be, const double *bb, const double *p0,
             const int *issp, int scheme, double tol, int cyclic, int maxsw, double swtol, double *S) {
    double Fcur[64], prev[64];
    if (E > 64 || N > 64) return -1;
    for (int n = 0; n < T; n++) {
        const double *Sn = S + n * N; double *Sn1 = S + (n + 1) * N;
        double p = P[n], pet = PET[n];
        if (scheme == 1) {
          for (int e = 0; e < E; e++) Fcur[e] = 0;
          for (int i = 0; i < N; i++) prev[i] = 0;
          for (int sw = 0; sw < (cyclic ? maxsw : 1); sw++) {
            for (int i = 0; i < N; i++) {
                double inflow = bvec[i] * p;
                for (int e = 0; e < E; e++) if (dst[e] == i) inflow += Fcur[e];
                double r = Sn[i] + dt * inflow, s;
                if (r <= 0) s = 0;
                else {
                    double lo = 0, hi = r, tl = tol * (r > 1 ? r : 1);
                    s = Sn[i]; if (s < lo) s = lo; if (s > hi) s = hi;
                    for (int it = 0; it < 100; it++) {
                        double G = s - r, dG = 1, f, df;
                        for (int e = 0; e < E; e++) if (src[e] == i) {
                            flux(e, s, pet, H, al, be, bb, p0, issp, iset, sref, qref, &f, &df);
                            G += dt * f; dG += dt * df; }
                        if (fabs(G) < tl) break;
                        if (G > 0) hi = s; else lo = s;
                        double sn = s - G / dG;
                        if (!(sn > lo && sn < hi)) sn = 0.5 * (lo + hi);
                        if (fabs(sn - s) < 1e-15 * (s > 1 ? s : 1)) { s = sn; break; }
                        s = sn;
                    }
                }
                Sn1[i] = s;
                for (int e = 0; e < E; e++) if (src[e] == i) {
                    double f, df; flux(e, s, pet, H, al, be, bb, p0, issp, iset, sref, qref, &f, &df); Fcur[e] = f; }
            }
            if (cyclic) {
                int done = 1;
                for (int i = 0; i < N; i++) {
                    if (fabs(Sn1[i] - prev[i]) > swtol * (Sn1[i] > 1 ? Sn1[i] : 1)) done = 0;
                    prev[i] = Sn1[i];
                }
                if (done) break;
            }
          }
        } else {
            for (int i = 0; i < N; i++) Sn1[i] = Sn[i];
            for (int i = 0; i < N; i++) Sn1[i] += dt * p * bvec[i];
            for (int e = 0; e < E; e++) {
                double f, df; flux(e, Sn[src[e]], pet, H, al, be, bb, p0, issp, iset, sref, qref, &f, &df);
                Sn1[src[e]] -= dt * f; if (dst[e] >= 0) Sn1[dst[e]] += dt * f;
            }
        }
    }
    return 0;
}

/* adjoint sweep. d = dF/dS (T*E), lS (T*N). lam (T*N) output. */
void adjoint(int T, int N, int E, const int *src, const int *dst, double dt, int scheme, int cyclic,
             const double *d, const double *lS, double *lam) {
    double nxt[64] = {0}, cur[64], M[64 * 64];
    for (int n = T - 1; n >= 0; n--) {
        const double *dn = d + n * E;
        if (scheme == 1 && cyclic) {
            /* M = J^T, J = I - dt A D: row-diagonally dominant, so no pivoting is needed */
            for (int i = 0; i < N * N; i++) M[i] = 0;
            for (int i = 0; i < N; i++) { M[i * N + i] = 1; cur[i] = lS[n * N + i] + nxt[i]; }
            for (int e = 0; e < E; e++) {
                M[src[e] * N + src[e]] += dt * dn[e];
                if (dst[e] >= 0) M[src[e] * N + dst[e]] -= dt * dn[e];
            }
            for (int k = 0; k < N; k++)
                for (int i = k + 1; i < N; i++) {
                    double f = M[i * N + k] / M[k * N + k];
                    if (f == 0) continue;
                    for (int j = k; j < N; j++) M[i * N + j] -= f * M[k * N + j];
                    cur[i] -= f * cur[k];
                }
            for (int i = N - 1; i >= 0; i--) {
                double acc = cur[i];
                for (int j = i + 1; j < N; j++) acc -= M[i * N + j] * cur[j];
                cur[i] = acc / M[i * N + i];
            }
            for (int i = 0; i < N; i++) { lam[n * N + i] = cur[i]; nxt[i] = cur[i]; }
        } else if (scheme == 1) {
            for (int i = N - 1; i >= 0; i--) {
                double diag = 1, acc = lS[n * N + i] + nxt[i];
                for (int e = 0; e < E; e++) if (src[e] == i) {
                    diag += dt * dn[e];
                    if (dst[e] >= 0) acc += dt * dn[e] * cur[dst[e]];
                }
                cur[i] = acc / diag;
            }
            for (int i = 0; i < N; i++) { lam[n * N + i] = cur[i]; nxt[i] = cur[i]; }
        } else {
            for (int i = 0; i < N; i++) { lam[n * N + i] = nxt[i]; cur[i] = lS[n * N + i] + nxt[i]; }
            for (int e = 0; e < E; e++) {
                double gj = dst[e] >= 0 ? nxt[dst[e]] : 0.0;
                cur[src[e]] += dt * dn[e] * (gj - nxt[src[e]]);
            }
            for (int i = 0; i < N; i++) nxt[i] = cur[i];
        }
    }
}
