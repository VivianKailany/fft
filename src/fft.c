#include <stdlib.h>
#include <math.h>
#include "fft.h"

fft_plan *fft_plan_create(int n)
{
    fft_plan *p = malloc(sizeof *p);
    p->n   = n;
    p->rev = malloc((size_t)n * sizeof(int));
    p->tw  = malloc((size_t)(n > 1 ? n / 2 : 1) * sizeof(cplx));
    p->rev[0] = 0;
    for (int i = 1; i < n; i++)
        p->rev[i] = (p->rev[i >> 1] >> 1) | ((i & 1) ? (n >> 1) : 0);
    for (int k = 0; k < n / 2; k++) {
        double a = FFT_SIGN * 2.0 * M_PI * (double)k / (double)n;
        p->tw[k] = cos(a) + I * sin(a);
    }
    return p;
}

void fft_plan_destroy(fft_plan *p)
{
    if (!p) return;
    free(p->rev); free(p->tw); free(p);
}

/* Cooley-Tukey iterativo (decimacao no tempo). Faz a permutacao de bit
 * reversal na ENTRADA, de modo que a saida fica em ordem natural.
 * (O Algoritmo 13.2 do livro e a versao "unordered": equivale a esta
 * sem o reordenamento.) Cada um dos log n estagios combina pares cujos
 * indices diferem em 1 bit, como na Fig. 13.2. */
void fft_exec(const fft_plan *p, cplx *x)
{
    const int n = p->n;
    for (int i = 0; i < n; i++) {
        int j = p->rev[i];
        if (j > i) { cplx t = x[i]; x[i] = x[j]; x[j] = t; }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1, step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; j++) {
                cplx w = p->tw[j * step];
                cplx u = x[i + j];
                cplx v = x[i + j + half] * w;
                x[i + j]        = u + v;
                x[i + j + half] = u - v;
            }
        }
    }
}

void dft_naive(const cplx *in, cplx *out, int n)
{
    for (int i = 0; i < n; i++) {
        cplx s = 0;
        for (int k = 0; k < n; k++) {
            long long m = ((long long)i * k) % n;
            double a = FFT_SIGN * 2.0 * M_PI * (double)m / (double)n;
            s += in[k] * (cos(a) + I * sin(a));
        }
        out[i] = s;
    }
}
