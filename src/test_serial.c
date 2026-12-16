/* Teste de correcao da FFT serial contra a DFT ingenua O(n^2). */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "fft.h"

int main(void)
{
    int fail = 0;
    srand(12345);
    for (int n = 1; n <= 2048; n <<= 1) {
        cplx *x = malloc(n * sizeof(cplx)), *y = malloc(n * sizeof(cplx)), *r = malloc(n * sizeof(cplx));
        for (int i = 0; i < n; i++)
            x[i] = (rand() / (double)RAND_MAX - 0.5) + I * (rand() / (double)RAND_MAX - 0.5);
        for (int i = 0; i < n; i++) y[i] = x[i];
        fft_plan *p = fft_plan_create(n);
        fft_exec(p, y);
        dft_naive(x, r, n);
        double e = 0, s = 0;
        for (int i = 0; i < n; i++) { e = fmax(e, cabs(y[i] - r[i])); s = fmax(s, cabs(r[i])); }
        double rel = e / (s > 0 ? s : 1);
        printf("n=%5d  erro relativo max = %.3e  %s\n", n, rel, rel < 1e-12 ? "OK" : "FALHA");
        if (rel >= 1e-12) fail = 1;
        fft_plan_destroy(p); free(x); free(y); free(r);
    }
    printf(fail ? "TESTE SERIAL: FALHA\n" : "TESTE SERIAL: PASS\n");
    return fail;
}
