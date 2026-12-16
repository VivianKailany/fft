/* fft.h - FFT serial iterativa radix-2
 * Referencia: Cap. 13.1, Algoritmo 13.2 de Grama et al. (2003).
 * Convencao do livro: omega = exp(+2*pi*i/n)  =>  FFT_SIGN = +1.
 * fft_exec faz bit-reversal na entrada e produz saida em ordem natural.
 * dft_naive e a referencia O(n^2) usada apenas em testes de corretude. */
#ifndef FFT_H
#define FFT_H
#include <complex.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef double complex cplx;
#define FFT_SIGN (+1.0)

typedef struct {
    int   n;
    int  *rev;   /* tabela de bit reversal                    */
    cplx *tw;    /* tw[k] = exp(FFT_SIGN*2*pi*i*k/n), k < n/2 */
} fft_plan;

fft_plan *fft_plan_create(int n);          /* n deve ser potencia de 2 */
void      fft_plan_destroy(fft_plan *p);
void      fft_exec(const fft_plan *p, cplx *x);          /* in-place, saida em ordem natural */
void      dft_naive(const cplx *in, cplx *out, int n);   /* O(n^2), referencia p/ testes     */
#endif
