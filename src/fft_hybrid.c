/*
 * fft_hybrid.c  --  FFT 1-D paralela hibrida (MPI + OpenMP)
 *                   Algoritmo de TRANSPOSICAO 2D (Cap. 13.3.1, Grama et al. 2003)
 *
 * Nivel 1 (cluster/no): MPI  -> distribuicao dos dados + MPI_Alltoall (transposicao)
 * Nivel 2 (processo):   OpenMP -> FFTs locais, twiddle, pack/unpack
 *
 * Formulacao "four-step". Seja n = N1*N2 e
 *      j = j1*N2 + j2   (entrada),     k = k1 + N1*k2   (saida)
 *   Y[k1 + N1*k2] = sum_{j2} w_N2^{j2 k2}
 *                 * [ w_n^{j2 k1} * ( sum_{j1} x[j1*N2+j2] w_N1^{j1 k1} ) ]
 *
 * Fases cronometradas (enum T_* / tname[]):
 *   fft1      FFTs locais de tamanho N1          (OpenMP)
 *   twiddle   multiplicacao por w_n^{j2*k1}      (OpenMP)
 *   pack1     empacotamento para Alltoall        (OpenMP)
 *   alltoall1 transposicao global                (MPI)
 *   unpack1   desempacotamento + transpose local (OpenMP, tiling TB x TB)
 *   fft2      FFTs locais de tamanho N2          (OpenMP)
 *   pack2 / alltoall2 / unpack2  (2a transposicao, se -N nao for passado)
 *
 * A coluna "compute" usada no speedup do relatorio soma:
 *   fft1 + twiddle + pack1 + fft2 + pack2
 * (exclui unpack e alltoall, cujo custo com 1 thread distorce a base).
 *
 * Layout de memoria:
 *   cada rank guarda N2/p colunas j2, cada uma contigua em j1:
 *   data[jl*N1 + j1] = x[j1*N2 + (rank*N2/p + jl)]
 *
 * Restricoes: p potencia de 2, p <= sqrt(n), N1 e N2 potencias de 2.
 *
 * Uso:
 *   OMP_NUM_THREADS=T mpirun -np P ./fft_hybrid -l LOGN [opcoes]
 *     -l LOGN   n = 2^LOGN pontos complexos
 *     -r REPS   repeticoes de medicao (default 5)
 *     -w WARM   warm-ups antes da medicao (default 1)
 *     -N        omite a 2a transposicao (saida em ordem transposta)
 *     -v NCHK   indices amostrados na verificacao (0 desliga; default 4)
 *     -H        imprime cabecalho CSV na saida
 *
 * A saida CSV (uma linha por execucao) contem tempos por fase (max entre ranks,
 * media sobre as repeticoes) e o erro relativo maximo nos indices verificados.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <mpi.h>
#include <omp.h>
#include "fft.h"

/* alocacao alinhada portavel: aligned_alloc nao existe em todos os compiladores Windows */
static void *xalloc(size_t bytes)
{
#if defined(_WIN32)
    return _aligned_malloc(bytes ? bytes : 64, 64);
#else
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64) != 0) return NULL;
    return p;
#endif
}
static void xfree(void *p)
{
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

#define TB 32   /* lado do tile na transposicao local (cache blocking) */

/* ---------- contexto ---------- */
typedef struct {
    int    p, rank, L;
    long   n;
    int    N1, N2, N1p, N2p;   /* N1p = N1/p, N2p = N2/p */
    size_t blk;                /* elementos por par (origem,destino) no Alltoall = N1p*N2p */
} ctx_t;

enum { T_FFT1, T_TW, T_PACK1, T_A2A1, T_UNP1, T_FFT2, T_PACK2, T_A2A2, T_UNP2, T_N };
static const char *tname[T_N] = {"fft1","twiddle","pack1","alltoall1","unpack1",
                                 "fft2","pack2","alltoall2","unpack2"};
static MPI_Datatype MPI_CPLX;

/* ---------- entrada deterministica (qualquer rank gera qualquer indice) ---------- */
static uint64_t splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static inline double u01(uint64_t x) { return (double)(splitmix64(x) >> 11) * (1.0 / 9007199254740992.0) - 0.5; }
static inline cplx input_value(uint64_t g) { return u01(2 * g) + I * u01(2 * g + 1); }

static void generate_input(const ctx_t *c, cplx *data)
{
    const uint64_t j20 = (uint64_t)c->rank * c->N2p;
    #pragma omp parallel for schedule(static)
    for (int jl = 0; jl < c->N2p; jl++)               /* first-touch: cada thread inicializa o que vai usar */
        for (int j1 = 0; j1 < c->N1; j1++)
            data[(size_t)jl * c->N1 + j1] = input_value((uint64_t)j1 * c->N2 + j20 + jl);
}

/* ---------- transposicao local com tiling ----------
 * dst[c*ldd + r] = src[r*lds + c]
 *
 * TB = lado do bloco (cache blocking). Blocos de TB x TB melhoram a localidade
 * de acesso a memoria durante a reorganizacao dos dados apos o Alltoall.
 * A ordem dos lacos internos (coluna do destino no laco externo) favorece
 * escritas contiguas em dst, o que reduz misses de cache em arquiteturas
 * com write-allocate.
 */
#define TB 32

static void copy_T(cplx *restrict dst, size_t ldd,
                   const cplx *restrict src, size_t lds,
                   int rows, int cols)
{
    const int nrb = (rows + TB - 1) / TB;
    const int ncb = (cols + TB - 1) / TB;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int rb = 0; rb < nrb; rb++) {
        for (int cb = 0; cb < ncb; cb++) {

            const int r0 = rb * TB;
            const int c0 = cb * TB;

            const int r1 = (r0 + TB < rows) ? r0 + TB : rows;
            const int c1 = (c0 + TB < cols) ? c0 + TB : cols;

            /* Escritas contiguas no destino (ldd stride no destino) */
            for (int cc = c0; cc < c1; cc++) {
                for (int r = r0; r < r1; r++) {
                    dst[(size_t)cc * ldd + r] =
                        src[(size_t)r * lds + cc];
                }
            }
        }
    }
}


/* ---------- uma execucao completa da FFT ---------- */
static void run_fft(const ctx_t *c, const fft_plan *pl1, const fft_plan *pl2,
                    const cplx *tw_hi, const cplx *tw_lo, cplx *data, cplx *sbuf, cplx *rbuf, int natural, double *T)
{
    const int p = c->p, N1 = c->N1, N2 = c->N2, N1p = c->N1p, N2p = c->N2p;
    const size_t blk = c->blk;
    double t;

    /* Fase 1: N2/p FFTs de tamanho N1 (independentes -> OpenMP) */
    t = MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (int jl = 0; jl < N2p; jl++) fft_exec(pl1, data + (size_t)jl * N1);
    T[T_FFT1] += MPI_Wtime() - t;

    /* Fase 1b: twiddle w_n^{j2*k1}. m = (j2*k1) mod n = a*B + b  =>  w^m = hi[a]*lo[b]
     * (tabelas de tamanho ~sqrt(n): 1 multiplicacao complexa em vez de sin/cos por elemento) */
    t = MPI_Wtime();
    {
        const uint64_t n = (uint64_t)c->n, j20 = (uint64_t)c->rank * N2p;
        const int sh = c->L / 2; const uint64_t mask = ((uint64_t)1 << sh) - 1;
        #pragma omp parallel for schedule(static)
        for (int jl = 0; jl < N2p; jl++) {
            uint64_t j2 = j20 + jl;
            cplx *col = data + (size_t)jl * N1;
            for (int k1 = 0; k1 < N1; k1++) {
                uint64_t m = (j2 * (uint64_t)k1) % n;
                col[k1] *= tw_hi[m >> sh] * tw_lo[m & mask];
            }
        }
    }
    T[T_TW] += MPI_Wtime() - t;

    /* Fase 2: transposicao global. pack -> MPI_Alltoall -> unpack(transpondo) */
    t = MPI_Wtime();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int r = 0; r < p; r++)
        for (int jl = 0; jl < N2p; jl++)
            memcpy(sbuf + r * blk + (size_t)jl * N1p, data + (size_t)jl * N1 + (size_t)r * N1p, N1p * sizeof(cplx));
    T[T_PACK1] += MPI_Wtime() - t;

    t = MPI_Wtime();
    MPI_Alltoall(sbuf, (int)blk, MPI_CPLX, rbuf, (int)blk, MPI_CPLX, MPI_COMM_WORLD);
    T[T_A2A1] += MPI_Wtime() - t;

    t = MPI_Wtime();
    for (int s = 0; s < p; s++)   /* data[kl*N2 + s*N2p + jl] = rbuf[s*blk + jl*N1p + kl] */
        copy_T(data + (size_t)s * N2p, (size_t)N2, rbuf + s * blk, (size_t)N1p, N2p, N1p);
    T[T_UNP1] += MPI_Wtime() - t;

    /* Fase 3: N1/p FFTs de tamanho N2 */
    t = MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (int kl = 0; kl < N1p; kl++) fft_exec(pl2, data + (size_t)kl * N2);
    T[T_FFT2] += MPI_Wtime() - t;

    /* Fase 4 (opcional): 2a transposicao -> ordem natural de Y */
    if (natural) {
        t = MPI_Wtime();
        #pragma omp parallel for collapse(2) schedule(static)
        for (int r = 0; r < p; r++)
            for (int kl = 0; kl < N1p; kl++)
                memcpy(sbuf + r * blk + (size_t)kl * N2p, data + (size_t)kl * N2 + (size_t)r * N2p, N2p * sizeof(cplx));
        T[T_PACK2] += MPI_Wtime() - t;

        t = MPI_Wtime();
        MPI_Alltoall(sbuf, (int)blk, MPI_CPLX, rbuf, (int)blk, MPI_CPLX, MPI_COMM_WORLD);
        T[T_A2A2] += MPI_Wtime() - t;

        t = MPI_Wtime();
        for (int s = 0; s < p; s++)   /* data[k2l*N1 + s*N1p + kl] = rbuf[s*blk + kl*N2p + k2l] */
            copy_T(data + (size_t)s * N1p, (size_t)N1, rbuf + s * blk, (size_t)N2p, N1p, N2p);
        T[T_UNP2] += MPI_Wtime() - t;
    }
}

/* ---------- verificacao: DFT direta (O(n)) em NS indices amostrados ---------- */
static double verify(const ctx_t *c, const cplx *data, int natural, int NS)
{
    if (NS <= 0) return -1.0;
    const uint64_t n = (uint64_t)c->n;
    const uint64_t chunk = n / c->p, j0 = (uint64_t)c->rank * chunk;
    double *ref = calloc(2 * NS, sizeof(double)), *val = calloc(2 * NS, sizeof(double));
    double *refg = calloc(2 * NS, sizeof(double)), *valg = calloc(2 * NS, sizeof(double));
    uint64_t *ks = malloc(NS * sizeof(uint64_t));

    for (int s = 0; s < NS; s++) {
        uint64_t k = (s == 0) ? 1 : splitmix64(0xABCDEFULL + s) % n;   /* amostras determinísticas */
        ks[s] = k;
        double sr = 0, si = 0;
        #pragma omp parallel for reduction(+:sr,si) schedule(static)
        for (uint64_t j = j0; j < j0 + chunk; j++) {
            cplx x = input_value(j);
            uint64_t m = (j * k) % n;
            double a = FFT_SIGN * 2.0 * M_PI * (double)m / (double)n;
            cplx v = x * (cos(a) + I * sin(a));
            sr += creal(v); si += cimag(v);
        }
        ref[2 * s] = sr; ref[2 * s + 1] = si;

        /* valor calculado Y[k], vindo do rank dono */
        uint64_t k1 = k % c->N1, k2 = k / c->N1;
        int owner; size_t idx;
        if (natural) { owner = (int)(k / chunk);            idx = (size_t)(k % chunk); }
        else         { owner = (int)(k1 / c->N1p);          idx = (size_t)(k1 % c->N1p) * c->N2 + k2; }
        if (owner == c->rank) { cplx y = data[idx]; val[2 * s] = creal(y); val[2 * s + 1] = cimag(y); }
    }
    MPI_Allreduce(ref, refg, 2 * NS, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(val, valg, 2 * NS, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    double err = 0;
    for (int s = 0; s < NS; s++) {
        double dr = refg[2 * s] - valg[2 * s], di = refg[2 * s + 1] - valg[2 * s + 1];
        double e = sqrt(dr * dr + di * di) / sqrt((double)n);   /* |Y| ~ sqrt(n) para entrada aleatoria */
        if (e > err) err = e;
    }
    free(ref); free(val); free(refg); free(valg); free(ks);
    return err;
}

static void usage(const char *prog)
{
    fprintf(stderr, "Uso: mpirun -np P %s -l LOGN [-r reps=5] [-w warmups=1] [-N] [-v nchecks=4] [-H]\n"
                    "  -l LOGN  n = 2^LOGN pontos        -N  NAO fazer a 2a transposicao (saida transposta)\n"
                    "  -H       imprime cabecalho CSV    -v  numero de indices verificados (0 desliga)\n", prog);
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);   /* MPI so e chamado fora de regioes paralelas */
    ctx_t c;
    MPI_Comm_rank(MPI_COMM_WORLD, &c.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &c.p);
    MPI_Type_contiguous(2, MPI_DOUBLE, &MPI_CPLX);
    MPI_Type_commit(&MPI_CPLX);

    int L = 20, reps = 5, warm = 1, natural = 1, NS = 4, header = 0, opt;
    while ((opt = getopt(argc, argv, "l:r:w:Nv:H")) != -1) {
        switch (opt) {
        case 'l': L = atoi(optarg); break;
        case 'r': reps = atoi(optarg); break;
        case 'w': warm = atoi(optarg); break;
        case 'N': natural = 0; break;
        case 'v': NS = atoi(optarg); break;
        case 'H': header = 1; break;
        default: if (c.rank == 0) usage(argv[0]); MPI_Finalize(); return 2;
        }
    }

    /* n = N1*N2, ambos potencias de 2; requer p | N1 (N1 <= N2) e p potencia de 2 */
    c.L = L; c.n = 1L << L;
    c.N1 = 1 << (L / 2); c.N2 = 1 << (L - L / 2);
    if ((c.p & (c.p - 1)) || c.p > c.N1) {
        if (c.rank == 0) fprintf(stderr, "Erro: p=%d deve ser potencia de 2 e <= sqrt(n)=%d (N1=%d, N2=%d)\n", c.p, c.N1, c.N1, c.N2);
        MPI_Finalize(); return 2;
    }
    if (L > 30) { if (c.rank == 0) fprintf(stderr, "Erro: LOGN > 30 nao suportado\n"); MPI_Finalize(); return 2; }
    c.N1p = c.N1 / c.p; c.N2p = c.N2 / c.p;
    c.blk = (size_t)c.N1p * c.N2p;
    const size_t local = (size_t)c.N1 * c.N2p;      /* = n/p elementos por rank */

    cplx *data = xalloc(local * sizeof(cplx));
    cplx *sbuf = xalloc(local * sizeof(cplx));
    cplx *rbuf = xalloc(local * sizeof(cplx));
    if (!data || !sbuf || !rbuf) { fprintf(stderr, "rank %d: sem memoria (%zu MB x3)\n", c.rank, local * sizeof(cplx) >> 20); MPI_Abort(MPI_COMM_WORLD, 3); }

    fft_plan *pl1 = fft_plan_create(c.N1);
    fft_plan *pl2 = (c.N2 == c.N1) ? pl1 : fft_plan_create(c.N2);

    /* tabelas do twiddle: lo[b] = w^b (b < 2^(L/2)),  hi[a] = w^(a*2^(L/2)) (a < n/2^(L/2)) */
    const int B = 1 << (L / 2), A = (int)(c.n >> (L / 2));
    cplx *tw_lo = malloc((size_t)B * sizeof(cplx)), *tw_hi = malloc((size_t)A * sizeof(cplx));
    for (int b = 0; b < B; b++) { double a = FFT_SIGN * 2.0 * M_PI * (double)b / (double)c.n; tw_lo[b] = cos(a) + I * sin(a); }
    for (int a_ = 0; a_ < A; a_++) { double a = FFT_SIGN * 2.0 * M_PI * ((double)a_ * B) / (double)c.n; tw_hi[a_] = cos(a) + I * sin(a); }

    double T[T_N], Tdummy[T_N];
    memset(T, 0, sizeof T);

    for (int w = 0; w < warm; w++) {
        generate_input(&c, data);
        MPI_Barrier(MPI_COMM_WORLD);
        memset(Tdummy, 0, sizeof Tdummy);
        run_fft(&c, pl1, pl2, tw_hi, tw_lo, data, sbuf, rbuf, natural, Tdummy);
    }

    double ttot_sum = 0, ttot_min = 1e30;
    for (int r = 0; r < reps; r++) {
        generate_input(&c, data);                  /* fora da medicao */
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        run_fft(&c, pl1, pl2, tw_hi, tw_lo, data, sbuf, rbuf, natural, T);
        double dt = MPI_Wtime() - t0, dtmax;
        MPI_Allreduce(&dt, &dtmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        ttot_sum += dtmax; if (dtmax < ttot_min) ttot_min = dtmax;
    }

    /* verificacao sobre o resultado da ultima repeticao */
    double err = verify(&c, data, natural, NS);

    /* tempos por fase: maximo entre ranks, media por repeticao */
    double Tmax[T_N];
    MPI_Reduce(T, Tmax, T_N, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (c.rank == 0) {
        int threads = omp_get_max_threads();
        double tavg = ttot_sum / reps;
        double gflops = 5.0 * (double)c.n * L / tavg / 1e9;
        if (header) {
            printf("logn,n,p,threads,cores,reps,order,t_avg,t_min,gflops,err,status");
            for (int i = 0; i < T_N; i++) printf(",%s", tname[i]);
            printf("\n");
        }
        const char *status = (err < 0) ? "SKIP" : (err < 1e-10 ? "PASS" : "FAIL");
        printf("%d,%ld,%d,%d,%d,%d,%s,%.6e,%.6e,%.4f,%.3e,%s", L, c.n, c.p, threads, c.p * threads, reps,
               natural ? "natural" : "transposed", tavg, ttot_min, gflops, err < 0 ? 0.0 : err, status);
        for (int i = 0; i < T_N; i++) printf(",%.6e", Tmax[i] / reps);
        printf("\n");
        if (err >= 1e-10) fprintf(stderr, "ERRO DE CORRECAO: %.3e\n", err);
    }

    fft_plan_destroy(pl1); if (pl2 != pl1) fft_plan_destroy(pl2);
    xfree(data); xfree(sbuf); xfree(rbuf); free(tw_lo); free(tw_hi);
    MPI_Type_free(&MPI_CPLX);
    MPI_Finalize();
    return (err >= 1e-10) ? 1 : 0;
}
