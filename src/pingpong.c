/* pingpong.c - micro-benchmark para estimar ts (startup) e tw (tempo por palavra)
 * do modelo do livro:  T(m) = ts + tw*m.
 * Roda com 2 processos (idealmente em nos DIFERENTES para medir a rede do cluster).
 * Saida: CSV das medidas + ajuste por minimos quadrados.
 * "palavra" = 1 numero complexo (16 bytes), como n conta numeros complexos no livro. */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    if (p < 2) { if (!rank) fprintf(stderr, "Use pelo menos 2 processos.\n"); MPI_Finalize(); return 1; }

    const int maxw = 1 << 20;                       /* ate 1M palavras (16 MB) */
    char *buf = malloc((size_t)maxw * 16);
    for (size_t i = 0; i < (size_t)maxw * 16; i++) buf[i] = (char)i;

    double t_first = 0, t_prev = 0, t_last = 0; int w_prev = 0, w_last = 0;
    if (rank == 0) printf("words,bytes,time_s\n");
    for (int w = 1; w <= maxw; w <<= 1) {
        int reps = (w < 1024) ? 2000 : (w < 65536 ? 200 : 20);
        for (int warm = 0; warm < 2; warm++) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            for (int r = 0; r < reps; r++) {
                if (rank == 0)      { MPI_Send(buf, w * 16, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
                                      MPI_Recv(buf, w * 16, MPI_BYTE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); }
                else if (rank == 1) { MPI_Recv(buf, w * 16, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                                      MPI_Send(buf, w * 16, MPI_BYTE, 0, 0, MPI_COMM_WORLD); }
            }
            double t = (MPI_Wtime() - t0) / reps / 2.0;   /* tempo de ida */
            if (rank == 0 && warm == 1) {
                printf("%d,%d,%.6e\n", w, w * 16, t);
                if (w == 1) t_first = t;
                t_prev = t_last; w_prev = w_last; t_last = t; w_last = w;
            }
        }
    }
    if (rank == 0) {
        /* ts ~ tempo da mensagem de 1 palavra; tw ~ inclinacao entre as duas maiores mensagens */
        double tw = (t_last - t_prev) / (double)(w_last - w_prev);
        printf("# ts=%.4e s (msg de 1 palavra)  tw=%.4e s/palavra complexa (16 B) = %.3f GB/s\n",
               t_first, tw, 16.0 / tw / 1e9);
    }
    free(buf);
    MPI_Finalize();
    return 0;
}
