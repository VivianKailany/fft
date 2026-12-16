# FFT paralela híbrida (MPI + OpenMP)

Implementação do algoritmo de **transposição 2D** da transformada rápida de Fourier
(Capítulo 13 de Grama et al., *Introduction to Parallel Computing*, 2003), com dois
níveis de paralelismo:

- **MPI** — distribuição dos dados e transposição global (`MPI_Alltoall`);
- **OpenMP** — FFTs locais, fatores de twiddle e movimentação de dados (pack/unpack).

O relatório científico está em `docs/modelo_analitico.pdf` (fonte em
`docs/modelo_analitico.tex`).

---
## Vídeo de apresentação

O vídeo apresenta a sequência de comandos utilizada para compilar o projeto, executar os testes de corretude e realizar os experimentos de desempenho da FFT paralela híbrida com MPI e OpenMP.

[Assistir ao vídeo no YouTube](https://www.youtube.com/watch?v=fXr9IU4JulY)

## Requisitos

- Compilador C com suporte a OpenMP (`gcc`/`clang`)
- Implementação MPI (`OpenMPI` ou `MPICH`)
- Python 3 com `pandas` e `matplotlib` (apenas para análise e modelo)

```bash
# Exemplo (Ubuntu/Debian)
sudo apt install build-essential libopenmpi-dev python3-pandas python3-matplotlib
```

---

## Compilação

```bash
make          # gera bin/fft_hybrid, bin/test_serial e bin/pingpong
make clean    # remove bin/ e results/*.csv  (cuidado: apaga CSVs de resultados)
```

Flags padrão: `-O3 -march=native -std=gnu11 -fopenmp`.

---

## Testes de corretude

```bash
make test
# ou, de forma equivalente:
bash scripts/test.sh
```

O script verifica:

1. FFT serial (`src/fft.c`) contra a DFT direta O(n²) para n = 1024 e 2048;
2. implementação híbrida em 120 configurações (logn ∈ {10,11,12,14,16},
   p ∈ {1,2,4,8}, t ∈ {1,2,4}, com e sem a segunda transposição).

Critério de aprovação: erro relativo máximo < 10⁻¹⁰ nos índices amostrados.

---

## Benchmarks

```bash
# Valores usados nos experimentos do relatório (n = 2^26 na forte)
MAXCORES=8 LOGN_STRONG=26 LOGN_WEAK=22 REPS=5 bash scripts/bench.sh all
```

| Variável        | Default   | Significado                                      |
|-----------------|-----------|--------------------------------------------------|
| `MAXCORES`      | `nproc`   | Núcleos totais disponíveis                       |
| `LOGN_STRONG`   | 24        | log₂(n) fixo na escalabilidade forte             |
| `LOGN_WEAK`     | 22        | log₂(n) por núcleo na escalabilidade fraca       |
| `REPS`          | 5         | Repetições por configuração                      |
| `MPIRUN`        | `mpirun`  | Lançador MPI (`mpirun` ou `srun`)                |
| `MPIFLAGS`      | (vazio)   | Flags extras (ex.: `--oversubscribe`)            |
| `MAPFLAGS`      | (vazio)   | Mapeamento; use `{T}` para threads/proc          |

Modos individuais: `strong`, `weak`, `hybrid` ou `all`.

Resultados em CSV:

- `results/strong.csv` — escalabilidade forte
- `results/weak.csv`   — escalabilidade fraca
- `results/hybrid.csv` — divisões p × t com o mesmo número de núcleos

---

## Análise dos resultados

```bash
python3 scripts/analyze.py
```

Gera gráficos em `results/`:

- `strong_scaling.png` — speedup e eficiência (sobre a fase de **computação**)
- `weak_scaling.png`   — tempo e indicador de eficiência fraca
- `hybrid_breakdown.png` — decomposição por fase

**Nota sobre o speedup:** a coluna `compute` soma `fft1 + twiddle + pack1 + fft2 + pack2`.
O tempo total (`t_avg`) inclui unpack e alltoall; o unpack com 1 thread distorce a
base de comparação, por isso o speedup reportado usa apenas a parte de computação.

---

## Modelo analítico

```bash
# Previsões e gráficos (parâmetros ilustrativos)
python3 scripts/model.py \
  --params docs/params_ilustrativo.json \
  --logn 26 \
  --out results/model

# Comparação modelo × medido (erro relativo médio)
python3 scripts/model.py \
  --params docs/params_ilustrativo.json \
  --logn 26 \
  --compare results/strong.csv \
  --out results/model
```

### Chaves do arquivo de parâmetros (JSON)

| Chave               | Unidade | Significado                                              |
|---------------------|---------|----------------------------------------------------------|
| `tc`                | s       | Custo por operação complexa nas FFTs locais              |
| `t_tw`              | s       | Custo por elemento na multiplicação por twiddle          |
| `t_cp`              | s       | Custo por elemento nas passadas de cópia (pack/unpack)   |
| `ts_in` / `tw_in`   | s       | Latência e tempo/palavra da comunicação **intra-nó**     |
| `ts_net` / `tw_net` | s       | Latência e tempo/palavra da comunicação **inter-nó**     |
| `cores_per_node`    | —       | Núcleos por nó (para o modelo hierárquico)               |
| `t_sat`             | —       | Limite de threads efetivas na componente de cópia        |
| `label`             | —       | Rótulo descritivo (aparece nos gráficos)                 |

Os valores em `docs/params_ilustrativo.json` **não** foram calibrados experimentalmente;
o erro de ~59 % reportado no artigo reflete exatamente essa condição.

---

## Execução manual de uma configuração

```bash
# 4 processos MPI, 2 threads OpenMP cada, n = 2^26, 5 repetições
OMP_NUM_THREADS=2 mpirun -np 4 ./bin/fft_hybrid -l 26 -r 5 -H
```

Opções de `fft_hybrid`:

| Flag        | Descrição                                              |
|-------------|--------------------------------------------------------|
| `-l LOGN`   | n = 2^LOGN pontos complexos                            |
| `-r REPS`   | Número de repetições (default 5)                       |
| `-w WARM`   | Warm-ups antes da medição (default 1)                  |
| `-N`        | Omite a 2ª transposição (saída em ordem transposta)    |
| `-v N`      | Índices amostrados na verificação (0 desliga)          |
| `-H`        | Imprime cabeçalho CSV                                  |

Restrições: `p` deve ser potência de 2 e `p ≤ √n`.

---

## Estrutura do repositório

```
fft/
├── src/
│   ├── fft.h / fft.c      # FFT serial radix-2 (referência)
│   ├── fft_hybrid.c       # Implementação paralela MPI+OpenMP
│   ├── test_serial.c      # Teste da FFT serial vs DFT O(n²)
│   └── pingpong.c         # Microbenchmark de latência/banda MPI
├── scripts/
│   ├── test.sh            # Suite de corretude
│   ├── bench.sh           # Benchmarks de escalabilidade
│   ├── analyze.py         # Tabelas e gráficos a partir dos CSVs
│   ├── model.py           # Modelo analítico e comparação
│   └── job.sbatch         # Exemplo de submissão SLURM
├── docs/
│   ├── modelo_analitico.tex / .pdf
│   └── params_ilustrativo.json
├── results/               # CSVs e PNGs gerados
├── bin/                   # Binários (gerados por make)
└── Makefile
```

---

## Reprodução dos experimentos do relatório

```bash
make
bash scripts/test.sh                                          # corretude
MAXCORES=8 LOGN_STRONG=26 LOGN_WEAK=22 REPS=5 \
  bash scripts/bench.sh all                                   # benchmarks
python3 scripts/analyze.py                                    # gráficos
python3 scripts/model.py \
  --params docs/params_ilustrativo.json \
  --logn 26 --compare results/strong.csv --out results/model  # modelo
```

Ambiente de referência do relatório: notebook com 8 núcleos físicos, Windows 11 +
WSL2 (Ubuntu), um único nó.
