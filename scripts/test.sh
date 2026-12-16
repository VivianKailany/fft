#!/usr/bin/env bash
# Testes de corretude da FFT serial e da implementacao hibrida.
#
# Uso:
#   bash scripts/test.sh
#   MPIRUN=srun MPIFLAGS="" bash scripts/test.sh
#
# 1) FFT serial (src/fft.c / bin/test_serial) vs DFT O(n^2)
#    para n = 1024 e 2048; reporta erro relativo maximo.
#
# 2) FFT hibrida em 120 configuracoes:
#      logn in {10,11,12,14,16}   (inclui n nao-quadrado: logn=11 => N1 != N2)
#      p in {1,2,4,8}
#      t in {1,2,4}
#      com e sem -N (2a transposicao)
#    Criterio: erro relativo nos indices amostrados < 1e-10  => PASS
#
# Variaveis: MPIRUN (default mpirun), MPIFLAGS (default --oversubscribe)
set -u
MPIRUN=${MPIRUN:-mpirun}
MPIFLAGS=${MPIFLAGS:---oversubscribe}     # remova se seu mpirun nao aceitar a flag
cd "$(dirname "$0")/.."

echo "== 1) FFT serial (Alg. 13.2) vs DFT O(n^2) =="
./bin/test_serial | tail -3 || { echo "FALHOU"; exit 1; }

echo; echo "== 2) FFT hibrida MPI+OpenMP (verificacao em indices amostrados) =="
fail=0; total=0
for logn in 10 11 12 14 16; do          # inclui n nao-quadrado (11) para N1 != N2
  for p in 1 2 4 8; do
    for t in 1 2 4; do
      for flag in "" "-N"; do             # com e sem a 2a transposicao
        total=$((total+1))
        out=$(OMP_NUM_THREADS=$t $MPIRUN $MPIFLAGS -np $p ./bin/fft_hybrid -l $logn -r 1 -w 0 $flag 2>&1 | grep -E "PASS|FAIL")
        if echo "$out" | grep -q PASS; then :; else
          echo "FALHA: logn=$logn p=$p t=$t flag='$flag'  -> $out"; fail=$((fail+1)); fi
      done
    done
  done
done
echo "$((total-fail))/$total configuracoes passaram"
[ $fail -eq 0 ] && echo "TODOS OS TESTES PASSARAM" || { echo "HA FALHAS"; exit 1; }
