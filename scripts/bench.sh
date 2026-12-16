#!/usr/bin/env bash
# Benchmark de escalabilidade (forte, fraca e hibrido) -> results/*.csv
#
# Uso:
#   bash scripts/bench.sh [strong|weak|hybrid|all]
#
# Valores usados no relatorio:
#   MAXCORES=8 LOGN_STRONG=26 LOGN_WEAK=22 REPS=5 bash scripts/bench.sh all
#
# Variaveis de ambiente:
#   MAXCORES     nucleos totais disponiveis          (default: nproc)
#   LOGN_STRONG  log2(n) fixo na escalabilidade forte (default: 24; relatorio usou 26)
#   LOGN_WEAK    log2(n) por nucleo na fraca          (default: 22)
#   REPS         repeticoes por configuracao          (default: 5)
#   MPIRUN       lancador MPI                         (default: mpirun)
#   MPIFLAGS     flags extras (ex.: --oversubscribe)
#   MAPFLAGS     template de mapeamento; use {T} para threads/proc
#                exemplo OpenMPI: "--map-by slot:PE={T} --bind-to core"
#
# Saidas:
#   results/strong.csv   n fixo, varia p e t com p*t <= MAXCORES
#   results/weak.csv     n/nucleo constante; MPI puro (t=1) e OpenMP puro (p=1)
#   results/hybrid.csv   mesmo numero de nucleos, varia divisao p x t
#
# Apos o benchmark: python3 scripts/analyze.py
set -u
cd "$(dirname "$0")/.."
MAXCORES=${MAXCORES:-$(nproc)}
LOGN_STRONG=${LOGN_STRONG:-24}
LOGN_WEAK=${LOGN_WEAK:-22}
REPS=${REPS:-5}
MPIRUN=${MPIRUN:-mpirun}
MPIFLAGS=${MPIFLAGS:-}
MAPFLAGS=${MAPFLAGS:-}
mkdir -p results
export OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}

run() {  # run <csv> <logn> <p> <t> [extra args]
  local csv=$1 logn=$2 p=$3 t=$4; shift 4
  local hdr=""; [ -s "$csv" ] || hdr="-H"
  local map=${MAPFLAGS//\{T\}/$t}
  OMP_NUM_THREADS=$t $MPIRUN $MPIFLAGS $map -np $p ./bin/fft_hybrid -l $logn -r $REPS $hdr "$@" | tee -a "$csv" | tail -1 | cut -d, -f1-12
}
pow2_upto() { local x=1; while [ $x -le $1 ]; do echo $x; x=$((x*2)); done; }

strong() {  # n fixo; varia p e t com p*t <= MAXCORES (inclui MPI puro, OpenMP puro e hibrido)
  echo "### Escalabilidade FORTE: n=2^$LOGN_STRONG"; : > results/strong.csv
  for p in $(pow2_upto $MAXCORES); do
    for t in $(pow2_upto $MAXCORES); do
      [ $((p*t)) -le $MAXCORES ] && run results/strong.csv $LOGN_STRONG $p $t
    done
  done
}
weak() {    # n/p fixo (n/nucleo constante): LOGN = LOGN_WEAK + log2(cores); dois modos: MPI puro e OpenMP-so-por-no
  echo "### Escalabilidade FRACA: n/nucleo = 2^$LOGN_WEAK"; : > results/weak.csv
  local lg=0
  for cores in $(pow2_upto $MAXCORES); do
    run results/weak.csv $((LOGN_WEAK+lg)) $cores 1            # MPI puro
    [ $cores -gt 1 ] && run results/weak.csv $((LOGN_WEAK+lg)) 1 $cores   # OpenMP puro (1 processo)
    lg=$((lg+1))
  done
}
hybrid() {  # mesmo numero de nucleos, varia a divisao p x t
  echo "### Hibrido: p x t = $MAXCORES, n=2^$LOGN_STRONG"; : > results/hybrid.csv
  for p in $(pow2_upto $MAXCORES); do
    run results/hybrid.csv $LOGN_STRONG $p $((MAXCORES/p))
  done
}
case "${1:-all}" in
  strong) strong;; weak) weak;; hybrid) hybrid;;
  all) strong; weak; hybrid;;
  *) echo "uso: $0 [strong|weak|hybrid|all]"; exit 2;;
esac
echo "Resultados em results/*.csv  ->  python3 scripts/analyze.py"
