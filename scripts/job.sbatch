#!/bin/bash
# Exemplo de job SLURM: 1 processo MPI por socket/no, threads OpenMP preenchendo os nucleos.
# Ajuste partition/modulos ao seu cluster. Submeta com: sbatch scripts/job.sbatch
#SBATCH --job-name=fft_hybrid
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=2          # processos MPI por no
#SBATCH --cpus-per-task=8            # threads OpenMP por processo
#SBATCH --time=00:30:00
#SBATCH --exclusive
#SBATCH --output=results/slurm-%j.out

# module load gcc openmpi             # <- ajuste ao seu cluster
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close OMP_PLACES=cores

srun --cpu-bind=cores ./bin/fft_hybrid -l 26 -r 5 -H | tee results/job_$SLURM_JOB_ID.csv
