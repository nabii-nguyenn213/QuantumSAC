#!/bin/bash
#SBATCH --job-name=qsac_train
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%j.out

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mpirun -n $SLURM_NTASKS python main.py --config configs/QSAC.yaml
