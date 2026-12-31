#!/bin/bash

export CPU_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export TORCH_INTEROP_THREADS=1

mpirun -n 4 python main.py --agent Quantum --config configs/QSAC.yaml
