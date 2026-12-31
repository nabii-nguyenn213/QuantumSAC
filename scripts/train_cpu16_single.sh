#!/bin/bash

export CPU_THREADS=16
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16
export TORCH_INTEROP_THREADS=1

python main.py --agent Quantum --config configs/QSAC.yaml
