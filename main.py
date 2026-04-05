import os 

# NOTE : Comment these lines if run with MPI 
# os.environ.setdefault("OMP_NUM_THREADS", "8")
# os.environ.setdefault("MKL_NUM_THREADS", "8")
# os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
# os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")

import time 
import argparse
from utils.helper import loadConfig
from experiments.ClassicalSAC import ClassicalSACExperiment
from experiments.QuantumSAC import QuantumSACExperiment
from distributed.mpi_utils import get_rank, get_world_size

import torch
threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
torch.set_num_threads(threads)
torch.set_num_interop_threads(1)

def get_args(): 
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", type=str, default="Classical")
    parser.add_argument("--mode", type=str, default=None)
    parser.add_argument("--env", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--qpu", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()
    train_type = args.agent
    if args.config is None:
        configDir = "configs/SAC.yaml" if train_type.lower() == "classical" else "configs/QSAC.yaml"
    else: 
        configDir = args.config
    config = loadConfig(configDir=configDir)
    if args.env is not None: 
        config["env"]["name"] = args.env
    if args.mode is not None: 
        if args.mode.lower() not in ["actor", "critic", "actorcritic"]: 
            raise ValueError(f"Unsupported QPU device {args.mode}")
        config["train"]["mode"] = args.mode
    if args.qpu is not None: 
        if args.qpu not in ["default.qubit", "lightning.qubit", "lightning.gpu"]: 
            raise ValueError(f"Unsupported QPU device {args.qpu}")
        config["train"]["QPU_device"] = args.qpu
    start_time = time.perf_counter()
    if train_type.lower() == "classical":
        if get_world_size() == 1: 
            exp = ClassicalSACExperiment(config)
        else: 
            exp = ClassicalSACExperiment(config, rank=get_rank())
        exp.run()
    elif train_type.lower() == "quantum": 
        if get_world_size() == 1: 
            exp = QuantumSACExperiment(config)
        else:
            exp = QuantumSACExperiment(config, rank=get_rank())
        exp.run()
    else: 
        raise ValueError(f"Unsupported train type {train_type}")
    end_time = time.perf_counter() - start_time
    if get_world_size() == 1:
        print(f"Total runtime : {end_time}s")
    else: 
        print(f"Total runtime {get_rank()} : {end_time}s")
