import time 
import argparse

from utils.helper import loadConfig
from experiments.ClassicalSAC import ClassicalSACExperiment
from experiments.QuantumSAC import QuantumSACExperiment

def get_args(): 
    # python main.py --type [Classical]/Quantum --hybrid Actor/Critic/[None] --env [Pendulum-v1]/MountainCarContinuous-v0/LunarLander-v3
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", type=str, default="Classical")
    parser.add_argument("--hybrid", type=str, default=None)
    parser.add_argument("--env", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()
    train_type = args.type
    if args.config is None:
        configDir = "configs/SAC.yaml" if train_type.lower() == "classical" else "configs/QSAC.yaml"
    else: 
        configDir = args.config
    config = loadConfig(configDir=configDir)
    if args.env is not None: 
        config["env"]["name"] = args.env
    if args.hybrid is not None: 
        config["train"]["hybrid"] = args.hybrid
    start_time = time.perf_counter()
    if train_type.lower() == "classical":
        exp = ClassicalSACExperiment(config)
        exp.run()
    elif train_type.lower() == "quantum": 
        exp = QuantumSACExperiment(config)
        exp.run()
    else: 
        raise ValueError(f"Unsupported train type {train_type}")
    end_time = time.perf_counter() - start_time
    print(f"Total runtime : {end_time}s")
