import time 
import argparse

from utils.helper import loadConfig
from experiments.ClassicalSAC import ClassicalSACExperiment
from experiments.QuantumSAC import QuantumSACExperiment

def get_args(): 
    # python main.py --type [Classical]/Quantum --env [Pendulum-v1]/MountainCarContinuous-v0/LunarLander-v3
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", type=str, default="Classical")
    parser.add_argument("--env", type=str, default="Pendulum-v1")
    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()
    env_name = args.env
    train_type = args.type 
    configDir = "configs/SAC.yaml" if train_type == "Classical" else "configs/QSAC.yaml"
    config = loadConfig(configDir=configDir)
    config["env"]["name"] = env_name 
    start_time = time.perf_counter()
    if train_type == "Classical":
        exp = ClassicalSACExperiment(config)
        exp.run()
    else: 
        exp = QuantumSACExperiment(config)
        exp.run()
    end_time = time.perf_counter() - start_time
    print(f"Total runtime : {end_time}s")
