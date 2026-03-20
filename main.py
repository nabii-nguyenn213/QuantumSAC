import time 
import argparse
from experiments.ClassicalSAC import ClassicalSACExperiment
from experiments.QuantumSAC import QuantumSACExperiment

def get_args(): 
    pass

if __name__ == "__main__":
    start_time = time.perf_counter()
    # exp = ClassicalSACExperiment("configs/SAC.yaml")
    # exp.run()

    exp = QuantumSACExperiment("configs/QSAC.yaml")
    exp.run()
    end_time = time.perf_counter() - start_time

    print(f"Total runtime : {end_time}s")
