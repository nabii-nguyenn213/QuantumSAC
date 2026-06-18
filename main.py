import os 
# NOTE : Comment these lines if run with MPI 
n = os.cpu_count()
os.environ["OMP_NUM_THREADS"] = str(n)
os.environ["MKL_NUM_THREADS"] = str(n)
os.environ["OPENBLAS_NUM_THREADS"] = str(n)
os.environ["NUMEXPR_NUM_THREADS"] = str(n)

def configure_cpu_threads():
    total_cpus = os.cpu_count() or 1
    threads = int(os.environ.get("CPU_THREADS", total_cpus))
    # Do not overwrite external settings if already provided
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(threads))
    # Better CPU pinning behavior for OpenMP workloads
    os.environ.setdefault("OMP_PROC_BIND", "spread")
    os.environ.setdefault("OMP_PLACES", "cores")
    return threads
CPU_THREADS = configure_cpu_threads()

import time
import argparse
from glob import glob
from omegaconf import OmegaConf
from utils.helper import loadConfig
from distributed.mpi_utils import get_rank, get_world_size
from experiments.ClassicalSAC import ClassicalSACExperiment
from experiments.QuantumSAC import QuantumSACExperiment
import torch

torch.set_num_threads(CPU_THREADS)
torch.set_num_interop_threads(int(os.environ.get("TORCH_INTEROP_THREADS", "1")))

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", type=str, default="Classical")
    parser.add_argument("--mode", type=str, default=None)
    parser.add_argument("--env", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--qpu", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None,
                        help="Run timestamp suffix, e.g. 20260329_230408")
    parser.add_argument("--resume_type", type=str, default="latest",
                        choices=["latest", "best", "final"])
    return parser.parse_args()

def _find_resume_log_root(agent_name: str):
    agent_name = agent_name.lower()
    if agent_name == "classical":
        return os.path.join(".", "logs", "log", "Classical")
    elif agent_name == "quantum":
        return os.path.join(".", "logs", "log", "Quantum")
    else:
        raise ValueError(f"Unsupported agent type: {agent_name}")

def _find_old_run_dir(agent_name: str, resume_suffix: str):
    log_root = _find_resume_log_root(agent_name)
    pattern = os.path.join(log_root, "*", f"*{resume_suffix}")
    matches = sorted(glob(pattern))
    matches = [p for p in matches if os.path.isdir(p)]
    if len(matches) == 0:
        raise FileNotFoundError(
            f"No previous run directory found for suffix '{resume_suffix}' under {log_root}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple run directories match suffix '{resume_suffix}': {matches}"
        )
    return matches[0]

def _find_old_config_path(agent_name: str, resume_suffix: str):
    run_dir = _find_old_run_dir(agent_name, resume_suffix)
    config_candidates = sorted(glob(os.path.join(run_dir, "*_config.yaml")))
    if len(config_candidates) == 0:
        raise FileNotFoundError(
            f"No saved config '*_config.yaml' found inside {run_dir}"
        )
    if len(config_candidates) > 1:
        raise ValueError(
            f"Multiple config files found inside {run_dir}: {config_candidates}"
        )
    return config_candidates[0]

def _load_config_for_run(args):
    # Resume mode: load old saved config from old log dir
    if args.resume is not None:
        old_config_path = _find_old_config_path(args.agent, args.resume)
        print(f"[resume] loading saved config from: {old_config_path}")
        config = OmegaConf.load(old_config_path)
        OmegaConf.resolve(config)

        # strong recommendation:
        # do NOT let env/mode/qpu change a true resumed run
        if args.config is not None:
            print("[resume] warning: --config is ignored because resume uses old saved config")
        if args.env is not None:
            print("[resume] warning: --env is ignored during true resume")
        if args.mode is not None:
            print("[resume] warning: --mode is ignored during true resume")
        if args.qpu is not None:
            print("[resume] warning: --qpu is ignored during true resume")

        config["resume"] = {
            "run_id": args.resume,
            "type": args.resume_type,
            "config_path": old_config_path,
        }
        return config

    # Fresh run mode
    if args.config is None:
        configDir = "configs/SAC.yaml" if args.agent.lower() == "classical" else "configs/QSAC.yaml"
    else:
        configDir = args.config

    config = loadConfig(configDir=configDir)

    if args.env is not None:
        config["env"]["name"] = args.env

    if args.mode is not None:
        if args.mode.lower() not in ["actor", "critic", "actorcritic"]:
            raise ValueError(f"Unsupported mode {args.mode}")
        config["train"]["mode"] = args.mode

    if args.qpu is not None:
        if args.qpu not in ["default.qubit", "lightning.qubit", "lightning.gpu"]:
            raise ValueError(f"Unsupported QPU device {args.qpu}")
        config["train"]["QPU_device"] = args.qpu

    config["resume"] = {
        "run_id": None,
        "type": None,
        "config_path": None,
    }
    return config


if __name__ == "__main__":
    args = get_args()
    train_type = args.agent

    config = _load_config_for_run(args)

    start_time = time.perf_counter()

    if train_type.lower() == "classical":
        if get_world_size() == 1:
            exp = ClassicalSACExperiment(config)
        else:
            exp = ClassicalSACExperiment(config, rank=get_rank())

    elif train_type.lower() == "quantum":
        if get_world_size() == 1:
            exp = QuantumSACExperiment(config)
        else:
            exp = QuantumSACExperiment(config, rank=get_rank())

    else:
        raise ValueError(f"Unsupported train type {train_type}")
    print(f"[resume] Resume training with {exp.agent}")
    exp.run()
    end_time = time.perf_counter() - start_time
    if get_world_size() == 1:
        print(f"Total runtime : {end_time}s")
    else:
        print(f"Total runtime {get_rank()} : {end_time}s")
