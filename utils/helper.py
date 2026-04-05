import os
import torch 
import numpy as np
from omegaconf import OmegaConf
import gymnasium as gym 
from gymnasium.spaces import Box, Discrete

def loadConfig(configDir=None): 
    if configDir is None:
        configDir="configs/SAC.yaml"
    config = OmegaConf.load(configDir)
    OmegaConf.resolve(config)
    return config

def getObsActDim(env_name, **kwargs):
    env = gym.make(env_name, **kwargs)
    obs_space = env.observation_space
    act_space = env.action_space

    if isinstance(obs_space, Box):
        obs_dim = obs_space.shape[0]
    elif isinstance(obs_space, Discrete):
        obs_dim = obs_space.n
    else:
        raise NotImplementedError(f"Unsupported observation space: {type(obs_space)}")

    if isinstance(act_space, Box):
        act_dim = act_space.shape[0]
    elif isinstance(act_space, Discrete):
        act_dim = act_space.n
    else:
        raise NotImplementedError(f"Unsupported action space: {type(act_space)}")
    env.close()
    return obs_dim, act_dim

def getActionLimit(env_name, **kwargs): 
    env = gym.make(env_name, **kwargs)
    try: 
        act_space = env.action_space
        if not isinstance(act_space, gym.spaces.Box): 
            raise ValueError("Only continuous Box action spaces are supported.")
        if not np.allclose(act_space.high, act_space.high[0]):
            raise ValueError("Action bounds are not uniform across dimensions.")
        return float(act_space.high[0])
    finally:
        env.close()

def count_active_params(model, active_wires): 
    total = 0 
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        shape = param.shape
        # assume last dimension corresponds to qubits
        if len(shape) > 0 and shape[-1] >= max(active_wires) + 1:
            active_param = param[..., active_wires]
            total += active_param.numel()
        else:
            total += param.numel()
    return total

def get_device(): 
    return "cuda" if torch.cuda.is_available() else "cpu"

def ensure_dir(path): 
    os.makedirs(path, exist_ok=True)

def dir_exist(path): 
    return os.path.isdir(path)

def file_exist(path): 
    return os.path.isfile(path) 

# Pooling Helper
def _compute_active_dims_per_layer(n_qubits, qnn_layers, strategy, n_drops=2, keep="control"):
    active_wires = list(range(n_qubits))
    active_dims = []

    for _ in range(qnn_layers):
        active_dims.append(len(active_wires))

        if strategy == "partial":
            n_pairs = min(len(active_wires) // 2, n_drops)
        else:
            n_pairs = len(active_wires) // 2

        new_active = []
        for p in range(n_pairs):
            c = active_wires[2 * p]
            t = active_wires[2 * p + 1]
            new_active.append(c if keep == "control" else t)

        remaining = active_wires[2 * n_pairs:]
        new_active.extend(remaining)
        active_wires = new_active

    return active_dims

def _compute_final_active_wires(n_qubits, qnn_layers, strategy, n_drops=2, keep="control"): 
    active_wires=list(range(n_qubits))

    for _ in range(qnn_layers): 
        if strategy == "partial": 
            n_pairs = min(len(active_wires)//2, n_drops)
        else: 
            n_pairs = len(active_wires)//2
        new_active = []
        for p in range(n_pairs): 
            c = active_wires[2*p] 
            t = active_wires[2*p+1] 
            new_active.append(c if keep == "control" else t)
        remaining=active_wires[2*n_pairs:]
        new_active.extend(remaining)
        active_wires = new_active
    return active_wires
