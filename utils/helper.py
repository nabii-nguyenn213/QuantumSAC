import os
import torch 
import numpy as np
from omegaconf import OmegaConf
import gymnasium as gym 
from gymnasium.spaces import Box, Discrete
from typing import Sequence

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
def _normalize_n_drops(n_drops, qnn_layers):
    """
    Convert n_drops into a per-layer list.

    Examples:
        n_drops = 2              -> [2, 2, 2, ...]
        n_drops = [1, 2, 1, 0]   -> [1, 2, 1, 0]
    """
    if isinstance(n_drops, bool):
        raise TypeError("n_drops must be int or list[int], not bool.")

    if isinstance(n_drops, int):
        if n_drops < 0:
            raise ValueError("n_drops must be >= 0.")
        return [n_drops] * qnn_layers

    if isinstance(n_drops, Sequence) and not isinstance(n_drops, (str, bytes)):
        n_drops = list(n_drops)

        if len(n_drops) != qnn_layers:
            raise ValueError(
                f"When n_drops is a list, its length must equal qnn_layers. "
                f"Got len(n_drops)={len(n_drops)}, qnn_layers={qnn_layers}."
            )

        for i, drop in enumerate(n_drops):
            if isinstance(drop, bool) or not isinstance(drop, int):
                raise TypeError(
                    f"n_drops[{i}] must be an integer, got {type(drop)}."
                )

            if drop < 0:
                raise ValueError(f"n_drops[{i}] must be >= 0.")

        return n_drops

    raise TypeError("n_drops must be either int or list[int].")


def _get_layer_n_pairs(strategy, n_active, layer_n_drops):
    """
    Decide how many pooling pairs should be applied at one layer.

    standard:
        Pool every possible pair.

    partial:
        Pool at most layer_n_drops pairs.

    scheduled:
        Pool n_drops[i] pairs at layer i.
    """
    max_pairs = n_active // 2

    if strategy == "standard":
        return max_pairs

    if strategy in ["partial", "scheduled"]:
        return min(max_pairs, layer_n_drops)

    raise ValueError(f"Unsupported pooling strategy: {strategy}")


def _pool_active_wires_once(active_wires, strategy, layer_n_drops, keep="control"):
    """
    Predict which wires remain active after one pooling layer.
    """
    n_active = len(active_wires)

    n_pairs = _get_layer_n_pairs(
        strategy=strategy,
        n_active=n_active,
        layer_n_drops=layer_n_drops,
    )

    if n_pairs <= 0:
        return active_wires

    new_active_wires = []

    for pair_idx in range(n_pairs):
        control = active_wires[2 * pair_idx]
        target = active_wires[2 * pair_idx + 1]

        if keep == "control":
            new_active_wires.append(control)
        elif keep == "target":
            new_active_wires.append(target)
        else:
            raise ValueError(f"Unsupported keep={keep}")

    unpooled_start = 2 * n_pairs
    new_active_wires.extend(active_wires[unpooled_start:])

    return new_active_wires


def _compute_final_active_wires(
    n_qubits,
    qnn_layers,
    strategy,
    n_drops,
    keep="control",
):
    """
    Compute final active wires after all pooling layers.
    """
    n_drops_per_layer = _normalize_n_drops(n_drops, qnn_layers)

    active_wires = list(range(n_qubits))

    for i in range(qnn_layers):
        active_wires = _pool_active_wires_once(
            active_wires=active_wires,
            strategy=strategy,
            layer_n_drops=n_drops_per_layer[i],
            keep=keep,
        )

    return active_wires


def _compute_active_dims_per_layer(
    n_qubits,
    qnn_layers,
    strategy,
    n_drops,
    keep="control",
):
    """
    Compute number of active wires before each VQC layer.

    Example:
        n_qubits = 8
        qnn_layers = 4
        strategy = "scheduled"
        n_drops = [1, 2, 1, 0]

    active_dims could become:
        [8, 7, 5, 4]
    """
    n_drops_per_layer = _normalize_n_drops(n_drops, qnn_layers)

    active_wires = list(range(n_qubits))
    active_dims = []

    for i in range(qnn_layers):
        active_dims.append(len(active_wires))

        active_wires = _pool_active_wires_once(
            active_wires=active_wires,
            strategy=strategy,
            layer_n_drops=n_drops_per_layer[i],
            keep=keep,
        )

    return active_dims
