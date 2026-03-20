import os 
import time
import torch
import argparse
import numpy as np
from utils.helper import loadConfig
from components.normalizer import MeanStdNormalizer
from envs.env import make_env_human
from agents.QSAC import QSACActorAgent 
from agents.SAC import SACAgent

def get_args(): 
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", type=str, default="Classical")
    parser.add_argument("--env", type=str, default="Pendulum-v1")
    parser.add_argument("--best", type=bool, default=True)
    parser.add_argument("--episodes", type=int, default=10)
    return parser.parse_args()

def getConfigDir(train_type, env_name):
    logDir = f"logs/log/{train_type}/{env_name}"
    for file in os.listdir(logDir): 
        if file.endswith(".yaml"): 
            return os.path.join(logDir, file)
    return None

def getModelDir(train_type, env_name, norm=None, best=False): 
    normDir = None 
    if not best: 
        modelDir = f"results/models/{train_type}/{env_name}/sac_final.pt"
        if norm: 
            normDir = f"results/models/{train_type}/{env_name}/sac_best_obsnorm.pt"
    else : 
        modelDir = f"results/best/{train_type}/{env_name}/sac_best.pt"
        if norm: 
            normDir = f"results/best/{train_type}/{env_name}/sac_best_obsnorm.pt"
    return modelDir, normDir

if __name__ == "__main__": 
    args = get_args()
    configDir = getConfigDir(args.type, args.env)
    if configDir is None: 
        raise FileNotFoundError(f"Cannot found config file for {args.env} [{args.type}]")
    if args.type == "Classical": 
        config = loadConfig(configDir=configDir)
        env_kwargs = config["env"].get("kwargs", {}) or {}
        modelDir, normDir = getModelDir(args.type, args.env, config["normalizer"]["normalize_obs"], args.best)
        agent = SACAgent(config) 
        agent.load_model(modelDir)
        normalizer = None
        if normDir: 
            normalizer=MeanStdNormalizer(read_only=True) 
            norm_state = torch.load(normDir, map_location="cpu", weights_only=False)
            normalizer.load_state_dict(norm_state)
        env = make_env_human(args.env, **env_kwargs)
        obs, _ = env.reset() 
        for ep in range(args.episodes):
            obs, _ = env.reset()
            done = False
            ep_reward = 0.0
            while not done:
                obs_input = obs
                if normalizer is not None:
                    obs_input = normalizer(obs)
                    if obs_input.ndim == 2 and obs_input.shape[0] == 1:
                        obs_input = obs_input[0]
                action = agent.act(obs_input, deterministic=True)
                action = np.atleast_1d(action).astype(np.float32)
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                ep_reward += reward
                time.sleep(0.02)
            print(f"Episode {ep+1}: reward = {ep_reward:.2f}")
    else: 
        pass
