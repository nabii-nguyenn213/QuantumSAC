import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, max_size, obs_shape, act_dim):
        if isinstance(obs_shape, int):
            obs_shape = (obs_shape,)
        else:
            obs_shape = tuple(obs_shape)

        self.memory_size = int(max_size)
        self.memory_counter = 0
        self.obs_shape = obs_shape
        self.act_dim = int(act_dim)

        self.state_memory = np.zeros((self.memory_size, *obs_shape), dtype=np.float32)
        self.next_state_memory = np.zeros((self.memory_size, *obs_shape), dtype=np.float32)
        self.action_memory = np.zeros((self.memory_size, act_dim), dtype=np.float32)
        self.reward_memory = np.zeros((self.memory_size, 1), dtype=np.float32)
        self.terminal_memory = np.zeros((self.memory_size, 1), dtype=np.float32)

    def store_transition(self, state, action, reward, next_state, done):
        index = self.memory_counter % self.memory_size
        self.state_memory[index] = np.asarray(state, dtype=np.float32)
        self.next_state_memory[index] = np.asarray(next_state, dtype=np.float32)
        self.action_memory[index] = np.asarray(action, dtype=np.float32)
        self.reward_memory[index] = np.asarray(reward, dtype=np.float32)
        self.terminal_memory[index] = float(done)
        self.memory_counter += 1

    def __len__(self):
        return min(self.memory_counter, self.memory_size)

    def can_sample(self, batch_size):
        return len(self) >= batch_size

    def sample_buffer(self, batch_size, device="cpu"):
        max_mem = len(self)
        if max_mem < batch_size:
            raise ValueError(f"Not enough samples in replay buffer: {max_mem} < {batch_size}")

        batch = np.random.randint(0, max_mem, size=batch_size)

        return {
            "obs": torch.as_tensor(self.state_memory[batch], dtype=torch.float32, device=device),
            "act": torch.as_tensor(self.action_memory[batch], dtype=torch.float32, device=device),
            "rew": torch.as_tensor(self.reward_memory[batch], dtype=torch.float32, device=device),
            "next_obs": torch.as_tensor(self.next_state_memory[batch], dtype=torch.float32, device=device),
            "done": torch.as_tensor(self.terminal_memory[batch], dtype=torch.float32, device=device),
        }

    def state_dict(self):
        return {
            "memory_size": self.memory_size,
            "memory_counter": self.memory_counter,
            "obs_shape": self.obs_shape,
            "act_dim": self.act_dim,
            "state_memory": self.state_memory.copy(),
            "next_state_memory": self.next_state_memory.copy(),
            "action_memory": self.action_memory.copy(),
            "reward_memory": self.reward_memory.copy(),
            "terminal_memory": self.terminal_memory.copy(),
        }

    def load_state_dict(self, state):
        self.memory_size = int(state["memory_size"])
        self.memory_counter = int(state["memory_counter"])
        self.obs_shape = tuple(state["obs_shape"])
        self.act_dim = int(state["act_dim"])

        self.state_memory = np.asarray(state["state_memory"], dtype=np.float32).copy()
        self.next_state_memory = np.asarray(state["next_state_memory"], dtype=np.float32).copy()
        self.action_memory = np.asarray(state["action_memory"], dtype=np.float32).copy()
        self.reward_memory = np.asarray(state["reward_memory"], dtype=np.float32).copy()
        self.terminal_memory = np.asarray(state["terminal_memory"], dtype=np.float32).copy()
