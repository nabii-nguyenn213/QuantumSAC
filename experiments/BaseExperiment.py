import os
import time
import random
import copy
import numpy as np
from glob import glob
from datetime import datetime
import torch
from abc import ABC, abstractmethod

from utils.helper import loadConfig, ensure_dir, get_device
from utils.logger import Logger
from components.normalizer import MeanStdNormalizer

try:
    from omegaconf import OmegaConf
except Exception:
    OmegaConf = None


class BaseExperiment(ABC):
    def __init__(self, config, rank=None):
        if isinstance(config, str):
            self.config = loadConfig(config)
        else:
            self.config = config

        self.rank = rank
        self.device = self._get("train.device", "auto")
        if self.device == "auto":
            self.device = get_device()

        self.env_id = self._get("env.name")
        if self.env_id is None:
            raise ValueError("config['env']['name'] is required")

        # -----------------------------
        # Train config
        # -----------------------------
        self.total_timesteps = int(self._get("train.total_timesteps", 0))
        self.batch_size = int(self._get("train.batch_size", 128))
        self.memory_size = int(self._get("train.memory_size", 100000))
        self.learning_start = int(self._get("train.learning_start", 1000))
        self.gradient_step = int(self._get("train.gradient_step", 1))
        self.seed = int(self._get("train.seed", 42))
        if self.rank is not None:
            self.seed += self.rank
        self.show_tb = bool(self._get("train.show_tb", False))
        self.run_name = self._get("train.run_name", self.__class__.__name__)

        # -----------------------------
        # Eval config
        # -----------------------------
        self.eval_every = int(self._get("eval.eval_every", self._get("train.eval_every", 5000)))
        self.save_every = int(self._get("eval.save_every", self._get("train.save_every", 5000)))
        self.save_every_hours = int(self._get("eval.save_every_hours", self._get("train.save_every_hours, 12")))
        self.save_every_seconds = self.save_every_hours *  60 * 60
        self.log_every = int(self._get("eval.log_every", self._get("train.log_every", 1000)))
        self.eval_episodes = int(self._get("eval.eval_episodes", self._get("train.eval_episodes", 5)))

        # -----------------------------
        # Normalizer config
        # -----------------------------
        self.normalize_obs = bool(self._get("normalizer.normalize_obs", self._get("train.normalize_obs", False)))
        self.obs_norm_clip = float(self._get("normalizer.obs_norm_clip", self._get("train.obs_norm_clip", 10.0)))
        self.obs_norm_epsilon = float(self._get("normalizer.obs_norm_epsilon", self._get("train.obs_norm_epsilon", 1e-8)))

        # -----------------------------
        # Resume config
        # -----------------------------
        self.resume_config = self._get("resume", {}) or {}
        self.resume_run_id = self.resume_config.get("run_id", None)
        self.resume_type = self.resume_config.get("type", "latest")

        # -----------------------------
        # Run ID / Dirs
        # -----------------------------
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if self.resume_run_id is not None:
            self.current_run_id = self._infer_full_run_id(self.resume_run_id)
        else:
            self.current_run_id = f"{self.run_name}_{timestamp}"

        self.log_dir = os.path.join(self._get("dir.log"), self.current_run_id)
        self.ckpt_dir = os.path.join(self._get("dir.ckpt"), self.current_run_id)
        self.model_dir = os.path.join(self._get("dir.model"), self.current_run_id)
        self.best_dir = os.path.join(self._get("dir.best"), self.current_run_id)
        self.tb_dir = os.path.join(self._get("dir.tensorboard"), self.current_run_id)

        if self.rank is not None:
            rank_dir = f"rank_{self.rank}"
            self.log_dir = os.path.join(self.log_dir, rank_dir)
            self.ckpt_dir = os.path.join(self.ckpt_dir, rank_dir)
            self.model_dir = os.path.join(self.model_dir, rank_dir)
            self.best_dir = os.path.join(self.best_dir, rank_dir)
            self.tb_dir = os.path.join(self.tb_dir, rank_dir)

        # -----------------------------
        # Runtime state
        # -----------------------------
        self.start_time = time.time()
        self.global_step = 0
        self.episode_idx = 0
        self.best_eval_return = -np.inf

        self.env = None
        self.agent = None
        self.replay_buffer = None
        self.obs_normalizer = None

        self.obs = None
        self.obs_dim = None
        self.act_dim = None

        self.episode_reward = 0.0
        self.episode_len = 0

        # -----------------------------
        # Setup
        # -----------------------------
        self._set_seed()
        self._build_normalizer()

        self.logger = None

    def _get(self, path, default=None):
        keys = path.split(".")
        cur = self.config
        try:
            for key in keys:
                cur = cur[key]
            return cur
        except Exception:
            return default

    def _setup_dirs(self):
        for path in [self.log_dir, self.ckpt_dir, self.model_dir, self.best_dir, self.tb_dir]:
            if path is not None:
                os.makedirs(path, exist_ok=True)

    def _set_seed(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _build_normalizer(self):
        self.obs_normalizer = None
        if self.normalize_obs:
            self.obs_normalizer = MeanStdNormalizer(
                read_only=False,
                clip=self.obs_norm_clip,
                epsilon=self.obs_norm_epsilon,
            )

    def _infer_full_run_id(self, suffix):
        """
        User passes only timestamp suffix, e.g. 20260329_230408.
        Actual folder may be QSAC_Hopper-v5_20260329_230408.
        Search under dir.log for the full folder name.
        """
        root = self._get("dir.log")
        if not os.path.isdir(root):
            raise FileNotFoundError(f"Log root not found: {root}")

        matches = []
        for name in os.listdir(root):
            full = os.path.join(root, name)
            if os.path.isdir(full) and name.endswith(suffix):
                matches.append(name)

        if len(matches) == 0:
            raise FileNotFoundError(f"No run folder ending with '{suffix}' found in {root}")
        if len(matches) > 1:
            raise ValueError(f"Multiple run folders match '{suffix}' in {root}: {matches}")

        return matches[0]

    def _build_config_snapshot(self):
        if OmegaConf is not None:
            try:
                if OmegaConf.is_config(self.config):
                    cfg = OmegaConf.to_container(self.config, resolve=True)
                else:
                    cfg = copy.deepcopy(self.config)
            except Exception:
                cfg = copy.deepcopy(self.config)
        else:
            cfg = copy.deepcopy(self.config)

        cfg.setdefault("train", {})
        cfg["train"]["device"] = self.device
        cfg["train"]["seed"] = self.seed

        cfg.setdefault("resume", {})
        cfg["resume"]["run_id"] = self.resume_run_id
        cfg["resume"]["type"] = self.resume_type
        cfg["resume"]["resolved_run_id"] = self.current_run_id

        if self.obs_dim is not None:
            cfg["obs_dim"] = int(self.obs_dim)
        if self.act_dim is not None:
            cfg["act_dim"] = int(self.act_dim)

        return cfg

    def _init_logger(self):
        resume_mode = self.resume_run_id is not None

        self.logger = Logger(
            self.config,
            logdir=self.log_dir,
            tb_dir=self.tb_dir,
            run_name=self.run_name,
            config_to_save=None if resume_mode else self._build_config_snapshot(),
            resume=resume_mode,
        )

    def refresh_logger_config(self):
        if self.logger is not None:
            self.logger.update_config_to_save(self._build_config_snapshot())

    def update_obs_stats(self, obs):
        if self.obs_normalizer is None:
            return
        obs = np.asarray(obs, dtype=np.float32)
        was_read_only = self.obs_normalizer.read_only
        self.obs_normalizer.unset_read_only()
        _ = self.obs_normalizer(obs[None, :])
        if was_read_only:
            self.obs_normalizer.set_read_only()

    def normalize_obs_single(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        if self.obs_normalizer is None:
            return obs
        was_read_only = self.obs_normalizer.read_only
        self.obs_normalizer.set_read_only()
        out = self.obs_normalizer(obs[None, :])[0].astype(np.float32)
        if not was_read_only:
            self.obs_normalizer.unset_read_only()
        return out

    def normalize_obs_batch(self, obs_batch):
        obs_batch = np.asarray(obs_batch, dtype=np.float32)
        if self.obs_normalizer is None:
            return obs_batch
        was_read_only = self.obs_normalizer.read_only
        self.obs_normalizer.set_read_only()
        out = self.obs_normalizer(obs_batch).astype(np.float32)
        if not was_read_only:
            self.obs_normalizer.unset_read_only()
        return out

    def normalize_obs_batch_torch(self, obs_batch: torch.Tensor):
        if self.obs_normalizer is None or self.obs_normalizer.rms is None:
            return obs_batch

        mean = torch.as_tensor(
            self.obs_normalizer.rms.mean,
            dtype=obs_batch.dtype,
            device=obs_batch.device,
        )
        var = torch.as_tensor(
            self.obs_normalizer.rms.var,
            dtype=obs_batch.dtype,
            device=obs_batch.device,
        )
        out = (obs_batch - mean) / torch.sqrt(var + self.obs_norm_epsilon)
        return torch.clamp(out, -self.obs_norm_clip, self.obs_norm_clip)

    def reset_episode_stats(self):
        self.episode_reward = 0.0
        self.episode_len = 0

    def save_normalizer(self, path):
        if self.obs_normalizer is None:
            return
        torch.save(self.obs_normalizer.state_dict(), path)

    def load_normalizer(self, path):
        if self.obs_normalizer is None:
            return
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.obs_normalizer.load_state_dict(saved)

    def _find_run_folder_by_suffix(self, root_dir, run_suffix):
        if run_suffix is None:
            return None
        if not os.path.isdir(root_dir):
            raise FileNotFoundError(f"Directory not found: {root_dir}")

        candidates = []
        for name in os.listdir(root_dir):
            full = os.path.join(root_dir, name)
            if os.path.isdir(full) and name.endswith(run_suffix):
                candidates.append(full)

        if len(candidates) == 0:
            raise FileNotFoundError(
                f"No run folder ending with '{run_suffix}' found in {root_dir}"
            )
        if len(candidates) > 1:
            raise ValueError(
                f"Multiple run folders match '{run_suffix}' in {root_dir}: {candidates}"
            )
        return candidates[0]

    def _extract_step_from_ckpt_path(self, path):
        """
        Extract integer step from filenames like:
        qsac_step_5000.pt
        sac_step_30000.pt
        """
        name = os.path.basename(path)

        if not name.endswith(".pt"):
            return -1
        if name.endswith("_obsnorm.pt"):
            return -1

        stem = name[:-3]  # remove .pt
        parts = stem.split("_")

        # expected ..._step_<number>
        if len(parts) < 3:
            return -1

        try:
            return int(parts[-1])
        except ValueError:
            return -1

    def _resolve_resume_path(self):
        if self.resume_run_id is None:
            return None

        if self.resume_type == "latest":
            run_folder = self._find_run_folder_by_suffix(self._get("dir.ckpt"), self.resume_run_id)

            ckpt_files = glob(os.path.join(run_folder, "*.pt"))
            ckpt_files = [p for p in ckpt_files if not p.endswith("_obsnorm.pt")]

            if len(ckpt_files) == 0:
                raise FileNotFoundError(f"No checkpoint .pt files found in {run_folder}")

            ckpt_files.sort(key=self._extract_step_from_ckpt_path)
            return ckpt_files[-1]

        elif self.resume_type == "best":
            run_folder = self._find_run_folder_by_suffix(self._get("dir.best"), self.resume_run_id)
            best_files = glob(os.path.join(run_folder, "*.pt"))
            best_files = [p for p in best_files if not p.endswith("_obsnorm.pt")]

            if len(best_files) == 0:
                raise FileNotFoundError(f"No best checkpoint .pt files found in {run_folder}")

            return best_files[0]

        elif self.resume_type == "final":
            run_folder = self._find_run_folder_by_suffix(self._get("dir.model"), self.resume_run_id)
            final_files = glob(os.path.join(run_folder, "*.pt"))
            final_files = [p for p in final_files if not p.endswith("_obsnorm.pt")]

            if len(final_files) == 0:
                raise FileNotFoundError(f"No final model .pt files found in {run_folder}")

            return final_files[0]

        else:
            raise ValueError(f"Unsupported resume type: {self.resume_type}")

    def close(self):
        if self.logger is not None:
            self.logger.close()

    @abstractmethod
    def evaluate(self):
        raise NotImplementedError("evaluate() must be implemented in subclass")

    @abstractmethod
    def run(self):
        raise NotImplementedError("run() must be implemented in subclass")

    def save_model(self, save_path):
        pass

    def load_model(self, load_path):
        pass
