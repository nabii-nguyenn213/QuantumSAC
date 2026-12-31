import os
import time
import numpy as np
import torch

from experiments.BaseExperiment import BaseExperiment
from components.replaybuffer import ReplayBuffer
from envs.env import make_env

from agents.QSAC_Actor import QSACActorAgent
from agents.QSAC_Critic import QSACCriticAgent
from agents.FullQSAC import FullQSACAgent


class QuantumSACExperiment(BaseExperiment):
    def __init__(self, config, rank=None):
        super().__init__(config, rank)

        max_episode_steps = self._get("env.max_episode_steps", 0)
        self.env_kwargs = self._get("env.kwargs", {}) or {}
        self.reward_scaler = self._get("env.reward_scaler", 1.0)

        self.env = make_env(
            self.env_id,
            max_episode_steps=max_episode_steps,
            reward_scaler=self.reward_scaler,
            **self.env_kwargs,
        )
        self.obs, _ = self.env.reset(seed=self.seed)
        self.env.action_space.seed(self.seed)

        assert len(self.env.observation_space.shape) == 1, \
            "QuantumSACExperiment currently expects vector observations."
        assert len(self.env.action_space.shape) == 1, \
            "QuantumSACExperiment currently expects continuous 1D Box action space."

        self.obs_dim = self.env.observation_space.shape[0]
        self.act_dim = self.env.action_space.shape[0]

        mode = str(self._get("train.mode", "actor")).lower()
        if mode == "actor":
            self.agent = QSACActorAgent(self.config)
        elif mode == "critic":
            self.agent = QSACCriticAgent(self.config)
        elif mode == "actorcritic":
            self.agent = FullQSACAgent(self.config)
        else:
            raise ValueError(f"Unsupported train.mode: {mode}")

        self.replay_buffer = ReplayBuffer(
            max_size=self.memory_size,
            obs_shape=self.env.observation_space.shape,
            act_dim=self.act_dim,
        )

        self.update_obs_stats(self.obs)
        self.last_log_info = None

    def _random_policy_action(self):
        return np.random.uniform(
            low=-1.0,
            high=1.0,
            size=(self.act_dim,),
        ).astype(np.float32)

    def _policy_to_env_action(self, policy_action):
        low = self.env.action_space.low
        high = self.env.action_space.high
        action_scale = 0.5 * (high - low)
        action_bias = 0.5 * (high + low)
        env_action = action_bias + action_scale * policy_action
        return np.clip(env_action, low, high)

    def _build_train_batch(self):
        batch = self.replay_buffer.sample_buffer(self.batch_size, device=self.agent.device)
        batch["obs"] = self.normalize_obs_batch_torch(batch["obs"])
        batch["next_obs"] = self.normalize_obs_batch_torch(batch["next_obs"])
        return batch

    def _save(self, path):
        ckpt = {
            "global_step": self.global_step,
            "episode_idx": self.episode_idx,
            "best_eval_return": self.best_eval_return,
            "config": self.config,

            "actor_critic_nets": self.agent.net.state_dict(),
            "target_critic1": self.agent.target_critic1.state_dict(),
            "target_critic2": self.agent.target_critic2.state_dict(),

            "actor_optim": self.agent.actor_optimizer.state_dict(),
            "critic1_optim": self.agent.critic1_optimizer.state_dict(),
            "critic2_optim": self.agent.critic2_optimizer.state_dict(),

            "auto_entropy": getattr(self.agent, "auto_entropy", False),
            "log_alpha": (
                self.agent.log_alpha.detach().cpu()
                if getattr(self.agent, "log_alpha", None) is not None
                else None
            ),
            "alpha_optim": (
                self.agent.alpha_optimizer.state_dict()
                if getattr(self.agent, "alpha_optimizer", None) is not None
                else None
            ),

            "replay_buffer": self.replay_buffer.state_dict(),
        }
        torch.save(ckpt, path)

        if self.obs_normalizer is not None:
            norm_path = path.replace(".pt", "_obsnorm.pt")
            self.save_normalizer(norm_path)

    def _load(self, path):
        ckpt = torch.load(path, map_location=self.agent.device, weights_only=False)

        self.agent.net.load_state_dict(ckpt["actor_critic_nets"])
        self.agent.target_critic1.load_state_dict(ckpt["target_critic1"])
        self.agent.target_critic2.load_state_dict(ckpt["target_critic2"])

        self.agent.actor_optimizer.load_state_dict(ckpt["actor_optim"])
        self.agent.critic1_optimizer.load_state_dict(ckpt["critic1_optim"])
        self.agent.critic2_optimizer.load_state_dict(ckpt["critic2_optim"])

        if ckpt.get("auto_entropy", False) and ckpt.get("log_alpha", None) is not None:
            if getattr(self.agent, "log_alpha", None) is not None:
                self.agent.log_alpha.data.copy_(ckpt["log_alpha"].to(self.agent.device))
            if getattr(self.agent, "alpha_optimizer", None) is not None and ckpt.get("alpha_optim", None) is not None:
                self.agent.alpha_optimizer.load_state_dict(ckpt["alpha_optim"])

        self.global_step = int(ckpt.get("global_step", 0))
        self.episode_idx = int(ckpt.get("episode_idx", 0))
        self.best_eval_return = float(ckpt.get("best_eval_return", -np.inf))

        if ckpt.get("replay_buffer", None) is not None:
            self.replay_buffer.load_state_dict(ckpt["replay_buffer"])

        norm_path = path.replace(".pt", "_obsnorm.pt")
        if self.obs_normalizer is not None and os.path.isfile(norm_path):
            self.load_normalizer(norm_path)

    @torch.no_grad()
    def evaluate(self):
        max_episode_steps = self._get("env.max_episode_steps", 0)

        eval_env = make_env(
            self.env_id,
            max_episode_steps=max_episode_steps,
            reward_scaler=self.reward_scaler,
            **self.env_kwargs,
        )

        returns = []
        for ep in range(self.eval_episodes):
            obs, _ = eval_env.reset(seed=self.seed + 1000 + ep)
            done = False
            ep_return = 0.0

            while not done:
                obs_in = self.normalize_obs_single(obs)
                policy_action = self.agent.act(obs_in, deterministic=True)
                env_action = self._policy_to_env_action(policy_action)

                obs, reward, terminated, truncated, _ = eval_env.step(env_action)
                done = terminated or truncated
                ep_return += reward

            returns.append(ep_return)

        eval_env.close()
        return float(np.mean(returns))

    def run(self):
        self._setup_dirs()
        self._init_logger()

        resume_path = self._resolve_resume_path()
        if resume_path is not None:
            self._load(resume_path)
            self.logger.best_eval_return = self.best_eval_return
            self.logger.info(f"[RESUME MODE] Continuing run: {self.current_run_id}")
            self.logger.info(f"Resumed from: {resume_path}")
            self.logger.info(
                f"Resume state: step={self.global_step}, "
                f"episode={self.episode_idx}, "
                f"buffer_size={len(self.replay_buffer)}, "
                f"best_eval_return={self.best_eval_return}"
            )

        self.logger.info(f"Initialized QuantumSACExperiment on {self.env_id}")
        self.logger.info(f"Rank {self.rank} using seed {self.seed}")

        # Wall-clock checkpoint timer.
        # Starts fresh for every HPCC job, including resumed jobs.
        next_time_save = time.monotonic() + self.save_every_seconds

        try:
            while self.global_step < self.total_timesteps:
                if self.global_step < self.learning_start:
                    policy_action = self._random_policy_action()
                else:
                    obs_in = self.normalize_obs_single(self.obs)
                    policy_action = self.agent.act(obs_in, deterministic=False)

                env_action = self._policy_to_env_action(policy_action)
                next_obs, reward, terminated, truncated, info = self.env.step(env_action)
                done = terminated or truncated

                self.update_obs_stats(next_obs)

                self.replay_buffer.store_transition(
                    state=self.obs,
                    action=policy_action,
                    reward=reward,
                    next_state=next_obs,
                    done=done,
                )

                self.obs = next_obs
                self.episode_reward += reward
                self.episode_len += 1
                self.global_step += 1

                if self.replay_buffer.memory_counter >= max(self.batch_size, self.learning_start):
                    for _ in range(self.gradient_step):
                        batch = self._build_train_batch()
                        self.last_log_info = self.agent.update(batch)

                if self.global_step % self.log_every == 0 and self.last_log_info is not None:
                    self.logger.log_train(
                        step=self.global_step,
                        metrics=self.last_log_info,
                        print_to_console=(self.rank is None or self.rank == 0),
                    )

                # if self.global_step > 0 and self.global_step >= self.learning_start and (self.global_step - self.learning_start) % self.save_every == 0:
                #     ckpt_path = os.path.join(self.ckpt_dir, f"qsac_step_{self.global_step}.pt")
                #     self._save(ckpt_path)
                #     self.logger.log_checkpoint(ckpt_path, step=self.global_step, kind="checkpoint")

                # ============================================================
                # CHECKPOINTING
                # ============================================================

                # 1. Step-based checkpoint
                # Start checkpointing from learning_start.
                step_save_due = (
                    self.global_step >= self.learning_start
                    and
                    (self.global_step - self.learning_start) % self.save_every == 0
                )

                # 2. Wall-clock checkpoint
                now = time.monotonic()

                time_save_due = (
                    self.save_every_seconds > 0
                    and now >= next_time_save
                )

                # Save once if either condition is satisfied
                if step_save_due or time_save_due:

                    ckpt_path = os.path.join(
                        self.ckpt_dir,
                        f"qsac_step_{self.global_step}.pt"
                    )

                    save_start = time.monotonic()

                    self._save(ckpt_path)

                    save_duration = time.monotonic() - save_start

                    if step_save_due and time_save_due:
                        trigger = "step+time"
                    elif step_save_due:
                        trigger = "step"
                    else:
                        trigger = "time"

                    self.logger.info(
                        f"[CHECKPOINT] "
                        f"step={self.global_step} "
                        f"trigger={trigger} "
                        f"save_time={save_duration:.2f}s"
                    )

                    self.logger.log_checkpoint(
                        ckpt_path,
                        step=self.global_step,
                        kind="checkpoint"
                    )

                    # Only advance the wall-clock schedule when the
                    # time-based checkpoint was actually due.
                    if time_save_due:
                        next_time_save += self.save_every_seconds

                        # Avoid immediately saving again if training/save
                        # was delayed by more than one interval.
                        while next_time_save <= time.monotonic():
                            next_time_save += self.save_every_seconds


                if self.global_step > 0 and self.global_step>=self.learning_start and (self.global_step-self.learning_start) % self.eval_every == 0:
                    avg_return = self.evaluate()
                    is_best = self.logger.log_eval(self.global_step, avg_return)
                    self.best_eval_return = self.logger.best_eval_return

                    if is_best:
                        best_path = os.path.join(self.best_dir, "qsac_best.pt")
                        self._save(best_path)
                        self.logger.log_checkpoint(best_path, step=self.global_step, kind="best")

                if done:
                    episodic_return = info.get("episodic_return", self.episode_reward)
                    self.episode_idx += 1

                    self.logger.log_episode(
                        episode=self.episode_idx,
                        step=self.global_step,
                        episodic_return=episodic_return,
                        episode_length=self.episode_len,
                    )

                    self.obs, _ = self.env.reset()
                    self.update_obs_stats(self.obs)
                    self.reset_episode_stats()

            final_path = os.path.join(self.model_dir, "qsac_final.pt")
            self._save(final_path)
            self.logger.log_checkpoint(final_path, step=self.global_step, kind="final_model")

        finally:
            self.close()
            self.env.close()

    def run_test(self):
        print("\n===== DEBUG: RUN 1 EPISODE ONLY =====")
        episode_start_time = time.perf_counter()
        step_times = []
        update_times = []
        step_count = 0

        # reset env to be safe
        self.obs, _ = self.env.reset(seed=self.seed)
        self.update_obs_stats(self.obs)
        self.reset_episode_stats()

        while True:
            t0_step = time.perf_counter()

            # ===== ACTION =====
            if self.global_step < self.learning_start:
                policy_action = self._random_policy_action()
            else:
                obs_in = self.normalize_obs_single(self.obs)
                policy_action = self.agent.act(obs_in, deterministic=False)

            env_action = self._policy_to_env_action(policy_action)

            # ===== ENV STEP =====
            next_obs, reward, terminated, truncated, info = self.env.step(env_action)
            done = terminated or truncated

            self.update_obs_stats(next_obs)

            self.replay_buffer.store_transition(
                state=self.obs,
                action=policy_action,
                reward=reward,
                next_state=next_obs,
                done=done,
            )

            self.obs = next_obs
            self.episode_reward += reward
            self.episode_len += 1
            self.global_step += 1

            # ===== UPDATE =====
            if self.replay_buffer.memory_counter >= max(self.batch_size, self.learning_start):
                t0_update = time.perf_counter()

                for _ in range(self.gradient_step):
                    batch = self._build_train_batch()
                    self.last_log_info = self.agent.update(batch)

                update_times.append(time.perf_counter() - t0_update)

            # ===== STEP TIME =====
            step_times.append(time.perf_counter() - t0_step)
            step_count += 1

            if done:
                break

        # ===== RESULT =====
        episode_time = time.perf_counter() - episode_start_time

        print("\n===== RESULT =====")
        print(f"Episode steps        : {step_count}")
        print(f"Episode total time   : {episode_time:.4f} s")
        print(f"Avg step time        : {sum(step_times)/len(step_times):.6f} s")

        if len(update_times) > 0:
            print(f"Update calls         : {len(update_times)}")
            print(f"Avg update time      : {sum(update_times)/len(update_times):.6f} s")
            print(f"Total update time    : {sum(update_times):.4f} s")
        else:
            print("No updates performed (maybe learning_start too large)")
