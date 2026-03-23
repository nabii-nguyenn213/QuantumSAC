import copy 
import torch 
import numpy as np
import torch.nn as nn 
import torch.nn.functional as F 
import torch.optim as optim 
from utils.helper import getObsActDim, getActionLimit
from components.qnetworks import QuantumActorDoubleQCriticNet

class QSACActorAgent: 
    def __init__(self, config): 
        self.config = config 
        self.device = config["train"]["device"]
        if self.device == "auto": 
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gamma = config["train"]["gamma"]
        self.tau   = config["train"]["tau"]
        env_kwargs = config["env"].get("kwargs", {})
        obs_dim, act_dim = getObsActDim(config["env"]["name"], **env_kwargs)
        action_lim = config["env"].get("action_lim", getActionLimit(config["env"]["name"], **env_kwargs))

        qnn_layers = config["train"]["qnn_layers"] 
        qnn_type   = config["train"]["qnn_type"]
        pooling_type = config["train"].get("pooling_type", None) 

        QPU_device = config["train"]["QPU_device"]
        torch_device = config["train"].get("torch_device", "cpu")
        rsample = config["train"].get("rsample", True) 

        actor_lr = config["train"]["optimizer"]["actor_lr"]
        critic_lr = config["train"]["optimizer"]["critic_lr"]
    
        prenet_size_actor     = config["train"].get("prenet_size_actor", None)
        postnet_size_actor    = config["train"].get("postnet_size_actor", None)
        hidden_size_critic    = config["train"].get("hidden_size_critic", [64, 64])
        hidden_act_cri        = config["train"].get("hidden_act_cri", "ReLU")
        hidden_act_pre_actor  = config["train"].get("hidden_act_pre_actor", "ReLU")
        hidden_act_post_actor = config["train"].get("hidden_act_post_actor", "ReLU")
        output_act_cri        = config["train"].get("output_act_cri", "Linear")
        output_act_pre_actor  = config["train"].get("output_act_pre_actor", "Linear")
        output_act_post_actor = config["train"].get("output_act_post_actor", "Linear")

        self.net = QuantumActorDoubleQCriticNet(obs_dim, act_dim, action_lim, qnn_layers, qnn_type, 
                                                pooling_type, QPU_device, torch_device, rsample, 
                                                prenet_size=prenet_size_actor, hidden_pre_act=hidden_act_pre_actor, 
                                                out_pre_act=output_act_pre_actor, postnet_size=postnet_size_actor, 
                                                hidden_post_act=hidden_act_post_actor,out_post_act=output_act_post_actor,
                                                hidden_size_cri=hidden_size_critic, hidden_act_cri=hidden_act_cri, out_act_cri=
                                                output_act_cri).to(self.device)
        # Target critic
        self.target_critic1 = copy.deepcopy(self.net.critic1).to(self.device) 
        self.target_critic2 = copy.deepcopy(self.net.critic2).to(self.device) 

        for p in self.target_critic1.parameters(): 
            p.requires_grad = False 
        for p in self.target_critic2.parameters(): 
            p.requires_grad = False 

        # Auto Entropy 
        self.auto_entropy = config["train"].get("auto_entropy", False)
        self.fixed_alpha = config["train"]["alpha"]
        self.target_entropy = float(config["train"].get("target_entropy", -act_dim))
        
        if self.auto_entropy: 
            init_alpha = float(config["train"].get("init_alpha", self.fixed_alpha))
            alpha_lr   = float(config["train"]["optimizer"].get("alpha_lr", actor_lr))
            self.log_alpha = torch.tensor(np.log(init_alpha), dtype=torch.float32, device=self.device, requires_grad=True)
        else : 
            self.log_alpha = None 

        # Optimizer 
        if config["train"]["optimizer"]["name"] == "Adam": 
            self.actor_optimizer = optim.Adam(self.net.actor.parameters(), lr=actor_lr) 
            self.critic1_optimizer = optim.Adam(self.net.critic1.parameters(), lr=critic_lr) 
            self.critic2_optimizer = optim.Adam(self.net.critic2.parameters(), lr=critic_lr) 
            if self.auto_entropy: 
                self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)
            else : 
                self.alpha_optimizer = None
        else: 
            raise ValueError(f'Unsupported optimizer {config["train"]["optimizer"]["name"]}')

    @torch.no_grad()
    def act(self, obs, deterministic=False): 
        if not torch.is_tensor(obs): 
            obs = torch.tensor(obs, dtype=torch.float32, device=self.device)
        if deterministic: 
            action = self.net.act_deterministic(obs)
        else: 
            action, _, _ = self.net.sample_action(obs)
        return action.squeeze(0).cpu().numpy()

    def get_alpha(self): 
        if self.auto_entropy: 
            return self.log_alpha.exp()
        return torch.tensor(self.fixed_alpha, dtype=torch.float32, device=self.device)

    def update(self, batch):
        """
        batch should be a dict:
        {
            "obs":      tensor (B, obs_dim),
            "act":      tensor (B, act_dim),
            "rew":      tensor (B, 1) or (B,),
            "next_obs": tensor (B, obs_dim),
            "done":     tensor (B, 1) or (B,)
        }
        """
        obs      = batch["obs"].to(self.device)
        act      = batch["act"].to(self.device)
        rew      = batch["rew"].to(self.device)
        next_obs = batch["next_obs"].to(self.device)
        done     = batch["done"].to(self.device)

        if rew.dim() == 1:
            rew = rew.unsqueeze(-1)
        if done.dim() == 1:
            done = done.unsqueeze(-1)
        alpha = self.get_alpha().detach()
        with torch.no_grad():
            next_action, next_log_pi, _ = self.net.sample_action(next_obs)
            if next_log_pi.dim() == 1:
                next_log_pi = next_log_pi.unsqueeze(-1)

            target_q1_next, target_q2_next = self.target_getQvalues(next_obs, next_action)
            target_q_next = torch.min(target_q1_next, target_q2_next)
            target = rew + self.gamma * (1.0 - done) * (target_q_next - alpha * next_log_pi)

        current_q1, current_q2 = self.net.getQvalues(obs, act)

        q1_loss = F.mse_loss(current_q1, target)
        q2_loss = F.mse_loss(current_q2, target)
        critic_loss = q1_loss + q2_loss

        self.critic1_optimizer.zero_grad()
        self.critic2_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.critic1.parameters(), 5.0) # clip gradient
        torch.nn.utils.clip_grad_norm_(self.net.critic2.parameters(), 5.0) # clip gradient
        self.critic1_optimizer.step()
        self.critic2_optimizer.step()

        new_action, log_pi, _ = self.net.sample_action(obs)
        if log_pi.dim() == 1:
            log_pi = log_pi.unsqueeze(-1)

        # freeze critics during action step 
        for p in self.net.critic1.parameters(): 
            p.requires_grad = False 
        for p in self.net.critic2.parameters(): 
            p.requires_grad = False 

        q1_new, q2_new = self.net.getQvalues(obs, new_action)
        q_new = torch.min(q1_new, q2_new)

        actor_loss = (alpha * log_pi - q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.actor.parameters(), 1.0) # clip gradient
        self.actor_optimizer.step()
        # unfreeze critics
        for p in self.net.critic1.parameters(): 
            p.requires_grad = True 
        for p in self.net.critic2.parameters(): 
            p.requires_grad = True

        # Alpha update 
        alpha_loss = None 
        if self.auto_entropy: 
            alpha_current = self.get_alpha()
            alpha_loss = -(self.log_alpha*(log_pi.detach() + self.target_entropy)).mean()

            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step() 

        self.soft_update(self.target_critic1, self.net.critic1)
        self.soft_update(self.target_critic2, self.net.critic2)

        return {
            "critic_loss": critic_loss.item(),
            "q1_loss": q1_loss.item(),
            "q2_loss": q2_loss.item(),
            "actor_loss": actor_loss.item(),
            "q1_mean": current_q1.mean().item(),
            "q2_mean": current_q2.mean().item(),
            "log_pi_mean": log_pi.mean().item(), 
            "alpha" : self.get_alpha().detach().item(), 
            "alpha_loss" : alpha_loss.item() if alpha_loss is not None else 0.0
        }

    def target_getQvalues(self, obs, act):
        q1 = self.target_critic1(obs, act)
        q2 = self.target_critic2(obs, act)
        return q1, q2

    @torch.no_grad()
    def soft_update(self, target_net, source_net):
        for target_param, source_param in zip(target_net.parameters(), source_net.parameters()):
            target_param.data.copy_(
                self.tau * source_param.data + (1.0 - self.tau) * target_param.data
            )

    def save_model(self):
        torch.save({
            "actor_critic_nets": self.net.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
            "actor_optim": self.actor_optimizer.state_dict(),
            "critic1_optim": self.critic1_optimizer.state_dict(),
            "critic2_optim": self.critic2_optimizer.state_dict(), 
            "auto_entropy" : self.auto_entropy, 
            "log_alpha" : self.log_alpha, 
            "alpha_optim" : self.alpha_optimizer.state_dict() if self.alpha_optimizer is not None else None 
        }, self.config["dir"]["model"])

    def load_model(self, path):
        model = torch.load(path, map_location=self.device)
        self.net.load_state_dict(model["actor_critic_nets"])
        self.target_critic1.load_state_dict(model["target_critic1"])
        self.target_critic2.load_state_dict(model["target_critic2"])
        self.actor_optimizer.load_state_dict(model["actor_optim"])
        self.critic1_optimizer.load_state_dict(model["critic1_optim"])
        self.critic2_optimizer.load_state_dict(model["critic2_optim"])

        self.auto_entropy = model.get("auto_entropy", False) 
        if self.auto_entropy and model.get("log_alpha", None) is not None: 
            self.log_alpha.data.copy_(model["log_alpha"].to(self.device))
            if self.alpha_optimizer is not None and model.get("alpha_optim", None) is not None: 
                self.alpha_optimizer.load_state_dict(model["alpha_optim"])
