import numpy as np
import torch 
import torch.optim as optim
from agents.BaseQSAC import QSACAgent
from components.qnetworks import ActorQuantumDoubleQCriticNet, QuantumHybridCritic

class QSACCriticAgent(QSACAgent): 
    def __init__(self, config): 
        super().__init__(config)

        self.prenet_size_critic  = config["train"].get("prenet_size_critic", None)
        self.postnet_size_critic = config["train"].get("postnet_size_critic", None)
        self.hidden_size_actor   = config["train"].get("hidden_size_actor", [64, 64])

        self.hidden_act_actor    = config["train"].get("hidden_act_actor", "ReLU")
        self.output_act_actor    = config["train"].get("output_act_actor", "Linear")

        self.hidden_act_pre_cri  = config["train"].get("hidden_act_pre_cri", "ReLU")
        self.hidden_act_post_cri = config["train"].get("hidden_act_post_cri", "ReLU")
        self.output_act_pre_cri  = config["train"].get("output_act_pre_cri", "Linear")
        self.output_act_post_cri = config["train"].get("output_act_post_cri", "Linear")

        self.net = ActorQuantumDoubleQCriticNet(self.obs_dim, self.act_dim, self.qnn_layers, self.qnn_type, self.pooling_type, self.n_drops, self.seed, self.action_lim, self.QPU_device, 
                                                self.torch_device, self.prenet_size_critic, self.hidden_act_pre_cri, self.output_act_pre_cri, self.postnet_size_critic, 
                                                self.hidden_act_post_cri, self.output_act_post_cri, self.hidden_size_actor, self.hidden_act_actor, 
                                                self.output_act_actor).to(self.device)
        self.build_targets_and_optimizers()

    def build_targets_and_optimizers(self):
        self.target_critic1 = QuantumHybridCritic(self.obs_dim, self.act_dim, self.qnn_layers, self.qnn_type, pooling_type=self.pooling_type, n_drops=self.n_drops, mixing_seed=self.seed, QPU_device=self.QPU_device, 
                                                  torch_device=self.torch_device, prenet_size=self.prenet_size_critic, hidden_pre_act=self.hidden_act_pre_cri, out_pre_act=self.output_act_pre_cri, 
                                                  postnet_size=self.postnet_size_critic, hidden_post_act=self.hidden_act_post_cri, out_post_act=self.output_act_post_cri).to(self.device)
        self.target_critic2 = QuantumHybridCritic(self.obs_dim, self.act_dim, self.qnn_layers, self.qnn_type, pooling_type=self.pooling_type, n_drops=self.n_drops, mixing_seed=self.seed, QPU_device=self.QPU_device, 
                                                  torch_device=self.torch_device, prenet_size=self.prenet_size_critic, hidden_pre_act=self.hidden_act_pre_cri, out_pre_act=self.output_act_pre_cri, 
                                                  postnet_size=self.postnet_size_critic, hidden_post_act=self.hidden_act_post_cri, out_post_act=self.output_act_post_cri).to(self.device)
        self.target_critic1.load_state_dict(self.net.critic1.state_dict()) 
        self.target_critic2.load_state_dict(self.net.critic2.state_dict())

        for p in self.target_critic1.parameters(): 
            p.requires_grad = False 
        for p in self.target_critic2.parameters(): 
            p.requires_grad = False 

        # Auto Entropy 
        self.auto_entropy = self.config["train"].get("auto_entropy", False)
        self.fixed_alpha = self.config["train"]["alpha"]
        self.target_entropy = self.config["train"].get("target_entropy", "auto")
        self.target_entropy = float(-self.act_dim) if self.target_entropy == "auto" else float(self.target_entropy)
        
        if self.auto_entropy: 
            init_alpha = float(self.config["train"].get("init_alpha", self.fixed_alpha))
            alpha_lr   = float(self.config["train"]["optimizer"].get("alpha_lr", self.actor_lr))
            self.log_alpha = torch.tensor(np.log(init_alpha), dtype=torch.float32, device=self.device, requires_grad=True)
        else : 
            self.log_alpha = None 

        # Optimizer 
        if self.config["train"]["optimizer"]["name"] == "Adam": 
            self.actor_optimizer = optim.Adam(self.net.actor.parameters(), lr=self.actor_lr) 
            self.critic1_optimizer = optim.Adam(self.net.critic1.parameters(), lr=self.critic_lr) 
            self.critic2_optimizer = optim.Adam(self.net.critic2.parameters(), lr=self.critic_lr) 
            if self.auto_entropy: 
                self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)
            else : 
                self.alpha_optimizer = None
        else: 
            raise ValueError(f'Unsupported optimizer {self.config["train"]["optimizer"]["name"]}')
