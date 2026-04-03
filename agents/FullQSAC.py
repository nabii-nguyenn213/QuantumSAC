import numpy as np
import torch 
import torch.optim as optim
from agents.BaseQSAC import QSACAgent
from components.qnetworks import QuantumActorQuantumDoubleQCritic, QuantumHybridCritic

class FullQSACAgent(QSACAgent): 
    def __init__(self, config): 
        super().__init__(config)

        train_config = config["train"]

        self.qnn_layers_actor = train_config["qnn_layers_fullqsac"].get("qnn_layers_actor", 5)
        self.qnn_layers_critic = train_config["qnn_layers_fullqsac"].get("qnn_layers_critic", 10)

        self.prenet_size_actor      = train_config.get("prenet_size_actor", None)
        self.prenet_size_critic     = train_config.get("prenet_size_critic", None)
        self.postnet_size_actor     = train_config.get("postnet_size_actor", None)
        self.postnet_size_critic    = train_config.get("postnet_size_critic", None)

        self.hidden_pre_act_actor   = train_config.get("hidden_act_pre_actor", "ReLU")
        self.hidden_pre_act_critic  = train_config.get("hidden_act_pre_cri", "ReLU")
        self.hidden_post_act_actor  = train_config.get("hidden_act_post_actor", "ReLU")
        self.hidden_post_act_critic = train_config.get("hidden_act_post_cri", "ReLU")

        self.output_pre_act_actor   = train_config.get("output_act_pre_actor", "Linear")
        self.output_pre_act_critic  = train_config.get("output_act_pre_cri", "Linear")
        self.output_post_act_actor  = train_config.get("output_act_post_actor", "Linear")
        self.output_post_act_critic = train_config.get("output_act_post_cri", "Linear")

        self.net = QuantumActorQuantumDoubleQCritic(
                self.obs, self.act_dim, self.action_lim, self.qnn_layers_actor, self.qnn_layers_critic, 
                self.qnn_type, self.pooling_type, self.n_drops, self.seed, self.QPU_device, self.torch_device, self.rsample, 
                self.prenet_size_actor, self.hidden_pre_act_actor, self.output_pre_act_actor, 
                self.postnet_size_actor, self.hidden_post_act_actor, self.output_post_act_actor, 
                self.prenet_size_critic, self.hidden_pre_act_critic, self.output_pre_act_critic, 
                self.postnet_size_critic, self.hidden_post_act_critic, self.output_post_act_critic
                )

        self.build_targets_and_optimizers()

    def build_targets_and_optimizers(self):
        self.target_critic1 = QuantumHybridCritic(
                self.obs, self.act_dim, self.qnn_layers, self.qnn_type, self.pooling_type, 
                self.n_drops, self.seed, self.QPU_device, self.torch_device, 
                self.prenet_size_critic, self.hidden_pre_act_critic, self.output_pre_act_critic, 
                self.postnet_size_critic, self.hidden_post_act_critic, self.output_post_act_critic
                ).to(self.device)
        self.target_critic2 = QuantumHybridCritic(
                self.obs, self.act_dim, self.qnn_layers, self.qnn_type, self.pooling_type, 
                self.n_drops, self.seed, self.QPU_device, self.torch_device, 
                self.prenet_size_critic, self.hidden_pre_act_critic, self.output_pre_act_critic, 
                self.postnet_size_critic, self.hidden_post_act_critic, self.output_post_act_critic
                ).to(self.device)
        self.target_critic1.load_state_dict(self.net.critic1.state_dict()) 
        self.target_critic2.load_state_dict(self.net.critic2.state_dict())

        for p in self.target_critic1.parameters(): 
            p.requires_grad = False 
        for p in self.target_critic2.parameters(): 
            p.requires_grad = False 

        # Auto Entropy 
        self.auto_entropy = self.config["train"].get("auto_entropy", False)
        self.fixed_alpha = self.config["train"]["alpha"]
        self.target_entropy = float(self.config["train"].get("target_entropy", -self.act_dim))
        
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
