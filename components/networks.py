# This code is adpted from https://github.com/qlan3/QuantumExplorer/tree/main

import math
import torch 
import torch.nn as nn 

activations = {
    "Linear"    : nn.Identity(), 
    "ReLU"      : nn.ReLU(), 
    "ELU"       : nn.ELU(), 
    "LeakyReLU" : nn.LeakyReLU(), 
    "Sigmoid"   : nn.Sigmoid(), 
    "Softmax-1" : nn.Softmax(dim=-1),
    "Softmax0"  : nn.Softmax(dim=0),
    "Softmax1"  : nn.Softmax(dim=1),
    "Softmax2"  : nn.Softmax(dim=2)
}

EPS = 1e-6
LOG_STD_MIN = -20
LOG_STD_MAX = 2


class MLP(nn.Module): 
    def __init__(self, layer_dims, hidden_act="ReLU", output_act="Linear"): 
        super().__init__()
        layers = []
        for i in range(len(layer_dims)-1): 
            act = hidden_act if i+2!=len(layer_dims) else output_act 
            layers.append(nn.Linear(layer_dims[i], layer_dims[i+1], bias=True)) 
            layers.append(activations[act]) 
        self.mlp = nn.Sequential(*layers) 

    def forward(self, x): 
        for layer in self.mlp: 
            x = layer(x) 
        return x 

class ActorNetwork(nn.Module): 
    def __init__(self, obs_dim:int, act_dim:int, hidden_size=[32, 32], hidden_act="ReLU", output_act="Linear"): 
        super().__init__()
        layer_dims = [obs_dim, *hidden_size]
        self.net = MLP(layer_dims=layer_dims, hidden_act=hidden_act, output_act=output_act) 
        # Head 
        self.mu = nn.Linear(layer_dims[-1], act_dim)
        self.log_std = nn.Linear(layer_dims[-1], act_dim)
    
    def forward(self, obs:torch.Tensor): 
        h = self.net(obs) 
        mu = self.mu(h) 
        log_std = self.log_std(h) 
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std

    @torch.no_grad()
    def act_deterministic(self, obs:torch.Tensor): 
        mu, _ = self.forward(obs)
        return torch.tanh(mu)

    def sample(self, obs:torch.Tensor): 
        mu, log_std = self.forward(obs) 
        std = torch.exp(log_std) 
        noise = torch.randn_like(mu) 
        u = mu + std * noise 
        a = torch.tanh(u) 
        # Gaussian log-prob of u 
        # log N(u; mu, std) = -0.5 * [((u-mu)/std)^2 + 2logstd + log(2pi)]
        log_prob_u = -0.5 * (((u - mu) / (std + EPS)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_prob_u = log_prob_u.sum(dim=-1, keepdim=True)  # (B, 1)
        # Tanh correction: log|det(da/du)| = sum log(1 - tanh(u)^2)
        log_det_jacobian = torch.log(1.0 - a.pow(2) + EPS).sum(dim=-1, keepdim=True)  # (B, 1)
        # log_pi(a|s)
        log_prob = log_prob_u - log_det_jacobian  # (B, 1)
        mu_action = torch.tanh(mu)
        return a, log_prob, mu_action

class CriticNetwork(nn.Module): 
    def __init__(self, obs_dim:int, act_dim:int, hidden_size=[32, 32], hidden_act="ReLU", output_act="Linear"):
        super().__init__()
        layer_dims = [obs_dim+act_dim, *hidden_size, 1]
        self.criticnet = MLP(layer_dims=layer_dims, hidden_act=hidden_act, output_act=output_act)
    
    def forward(self, obs:torch.Tensor, act:torch.Tensor): 
        if act.ndim == 1: 
            act = torch.unsqueeze(act, dim=1)
        x = torch.cat([obs, act], dim=1)
        return self.criticnet(x)

class ActorDoubleQCriticNet(nn.Module): 
    def __init__(self, obs_dim:int, act_dim:int, hidden_size_actor=[32, 32], 
                 hidden_size_critic=[32, 32], hidden_act="ReLU", output_act="Linear"): 
        super().__init__()
        self.actor = ActorNetwork(obs_dim, act_dim, hidden_size_actor, hidden_act, output_act)
        self.critic1 = CriticNetwork(obs_dim, act_dim, hidden_size_critic, hidden_act, output_act) 
        self.critic2 = CriticNetwork(obs_dim, act_dim, hidden_size_critic, hidden_act, output_act) 

    def sample_action(self, obs:torch.Tensor): 
        return self.actor.sample(obs)

    def act_deterministic(self, obs:torch.Tensor): 
        return self.actor.act_deterministic(obs)

    def getQvalues(self, obs:torch.Tensor, act:torch.Tensor): 
        q1 = self.critic1(obs, act) 
        q2 = self.critic2(obs, act) 
        return q1, q2
