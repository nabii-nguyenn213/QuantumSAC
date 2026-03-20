import math 
import torch
import torch.nn as nn 
import torch.nn.functional as F 
from torch.distributions import Normal
import pennylane as qml 
from typing import List 
from components.networks import MLP, CriticNetwork
from components.pooling import _compute_final_active_wires, ModPoolingBlock

def getVQC(n_qubits, qnn_layers, qnn_type, pooling_type="mod_c_standard"): 
    if qnn_type=="ReUploadingVQC": 
        def ReUploadingVQC(inputs, entangling_weights, embedding_weights):
            all_zero_state = torch.zeros(n_qubits)
            qml.BasisStatePreparation(all_zero_state, wires=range(n_qubits)) 
            for i in range(qnn_layers): 
                qml.StronglyEntanglingLayers(entangling_weights[i], wires=range(n_qubits))
                features = inputs * embedding_weights[i] 
                qml.AngleEmbedding(features=features, wires=range(n_qubits)) 
            qml.StronglyEntanglingLayers(entangling_weights[-1], wires=range(n_qubits) )
            return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]
        entangling_weights_shape = (qnn_layers+1, ) + qml.StronglyEntanglingLayers.shape(n_layers=1,n_wires=n_qubits)  
        embedding_weights_shape  = (qnn_layers, n_qubits) 
        weight_shapes = { 
            'entangling_weights' : entangling_weights_shape, 
            'embedding_weights'  : embedding_weights_shape
        }
        return ReUploadingVQC, weight_shapes
    elif qnn_type=="NormalVQC": 
        def NormalVQC(inputs, entangling_weights): 
            qml.AngleEmbedding(features=inputs, wires=range(n_qubits)) 
            qml.StronglyEntanglingLayers(entangling_weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)] 
        entangling_weights_shape = qml.StronglyEntanglingLayers.shape(n_layers=qnn_layers, n_wires=n_qubits)
        weight_shapes = {
            'entangling_weights' : entangling_weights_shape
        }
        return NormalVQC, weight_shapes
    elif qnn_type=="PoolingVQC": 
        if pooling_type.startswith("mod"):
            # eg: mod_c_standard
            mod_type = pooling_type[4]
            strategy = pooling_type[6:]
            keep = "control"
            n_drops = 2

            if mod_type not in ["a", "b", "c"]: raise ValueError(f"Unsupported mod type: {mod_type}")
            if strategy not in ["standard", "partial"]: raise ValueError(f"Unsupported pooling strategy: {strategy}")

            theta_dim = 2 if mod_type == "a" else 4
            max_pairs = n_qubits // 2
            final_active_wires = _compute_final_active_wires(n_qubits=n_qubits,qnn_layers=qnn_layers,strategy=strategy,n_drops=n_drops,keep=keep)
            final_n_wires = len(final_active_wires)

            def ModPoolingVQC(inputs, entangling_weights, embedding_weights, pooling_weights, final_entangling_weights):
                active_wires = list(range(n_qubits))
                pool_block = ModPoolingBlock(keep=keep,mod=mod_type,strategy=strategy,n_drops=n_drops)
                for i in range(qnn_layers):
                    n_active = len(active_wires)
                    qml.StronglyEntanglingLayers(
                        entangling_weights[i : i + 1, :n_active, :],
                        wires=active_wires
                    )
                    features = inputs[..., :n_active] * embedding_weights[i, :n_active]
                    qml.AngleEmbedding(features=features, wires=active_wires)
                    n_pairs = min(n_active // 2, n_drops) if strategy == "partial" else n_active // 2
                    if n_pairs > 0:
                        active_wires = pool_block(
                            active_wires=active_wires,
                            pool_weights=pooling_weights[i, :n_pairs, :]
                        )
                qml.StronglyEntanglingLayers(final_entangling_weights,wires=active_wires)
                return [qml.expval(qml.PauliZ(i)) for i in active_wires]

            entangling_weights_shape = (qnn_layers, n_qubits, 3)
            embedding_weights_shape = (qnn_layers, n_qubits)
            pooling_weights_shape = (qnn_layers, max_pairs, theta_dim)
            final_entangling_weights_shape = qml.StronglyEntanglingLayers.shape(
                n_layers=1,
                n_wires=final_n_wires,
            )
            weight_shapes = {
                "entangling_weights": entangling_weights_shape,
                "embedding_weights": embedding_weights_shape,
                "pooling_weights": pooling_weights_shape,
                "final_entangling_weights": final_entangling_weights_shape,
            }
            return ModPoolingVQC, weight_shapes
    else : 
        raise ValueError(f"Unsupported qnn_type {qnn_type}")

class HybridModel(nn.Module): 
    def __init__(self, input_dim, output_dim, qnn_layers, qnn_type, 
                 pooling_type=None, QPU_device="default.qubit", torch_device="cpu", 
                 prenet_size:None|List[int]=None, hidden_pre_act="ReLU", out_pre_act="Linear", 
                 postnet_size:None|List[int]=None, hidden_post_act="Linear", out_post_act="Linear"): 
        super().__init__()
        self.prenet = None 
        if prenet_size is not None: 
            prenet_dims = [input_dim, *prenet_size]
            self.prenet = MLP(layer_dims=prenet_dims, hidden_act=hidden_pre_act, output_act=out_pre_act)
        n_qubits = prenet_dims[-1] if prenet_size is not None else input_dim
        if QPU_device == "default.qubit.torch": 
            dev = qml.device(QPU_device, wires=n_qubits, torch_device=torch_device)
        else : 
            dev = qml.device(QPU_device, wires=n_qubits)
        VQC, weight_shapes = getVQC(n_qubits, qnn_layers, qnn_type, pooling_type)
        qnode = qml.QNode(VQC, dev, interface='torch', diff_method='best') 
        self.qlayer = qml.qnn.TorchLayer(qnode, weight_shapes) 
        if qnn_type == "PoolingVQC": 
            if pooling_type is None: 
                raise ValueError("pooling_type must be provided when qnn_type ='PoolingVQC'")
            if pooling_type.startswith("mod"): # mod pooling 
                strategy = pooling_type[6:] 
                final_active_wires = _compute_final_active_wires(n_qubits, qnn_layers, strategy, n_drops=2, keep="control")
                q_out_dim = len(final_active_wires) 
        else: 
            q_out_dim = n_qubits 

        if postnet_size is not None: 
            postnet_dims = [q_out_dim, *postnet_size, output_dim] 
            self.postnet = MLP(postnet_dims, hidden_act=hidden_post_act, output_act=out_post_act)
        else : 
            self.postnet = nn.Linear(q_out_dim, output_dim)
    
    def forward(self, x): 
        if self.prenet is not None: 
            x = self.prenet(x) 
        x = self.qlayer(x) 
        x = self.postnet(x)
        return x

class QuantumSquashedGaussianActor(nn.Module): 
    def __init__(self, state_dim, action_dim, qnn_layers, qnn_type, action_lim, pooling_type=None, 
                 QPU_device="default.qubit", torch_device="cpu", rsample=False, 
                 prenet_size:None|List[int]=None, hidden_pre_act="ReLU", out_pre_act="Linear", 
                 postnet_size:None|List[int]=None, hidden_post_act="Linear", out_post_act="Linear"): 
        super().__init__()
        self.rsample = rsample 
        self.actor_net = HybridModel(input_dim=state_dim, output_dim=2*action_dim, qnn_layers=qnn_layers, 
                                     qnn_type=qnn_type, pooling_type=pooling_type, QPU_device=QPU_device, torch_device=torch_device, 
                                     prenet_size=prenet_size, hidden_pre_act=hidden_pre_act, out_pre_act=out_pre_act, 
                                     postnet_size=postnet_size, hidden_post_act=hidden_post_act, out_post_act=out_post_act)
        self.action_lim=action_lim

    def distribution(self, obs): 
        # action_mean, action_std = self.actor_net(obs).chunk(2, dim=-1)
        # action_std = torch.clamp(F.softplus(action_std), 1e-6, 10) 
        obs = torch.tanh(obs) * math.pi
        action_mean, log_std = self.actor_net(obs).chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -5, 1)
        action_std = torch.exp(log_std)
        return action_mean, action_std, Normal(action_mean, action_std)

    def log_pi_from_distribution(self, action_distribution, action): 
        log_pi = action_distribution.log_prob(action).sum(axis=-1) 
        log_pi -= (2*(math.log(2) - action - F.softplus(-2*action))).sum(axis=-1)
        log_pi = torch.clamp(log_pi, -20, 20)
        return log_pi

    def forward(self, obs, action=None, deterministic=False):
        action_mean, action_std, action_distribution = self.distribution(obs)
        if action is None:
            if deterministic:
                u = action_mean
            else:
                u = action_distribution.rsample() if self.rsample else action_distribution.sample()
            action = self.action_lim * torch.tanh(u)
        else:
            u = torch.clamp(action / self.action_lim, -0.999, 0.999)
            u = torch.atanh(u)
        log_pi = self.log_pi_from_distribution(action_distribution, u)
        return action, action_mean, action_std, log_pi

class QuantumActorDoubleQCriticNet(nn.Module): 
    def __init__(self, obs_dim, act_dim, action_lim, qnn_layers, qnn_type, pooling_type=None, 
                 QPU_device="default.qubit", torch_device="cpu", rsample=False, 
                 prenet_size:None|List[int]=None, hidden_pre_act="ReLU", out_pre_act="Linear", 
                 postnet_size:None|List[int]=None, hidden_post_act="Linear", out_post_act="Linear", 
                 hidden_size_cri:List[int]=None, hidden_act_cri="ReLU", out_act_cri="Linear"
                 ): 
        super().__init__() 
        self.actor = QuantumSquashedGaussianActor(obs_dim, act_dim, qnn_layers, qnn_type, action_lim=action_lim, 
                                                  pooling_type=pooling_type, QPU_device=QPU_device, torch_device=torch_device, 
                                                  rsample=rsample, prenet_size=prenet_size, hidden_pre_act=hidden_pre_act, out_pre_act=out_pre_act, 
                                                  postnet_size=postnet_size, hidden_post_act=hidden_post_act, out_post_act=out_post_act)
        self.critic1 = CriticNetwork(obs_dim, act_dim, hidden_size=hidden_size_cri, hidden_act=hidden_act_cri, output_act=out_act_cri)
        self.critic2 = CriticNetwork(obs_dim, act_dim, hidden_size=hidden_size_cri, hidden_act=hidden_act_cri, output_act=out_act_cri)

    def sample_action(self, obs: torch.Tensor):
        """
        Returns:
            action, log_pi, (mean, std)
        same spirit as classical SAC self.net.sample_action(obs)
        """
        action, action_mean, action_std, log_pi = self.actor(
            obs, deterministic=False
        )
        return action, log_pi, action_mean

    def act_deterministic(self, obs: torch.Tensor):
        """
        Returns deterministic action only
        """
        action, _, _, _ = self.actor(obs, deterministic=True)
        return action

    def getQvalues(self, obs, act): 
        q1 = self.critic1(obs, act) 
        q2 = self.critic2(obs, act)
        return q1, q2
