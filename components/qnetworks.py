import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import pennylane as qml

from typing import List
from components.networks import MLP, CriticNetwork, ActorNetwork, BaseDoubleQActorCriticNet
from components.pooling import ModPoolingBlock, SelectionPoolingBlock

from utils.helper import (
    _compute_final_active_wires,
    _compute_active_dims_per_layer,
    _normalize_n_drops,
    _get_layer_n_pairs,
)

VALID_POOLING_STRATEGIES = ["standard", "partial", "scheduled"]

def layer_init(layer, init_type='default', nonlinearity='relu', w_scale=1.0):
    nonlinearity = nonlinearity.lower()
    if init_type in ['uniform_', 'normal_']:
        getattr(nn.init, init_type)(layer.weight.data)
    elif init_type in ['xavier_uniform_', 'xavier_normal_', 'orthogonal_']:
        gain = nn.init.calculate_gain(nonlinearity)
        getattr(nn.init, init_type)(layer.weight.data, gain=gain)
    elif init_type in ['kaiming_uniform_', 'kaiming_normal_']:
        getattr(nn.init, init_type)(
            layer.weight.data,
            mode='fan_in',
            nonlinearity=nonlinearity
        )
    else:
        return layer
    layer.weight.data.mul_(w_scale)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias.data)
    return layer

def _build_fixed_mixing_matrices(n_qubits, active_dims, seed=42):
    g = torch.Generator()
    g.manual_seed(seed)
    mats = []
    for a_l in active_dims:
        A = torch.randn(n_qubits, n_qubits, generator=g)
        Q, _ = torch.linalg.qr(A)
        M_l = Q[:, :a_l]
        mats.append(M_l)
    return mats

def _block_strategy(strategy):
    """
    The existing pooling blocks only need standard/partial behavior.

    scheduled is implemented at the model level by passing different
    n_drops per layer, so internally it behaves like partial pooling.
    """
    if strategy == "standard":
        return "standard"

    if strategy in ["partial", "scheduled"]:
        return "partial"

    raise ValueError(f"Unsupported pooling strategy: {strategy}")


def getVQC(
    n_qubits,
    qnn_layers,
    qnn_type,
    pooling_type="mod_c_standard",
    n_drops=2,
    mixing_seed=42
):
    if qnn_type == "ReUploadingVQC":
        def ReUploadingVQC(inputs, entangling_weights, embedding_weights):
            for i in range(qnn_layers):
                qml.StronglyEntanglingLayers(
                    weights=entangling_weights[i],
                    wires=range(n_qubits)
                )
                qml.AngleEmbedding(
                    features=inputs * embedding_weights[i],
                    wires=range(n_qubits)
                )
            qml.StronglyEntanglingLayers(
                weights=entangling_weights[-1],
                wires=range(n_qubits)
            )
            return [qml.expval(qml.Z(i)) for i in range(n_qubits)]
        entangling_weights_shape = (qnn_layers + 1, 1, n_qubits, 3)
        embedding_weights_shape = (qnn_layers, n_qubits)
        weight_shapes = {
            "entangling_weights": entangling_weights_shape,
            "embedding_weights": embedding_weights_shape,
        }
        return ReUploadingVQC, weight_shapes

    elif qnn_type == "NormalVQC":
        def NormalVQC(inputs, entangling_weights):
            qml.AngleEmbedding(features=inputs, wires=range(n_qubits))
            qml.StronglyEntanglingLayers(
                entangling_weights,
                wires=range(n_qubits)
            )
            return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]
        entangling_weights_shape = qml.StronglyEntanglingLayers.shape(
            n_layers=qnn_layers,
            n_wires=n_qubits
        )
        weight_shapes = {
            "entangling_weights": entangling_weights_shape
        }
        return NormalVQC, weight_shapes
    elif qnn_type == "PoolingVQC":
        if pooling_type is None:
            raise ValueError("pooling_type must be provided when qnn_type='PoolingVQC'.")
        n_drops_per_layer = _normalize_n_drops(n_drops, qnn_layers)
        if pooling_type.startswith("mod"):
            # Example:
            #   mod_c_standard
            #   mod_c_partial
            #   mod_c_scheduled
            mod_type = pooling_type[4]
            strategy = pooling_type[6:]
            keep = "control"
            if mod_type not in ["a", "b", "c"]:
                raise ValueError(f"Unsupported mod type: {mod_type}")
            if strategy not in VALID_POOLING_STRATEGIES:
                raise ValueError(
                    f"Unsupported pooling strategy: {strategy}. "
                    f"Supported strategies are {VALID_POOLING_STRATEGIES}."
                )
            theta_dim = 2 if mod_type == "a" else 4
            max_pairs = n_qubits // 2
            final_active_wires = _compute_final_active_wires(
                n_qubits=n_qubits,
                qnn_layers=qnn_layers,
                strategy=strategy,
                n_drops=n_drops_per_layer,
                keep=keep,
            )
            final_n_wires = len(final_active_wires)
            active_dims = _compute_active_dims_per_layer(
                n_qubits=n_qubits,
                qnn_layers=qnn_layers,
                strategy=strategy,
                n_drops=n_drops_per_layer,
                keep=keep,
            )
            fixed_mixing_matrices = _build_fixed_mixing_matrices(
                n_qubits=n_qubits,
                active_dims=active_dims,
                seed=mixing_seed,
            )
            def ModPoolingVQC(
                inputs,
                entangling_weights,
                scale_weights,
                pooling_weights,
                final_entangling_weights
            ):
                active_wires = list(range(n_qubits))
                for i in range(qnn_layers):
                    n_active = len(active_wires)
                    M_l = fixed_mixing_matrices[i].to(
                        device=inputs.device,
                        dtype=inputs.dtype
                    )
                    mixed_features = torch.matmul(inputs, M_l)
                    features = mixed_features * scale_weights[i, :n_active]
                    qml.AngleEmbedding(
                        features=features,
                        wires=active_wires
                    )
                    qml.StronglyEntanglingLayers(
                        entangling_weights[i:i + 1, :n_active, :],
                        wires=active_wires
                    )
                    layer_n_drops = n_drops_per_layer[i]
                    n_pairs = _get_layer_n_pairs(
                        strategy=strategy,
                        n_active=n_active,
                        layer_n_drops=layer_n_drops,
                    )
                    if n_pairs > 0:
                        pool_block = ModPoolingBlock(
                            keep=keep,
                            mod=mod_type,
                            strategy=_block_strategy(strategy),
                            n_drops=n_pairs,
                        )
                        active_wires = pool_block(
                            active_wires=active_wires,
                            pool_weights=pooling_weights[i, :n_pairs, :]
                        )
                qml.StronglyEntanglingLayers(
                    final_entangling_weights,
                    wires=active_wires
                )
                return [qml.expval(qml.PauliZ(i)) for i in active_wires]
            entangling_weights_shape = (qnn_layers, n_qubits, 3)
            scale_weights_shape = (qnn_layers, n_qubits)
            pooling_weights_shape = (qnn_layers, max_pairs, theta_dim)
            final_entangling_weights_shape = qml.StronglyEntanglingLayers.shape(
                n_layers=1,
                n_wires=final_n_wires,
            )
            weight_shapes = {
                "entangling_weights": entangling_weights_shape,
                "scale_weights": scale_weights_shape,
                "pooling_weights": pooling_weights_shape,
                "final_entangling_weights": final_entangling_weights_shape,
            }
            return ModPoolingVQC, weight_shapes
        elif pooling_type.startswith("selection"):
            # Example:
            #   selection_standard
            #   selection_partial
            #   selection_scheduled
            strategy = pooling_type.split("_")[-1]
            keep = "control"
            if strategy not in VALID_POOLING_STRATEGIES:
                raise ValueError(
                    f"Unsupported pooling strategy: {strategy}. "
                    f"Supported strategies are {VALID_POOLING_STRATEGIES}."
                )
            final_active_wires = _compute_final_active_wires(
                n_qubits=n_qubits,
                qnn_layers=qnn_layers,
                strategy=strategy,
                n_drops=n_drops_per_layer,
                keep=keep,
            )
            final_n_wires = len(final_active_wires)
            active_dims = _compute_active_dims_per_layer(
                n_qubits=n_qubits,
                qnn_layers=qnn_layers,
                strategy=strategy,
                n_drops=n_drops_per_layer,
                keep=keep,
            )
            fixed_mixing_matrices = _build_fixed_mixing_matrices(
                n_qubits=n_qubits,
                active_dims=active_dims,
                seed=mixing_seed
            )
            def SelectionPoolingVQC(
                inputs,
                entangling_weights,
                scale_weights,
                final_entangling_weights
            ):
                active_wires = list(range(n_qubits))
                for i in range(qnn_layers):
                    n_active = len(active_wires)
                    M_l = fixed_mixing_matrices[i].to(
                        device=inputs.device,
                        dtype=inputs.dtype
                    )
                    mixed_features = torch.matmul(inputs, M_l)
                    features = mixed_features * scale_weights[i, :n_active]
                    qml.AngleEmbedding(
                        features=features,
                        wires=active_wires
                    )
                    qml.StronglyEntanglingLayers(
                        entangling_weights[i:i + 1, :n_active, :],
                        wires=active_wires
                    )
                    layer_n_drops = n_drops_per_layer[i]
                    n_pairs = _get_layer_n_pairs(
                        strategy=strategy,
                        n_active=n_active,
                        layer_n_drops=layer_n_drops,
                    )
                    if n_pairs > 0:
                        pool_block = SelectionPoolingBlock(
                            keep=keep,
                            strategy=_block_strategy(strategy),
                            n_drops=n_pairs,
                        )
                        active_wires = pool_block(
                            active_wires=active_wires
                        )
                qml.StronglyEntanglingLayers(
                    final_entangling_weights,
                    wires=active_wires
                )
                return [qml.expval(qml.PauliZ(i)) for i in active_wires]
            entangling_weights_shape = (qnn_layers, n_qubits, 3)
            scale_weights_shape = (qnn_layers, n_qubits)
            final_entangling_weights_shape = qml.StronglyEntanglingLayers.shape(
                n_layers=1,
                n_wires=final_n_wires
            )
            weight_shapes = {
                "entangling_weights": entangling_weights_shape,
                "scale_weights": scale_weights_shape,
                "final_entangling_weights": final_entangling_weights_shape,
            }
            return SelectionPoolingVQC, weight_shapes
        else:
            raise ValueError(f"Unsupported pooling_type {pooling_type}")
    else:
        raise ValueError(f"Unsupported qnn_type {qnn_type}")

class HybridModel(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        qnn_layers,
        qnn_type,
        pooling_type=None,
        n_drops=2,
        mixing_seed=42,
        QPU_device="default.qubit",
        torch_device="cpu",
        prenet_size: None | List[int] = None,
        hidden_pre_act="ReLU",
        out_pre_act="Linear",
        postnet_size: None | List[int] = None,
        hidden_post_act="Linear",
        out_post_act="Linear"
    ):
        super().__init__()

        self.prenet = None

        if prenet_size is not None:
            prenet_dims = [input_dim, *prenet_size]
            self.prenet = MLP(
                layer_dims=prenet_dims,
                hidden_act=hidden_pre_act,
                output_act=out_pre_act
            )

        n_qubits = prenet_dims[-1] if prenet_size is not None else input_dim

        if QPU_device == "default.qubit.torch":
            dev = qml.device(
                QPU_device,
                wires=n_qubits,
                torch_device=torch_device
            )
        else:
            dev = qml.device(QPU_device, wires=n_qubits)

        VQC, weight_shapes = getVQC(
            n_qubits=n_qubits,
            qnn_layers=qnn_layers,
            qnn_type=qnn_type,
            pooling_type=pooling_type,
            n_drops=n_drops,
            mixing_seed=mixing_seed
        )

        if QPU_device in ("lightning.qubit", "lightning.gpu"):
            qnode = qml.QNode(
                VQC,
                dev,
                interface="torch",
                diff_method="adjoint"
            )
        else:
            qnode = qml.QNode(
                VQC,
                dev,
                interface="torch",
                diff_method="best"
            )

        self.qlayer = qml.qnn.TorchLayer(qnode, weight_shapes)

        if qnn_type == "PoolingVQC":
            if pooling_type is None:
                raise ValueError("pooling_type must be provided when qnn_type='PoolingVQC'.")

            if pooling_type.startswith("mod"):
                strategy = pooling_type[6:]

            elif pooling_type.startswith("selection"):
                strategy = pooling_type.split("_")[-1]

            else:
                raise ValueError(f"Unsupported pooling_type {pooling_type}")

            final_active_wires = _compute_final_active_wires(
                n_qubits=n_qubits,
                qnn_layers=qnn_layers,
                strategy=strategy,
                n_drops=n_drops,
                keep="control"
            )

            q_out_dim = len(final_active_wires)

        else:
            q_out_dim = n_qubits

        if postnet_size is not None:
            postnet_dims = [q_out_dim, *postnet_size, output_dim]
            self.postnet = MLP(
                postnet_dims,
                hidden_act=hidden_post_act,
                output_act=out_post_act
            )
        else:
            self.postnet = layer_init(
                nn.Linear(q_out_dim, output_dim),
                init_type="kaiming_normal_",
                w_scale=1e-3
            )

    # def forward(self, x):
    #     if self.prenet is not None:
    #         x = self.prenet(x)
    #
    #     x = self.qlayer(x)
    #     x = self.postnet(x)
    #
    #     return x

    def forward(self, x):
        if self.prenet is not None:
            x = self.prenet(x)
        x = self.qlayer(x)
        post_param = next(self.postnet.parameters())
        if x.device != post_param.device or x.dtype != post_param.dtype:
            x = x.to(
                device=post_param.device,
                dtype=post_param.dtype
            )
        x = self.postnet(x)
        return x

class QuantumHybridActor(nn.Module):
    def __init__(
        self,
        state_dim,
        action_dim,
        qnn_layers,
        qnn_type,
        action_lim,
        pooling_type=None,
        n_drops=2,
        mixing_seed=42,
        QPU_device="default.qubit",
        torch_device="cpu",
        rsample=False,
        prenet_size: None | List[int] = None,
        hidden_pre_act="ReLU",
        out_pre_act="Linear",
        postnet_size: None | List[int] = None,
        hidden_post_act="Linear",
        out_post_act="Linear"
    ):
        super().__init__()

        self.rsample = rsample
        self.action_lim = action_lim

        self.actor_net = HybridModel(
            input_dim=state_dim,
            output_dim=2 * action_dim,
            qnn_layers=qnn_layers,
            qnn_type=qnn_type,
            pooling_type=pooling_type,
            n_drops=n_drops,
            mixing_seed=mixing_seed,
            QPU_device=QPU_device,
            torch_device=torch_device,
            prenet_size=prenet_size,
            hidden_pre_act=hidden_pre_act,
            out_pre_act=out_pre_act,
            postnet_size=postnet_size,
            hidden_post_act=hidden_post_act,
            out_post_act=out_post_act,
        )

    def forward(self, obs: torch.Tensor):
        actor_out = self.actor_net(obs)
        mu, log_std = actor_out.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -20, 2)

        return mu, log_std

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor):
        mu, _ = self.forward(obs)
        return torch.tanh(mu)

    def sample(self, obs: torch.Tensor):
        mu, log_std = self.forward(obs)
        std = torch.exp(log_std)

        dist = Normal(mu, std)

        u = dist.rsample() if self.rsample else dist.sample()
        action = torch.tanh(u)

        log_prob_u = dist.log_prob(u).sum(dim=-1, keepdim=True)

        log_det_tanh = (
            2 * (math.log(2) - u - F.softplus(-2 * u))
        ).sum(dim=-1, keepdim=True)

        log_prob = log_prob_u - log_det_tanh
        action_mean = torch.tanh(mu)

        return action, log_prob, action_mean


class QuantumHybridCritic(nn.Module):
    def __init__(
        self,
        obs_dim,
        act_dim,
        qnn_layers,
        qnn_type,
        pooling_type=None,
        n_drops=2,
        mixing_seed=42,
        QPU_device="default.qubit",
        torch_device="cpu",
        prenet_size: None | List[int] = None,
        hidden_pre_act="ReLU",
        out_pre_act="Linear",
        postnet_size: None | List[int] = None,
        hidden_post_act="Linear",
        out_post_act="Linear"
    ):
        super().__init__()

        self.critic_net = HybridModel(
            input_dim=obs_dim + act_dim,
            output_dim=1,
            qnn_layers=qnn_layers,
            qnn_type=qnn_type,
            pooling_type=pooling_type,
            n_drops=n_drops,
            mixing_seed=mixing_seed,
            QPU_device=QPU_device,
            torch_device=torch_device,
            prenet_size=prenet_size,
            hidden_pre_act=hidden_pre_act,
            out_pre_act=out_pre_act,
            postnet_size=postnet_size,
            hidden_post_act=hidden_post_act,
            out_post_act=out_post_act,
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        if act.ndim == 1:
            act = act.unsqueeze(-1)

        x = torch.cat([obs, act], dim=1)

        return self.critic_net(x)


class QuantumActorDoubleQCriticNet(BaseDoubleQActorCriticNet):
    def __init__(
        self,
        obs_dim,
        act_dim,
        action_lim,
        qnn_layers,
        qnn_type,
        pooling_type=None,
        n_drops=2,
        mixing_seed=42,
        QPU_device="default.qubit",
        torch_device="cpu",
        rsample=False,
        prenet_size: None | List[int] = None,
        hidden_pre_act="ReLU",
        out_pre_act="Linear",
        postnet_size: None | List[int] = None,
        hidden_post_act="Linear",
        out_post_act="Linear",
        hidden_size_cri: List[int] = None,
        hidden_act_cri="ReLU",
        out_act_cri="Linear"
    ):
        super().__init__()

        self.actor = QuantumHybridActor(
            obs_dim,
            act_dim,
            qnn_layers,
            qnn_type,
            action_lim=action_lim,
            pooling_type=pooling_type,
            n_drops=n_drops,
            mixing_seed=mixing_seed,
            QPU_device=QPU_device,
            torch_device=torch_device,
            rsample=rsample,
            prenet_size=prenet_size,
            hidden_pre_act=hidden_pre_act,
            out_pre_act=out_pre_act,
            postnet_size=postnet_size,
            hidden_post_act=hidden_post_act,
            out_post_act=out_post_act
        )

        self.critic1 = CriticNetwork(
            obs_dim,
            act_dim,
            hidden_size=hidden_size_cri,
            hidden_act=hidden_act_cri,
            output_act=out_act_cri
        )

        self.critic2 = CriticNetwork(
            obs_dim,
            act_dim,
            hidden_size=hidden_size_cri,
            hidden_act=hidden_act_cri,
            output_act=out_act_cri
        )


class ActorQuantumDoubleQCriticNet(BaseDoubleQActorCriticNet):
    def __init__(
        self,
        obs_dim,
        act_dim,
        qnn_layers,
        qnn_type,
        pooling_type=None,
        n_drops=2,
        mixing_seed=42,
        action_lim=1.0,
        QPU_device="default.qubit",
        torch_device="cpu",
        prenet_size: None | List[int] = None,
        hidden_pre_act="ReLU",
        out_pre_act="Linear",
        postnet_size: None | List[int] = None,
        hidden_post_act="Linear",
        out_post_act="Linear",
        hidden_size_actor: List[int] = None,
        hidden_act_actor="ReLU",
        out_act_actor="Linear"
    ):
        super().__init__()

        self.actor = ActorNetwork(
            obs_dim=obs_dim,
            act_dim=act_dim,
            action_lim=action_lim,
            hidden_size=hidden_size_actor,
            hidden_act=hidden_act_actor,
            output_act=out_act_actor
        )

        self.critic1 = QuantumHybridCritic(
            obs_dim,
            act_dim,
            qnn_layers,
            qnn_type,
            pooling_type=pooling_type,
            n_drops=n_drops,
            mixing_seed=mixing_seed,
            QPU_device=QPU_device,
            torch_device=torch_device,
            prenet_size=prenet_size,
            hidden_pre_act=hidden_pre_act,
            out_pre_act=out_pre_act,
            postnet_size=postnet_size,
            hidden_post_act=hidden_post_act,
            out_post_act=out_post_act
        )

        self.critic2 = QuantumHybridCritic(
            obs_dim,
            act_dim,
            qnn_layers,
            qnn_type,
            pooling_type=pooling_type,
            n_drops=n_drops,
            mixing_seed=mixing_seed,
            QPU_device=QPU_device,
            torch_device=torch_device,
            prenet_size=prenet_size,
            hidden_pre_act=hidden_pre_act,
            out_pre_act=out_pre_act,
            postnet_size=postnet_size,
            hidden_post_act=hidden_post_act,
            out_post_act=out_post_act
        )


class QuantumActorQuantumDoubleQCritic(BaseDoubleQActorCriticNet):
    def __init__(
        self,
        obs_dim,
        act_dim,
        action_lim,
        qnn_layers_actor,
        qnn_layers_critic,
        qnn_type,
        pooling_type=None,
        n_drops=2,
        mixing_seed=42,
        QPU_device="default.qubit",
        torch_device="cpu",
        rsample=False,
        prenet_size_actor=None,
        hidden_pre_act_actor="ReLU",
        out_pre_act_actor="Linear",
        postnet_size_actor=None,
        hidden_post_act_actor="ReLU",
        out_post_act_actor="Linear",
        prenet_size_critic=None,
        hidden_pre_act_critic="ReLU",
        out_pre_act_critic="Linear",
        postnet_size_critic=None,
        hidden_post_act_critic="ReLU",
        out_post_act_critic="Linear"
    ):
        super().__init__()

        self.actor = QuantumHybridActor(
            obs_dim,
            act_dim,
            qnn_layers_actor,
            qnn_type,
            action_lim=action_lim,
            pooling_type=pooling_type,
            n_drops=n_drops,
            mixing_seed=mixing_seed,
            QPU_device=QPU_device,
            torch_device=torch_device,
            rsample=rsample,
            prenet_size=prenet_size_actor,
            hidden_pre_act=hidden_pre_act_actor,
            out_pre_act=out_pre_act_actor,
            postnet_size=postnet_size_actor,
            hidden_post_act=hidden_post_act_actor,
            out_post_act=out_post_act_actor
        )

        self.critic1 = QuantumHybridCritic(
            obs_dim,
            act_dim,
            qnn_layers_critic,
            qnn_type,
            pooling_type=pooling_type,
            n_drops=n_drops,
            mixing_seed=mixing_seed,
            QPU_device=QPU_device,
            torch_device=torch_device,
            prenet_size=prenet_size_critic,
            hidden_pre_act=hidden_pre_act_critic,
            out_pre_act=out_pre_act_critic,
            postnet_size=postnet_size_critic,
            hidden_post_act=hidden_post_act_critic,
            out_post_act=out_post_act_critic
        )

        self.critic2 = QuantumHybridCritic(
            obs_dim,
            act_dim,
            qnn_layers_critic,
            qnn_type,
            pooling_type=pooling_type,
            n_drops=n_drops,
            mixing_seed=mixing_seed,
            QPU_device=QPU_device,
            torch_device=torch_device,
            prenet_size=prenet_size_critic,
            hidden_pre_act=hidden_pre_act_critic,
            out_pre_act=out_pre_act_critic,
            postnet_size=postnet_size_critic,
            hidden_post_act=hidden_post_act_critic,
            out_post_act=out_post_act_critic
        )
