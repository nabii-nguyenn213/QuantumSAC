from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
import torch
from scipy.special import rel_entr

torch.set_default_dtype(torch.float64)

NDrops = Union[int, Tuple[int, ...]]


def haar_fidelity_pdf(fidelities: np.ndarray, n_qubits: int) -> np.ndarray:
    dim = 2**n_qubits
    return (dim - 1) * (1.0 - fidelities) ** (dim - 2)


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(rel_entr(p, q)))


def statevector_to_numpy(statevec) -> np.ndarray:
    if isinstance(statevec, torch.Tensor):
        return statevec.detach().cpu().numpy().reshape(-1)
    return np.asarray(statevec).reshape(-1)


def meyer_wallach(statevector: np.ndarray, n_qubits: int) -> float:
    psi = np.asarray(statevector, dtype=np.complex128).reshape(-1)
    expected_dim = 2**n_qubits

    if psi.shape[0] != expected_dim:
        raise ValueError(f"State length {psi.shape[0]} != 2^{n_qubits}={expected_dim}")

    psi_tensor = psi.reshape([2] * n_qubits)
    q_sum = 0.0

    for j in range(n_qubits):
        axes = [j] + [k for k in range(n_qubits) if k != j]
        psi_j = np.transpose(psi_tensor, axes)

        u = psi_j[0].reshape(-1)
        v = psi_j[1].reshape(-1)

        uu = float(np.real(np.vdot(u, u)))
        vv = float(np.real(np.vdot(v, v)))
        uv = np.vdot(u, v)

        q_sum += uu * vv - np.abs(uv) ** 2

    return float(np.clip((4.0 / n_qubits) * q_sum, 0.0, 1.0))


def normalize_features(
    x: np.ndarray,
    clip: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    return np.clip((x - mean) / (std + eps), -clip, clip)


def collect_lunarlander_state_action_data(
    n_samples: int,
    seed: int = 0,
    normalize: bool = True,
) -> np.ndarray:
    env = gym.make("LunarLander-v3", continuous=True)
    obs, _ = env.reset(seed=seed)
    rows: List[np.ndarray] = []

    for _ in range(n_samples):
        action = env.action_space.sample().astype(np.float64)

        rows.append(
            np.concatenate(
                [obs.astype(np.float64), action],
                axis=0,
            )
        )

        obs, _, terminated, truncated, _ = env.step(action)

        if terminated or truncated:
            obs, _ = env.reset()

    env.close()

    x_ref = np.asarray(rows, dtype=np.float64)
    return normalize_features(x_ref) if normalize else x_ref


def parse_layers(text: str) -> List[int]:
    return [int(v.strip()) for v in text.split(",") if v.strip()]


def parse_n_drops(text: str) -> NDrops:
    text = text.strip()

    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()

    if "," not in text:
        value = int(text)

        if value < 0:
            raise ValueError("n_drops must be >= 0.")

        return value

    values = tuple(int(v.strip()) for v in text.split(",") if v.strip())

    if not values:
        raise ValueError("n_drops list cannot be empty.")

    for i, value in enumerate(values):
        if value < 0:
            raise ValueError(f"n_drops[{i}] must be >= 0.")

    return values


def normalize_n_drops(n_drops: NDrops, n_layers: int) -> List[int]:
    if isinstance(n_drops, bool):
        raise TypeError("n_drops must be int or sequence[int], not bool.")

    if isinstance(n_drops, int):
        if n_drops < 0:
            raise ValueError("n_drops must be >= 0.")
        return [n_drops] * n_layers

    values = list(n_drops)

    if len(values) != n_layers:
        raise ValueError(
            f"When n_drops is a list, len(n_drops) must equal n_layers. "
            f"Got {len(values)} vs {n_layers}."
        )

    for i, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"n_drops[{i}] must be int, got {type(value)}.")

        if value < 0:
            raise ValueError(f"n_drops[{i}] must be >= 0.")

    return values


def n_drops_to_string(n_drops: NDrops) -> str:
    if isinstance(n_drops, int):
        return str(n_drops)

    return ",".join(str(v) for v in n_drops)


def normalize_pooling_strategy(strategy: str) -> str:
    strategy = strategy.lower().strip()

    if strategy == "all":
        return "standard"

    if strategy not in {"standard", "partial", "scheduled"}:
        raise ValueError("strategy must be standard, partial, scheduled, or all.")

    return strategy


def get_layer_n_pairs(strategy: str, n_active: int, layer_n_drops: int) -> int:
    max_pairs = n_active // 2

    if strategy == "standard":
        return max_pairs

    if strategy in {"partial", "scheduled"}:
        return min(max_pairs, max(0, layer_n_drops))

    raise ValueError(f"Unsupported pooling strategy: {strategy}")


def mod_theta_dim(mod_type: str) -> int:
    mod_type = mod_type.lower()

    if mod_type == "a":
        return 2

    if mod_type in {"b", "c"}:
        return 4

    raise ValueError("mod_type must be a, b, or c.")


def make_fixed_mixing_matrices(
    n_layers: int,
    n_qubits: int,
    seed: int,
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    matrices: List[np.ndarray] = []

    for _ in range(n_layers):
        a = rng.normal(size=(n_qubits, n_qubits))
        q, _ = np.linalg.qr(a)
        matrices.append(q.astype(np.float64))

    return matrices


@dataclass(frozen=True)
class CircuitLayout:
    circuit: str
    n_layers: int
    n_qubits: int
    include_readout: bool = True
    rotation: str = "X"

    n_drops: NDrops = 1
    strategy: str = "partial"
    keep: str = "control"

    mod_type: str = "c"
    theta_dim: Optional[int] = None

    mixing_seed: int = 1234

    fixed_mixing_matrices: Tuple[np.ndarray, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.circuit not in {"datareuploading", "modpooling", "selectionpooling"}:
            raise ValueError(
                "circuit must be datareuploading, modpooling, or selectionpooling."
            )

        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1.")

        if self.n_qubits < 1:
            raise ValueError("n_qubits must be >= 1.")

        if self.rotation not in {"X", "Y", "Z"}:
            raise ValueError("rotation must be X, Y, or Z.")

        if self.keep not in {"control", "target"}:
            raise ValueError("keep must be control or target.")

        object.__setattr__(self, "strategy", normalize_pooling_strategy(self.strategy))

        if isinstance(self.n_drops, list):
            object.__setattr__(self, "n_drops", tuple(self.n_drops))

        if self.is_pooling_circuit:
            _ = normalize_n_drops(self.n_drops, self.n_layers)

        if self.circuit == "modpooling":
            mod_type = self.mod_type.lower()

            if mod_type not in {"a", "b", "c"}:
                raise ValueError("mod_type must be a, b, or c.")

            object.__setattr__(self, "mod_type", mod_type)

            expected = mod_theta_dim(mod_type)

            if self.theta_dim is None:
                object.__setattr__(self, "theta_dim", expected)

            elif self.theta_dim != expected:
                raise ValueError(
                    f"mod-{mod_type} requires theta_dim={expected}, "
                    f"got {self.theta_dim}."
                )

        if self.circuit == "selectionpooling":
            object.__setattr__(self, "theta_dim", 0)

        mats = tuple(
            make_fixed_mixing_matrices(
                n_layers=self.n_layers,
                n_qubits=self.n_qubits,
                seed=self.mixing_seed,
            )
        )

        object.__setattr__(self, "fixed_mixing_matrices", mats)

    @property
    def is_pooling_circuit(self) -> bool:
        return self.circuit in {"modpooling", "selectionpooling"}

    @property
    def n_drops_schedule(self) -> List[int]:
        return normalize_n_drops(self.n_drops, self.n_layers)

    @property
    def n_drops_repr(self) -> str:
        return n_drops_to_string(self.n_drops)

    @property
    def active_schedule(self) -> List[List[int]]:
        if self.circuit == "datareuploading":
            return [list(range(self.n_qubits)) for _ in range(self.n_layers + 1)]

        active = list(range(self.n_qubits))
        schedule = [active.copy()]

        for layer_idx in range(self.n_layers):
            pairs = self.pool_pairs(active, layer_idx)

            dropped = {
                self.dropped_wire_from_pair(control, target)
                for control, target in pairs
            }

            active = [wire for wire in active if wire not in dropped]
            schedule.append(active.copy())

        return schedule

    @property
    def output_wires(self) -> List[int]:
        return self.active_schedule[-1]

    @property
    def n_outputs(self) -> int:
        return len(self.output_wires)

    @property
    def quantum_param_size(self) -> int:
        """
        Count only actually used quantum trainable parameters.
        """
        if self.circuit == "datareuploading":
            ent_size = (self.n_layers + 1) * self.n_qubits * 3
            scale_size = self.n_layers * self.n_qubits
            return ent_size + scale_size

        active_schedule = self.active_schedule

        active_dims = [
            len(active_schedule[layer_idx])
            for layer_idx in range(self.n_layers)
        ]

        used_pairs_per_layer = [
            len(self.pool_pairs(active_schedule[layer_idx], layer_idx))
            for layer_idx in range(self.n_layers)
        ]

        ent_size = sum(n_active * 3 for n_active in active_dims)
        scale_size = sum(active_dims)

        pool_size = 0
        if self.circuit == "modpooling":
            pool_size = sum(
                n_pairs * int(self.theta_dim)
                for n_pairs in used_pairs_per_layer
            )

        final_ent_size = self.n_outputs * 3

        return ent_size + scale_size + pool_size + final_ent_size

    @property
    def readout_size(self) -> int:
        return self.n_outputs + 1 if self.include_readout else 0

    @property
    def total_size(self) -> int:
        return self.quantum_param_size + self.readout_size

    @property
    def theta_shape(self) -> Tuple[int]:
        return (self.total_size,)

    def pool_pairs(
        self,
        active_wires: Sequence[int],
        layer_idx: int,
    ) -> List[Tuple[int, int]]:
        if layer_idx < 0 or layer_idx >= self.n_layers:
            raise IndexError(
                f"layer_idx must be in [0, {self.n_layers - 1}], got {layer_idx}."
            )

        all_pairs = [
            (active_wires[i], active_wires[i + 1])
            for i in range(0, len(active_wires) - 1, 2)
        ]

        n_pairs = get_layer_n_pairs(
            strategy=self.strategy,
            n_active=len(active_wires),
            layer_n_drops=self.n_drops_schedule[layer_idx],
        )

        return all_pairs[:n_pairs]

    def dropped_wire_from_pair(self, control: int, target: int) -> int:
        if self.keep == "control":
            return target

        if self.keep == "target":
            return control

        raise ValueError(f"Unsupported keep={self.keep}")


def sample_theta(
    rng: np.random.Generator,
    layout: CircuitLayout,
    torch_tensor: bool = False,
):
    theta = np.empty(layout.total_size, dtype=np.float64)

    theta[: layout.quantum_param_size] = rng.uniform(
        0.0,
        2.0 * np.pi,
        size=layout.quantum_param_size,
    )

    if layout.include_readout:
        theta[layout.quantum_param_size :] = rng.uniform(
            -1.0,
            1.0,
            size=layout.readout_size,
        )

    if torch_tensor:
        return torch.tensor(theta, dtype=torch.float64)

    return theta


def unpack_readout(theta, layout: CircuitLayout):
    if not layout.include_readout:
        return None, None

    start = layout.quantum_param_size
    w = theta[start : start + layout.n_outputs]
    b = theta[start + layout.n_outputs]

    return w, b


def _to_matrix_for_x(matrix_np: np.ndarray, x):
    if isinstance(x, torch.Tensor):
        return torch.as_tensor(matrix_np, dtype=x.dtype, device=x.device)

    return matrix_np


def apply_datareuploading_circuit(
    x,
    theta_quantum,
    layout: CircuitLayout,
) -> None:
    n = layout.n_qubits
    L = layout.n_layers

    ent_size = (L + 1) * n * 3
    ent_w = theta_quantum[:ent_size].reshape(L + 1, 1, n, 3)
    scale_w = theta_quantum[ent_size:].reshape(L, n)

    wires = list(range(n))

    for i in range(L):
        qml.StronglyEntanglingLayers(
            weights=ent_w[i],
            wires=wires,
        )

        qml.AngleEmbedding(
            features=x * scale_w[i],
            wires=wires,
            rotation=layout.rotation,
        )

    qml.StronglyEntanglingLayers(
        weights=ent_w[-1],
        wires=wires,
    )


def apply_mod_pooling_pair(
    control: int,
    target: int,
    weights,
    mod_type: str,
) -> None:
    mod_type = mod_type.lower()

    if mod_type == "a":
        if len(weights) != 2:
            raise ValueError(f"mod-a uses 2 theta, found {len(weights)}")

        t0, t1 = weights[0], weights[1]

        qml.CRZ(t0, wires=[control, target])
        qml.PauliX(wires=control)
        qml.CRZ(t1, wires=[control, target])

    elif mod_type == "b":
        if len(weights) != 4:
            raise ValueError(f"mod-b uses 4 theta, found {len(weights)}")

        t0, t1, t2, t3 = weights[0], weights[1], weights[2], weights[3]

        qml.RY(t0, wires=control)
        qml.RY(t1, wires=target)
        qml.CNOT(wires=[control, target])
        qml.CRZ(t2, wires=[control, target])
        qml.PauliX(wires=control)
        qml.CRX(t3, wires=[control, target])

    elif mod_type == "c":
        if len(weights) != 4:
            raise ValueError(f"mod-c uses 4 theta, found {len(weights)}")

        t0, t1, t2, t3 = weights[0], weights[1], weights[2], weights[3]

        qml.Hadamard(wires=control)
        qml.Hadamard(wires=target)
        qml.CZ(wires=[control, target])
        qml.RX(t0, wires=control)
        qml.RX(t1, wires=target)
        qml.CRZ(t2, wires=[control, target])
        qml.PauliX(wires=control)
        qml.CRX(t3, wires=[control, target])

    else:
        raise ValueError("Only support mod 'a', 'b', 'c'.")


def apply_pooling_circuit(
    x,
    theta_quantum,
    layout: CircuitLayout,
) -> None:
    n = layout.n_qubits
    L = layout.n_layers

    offset = 0
    active_wires = list(range(n))

    for layer_idx in range(L):
        n_active = len(active_wires)

        ent_size = n_active * 3
        ent_w = theta_quantum[offset : offset + ent_size].reshape(
            1,
            n_active,
            3,
        )
        offset += ent_size

        scale_size = n_active
        scale_w = theta_quantum[offset : offset + scale_size]
        offset += scale_size

        pairs = layout.pool_pairs(active_wires, layer_idx)
        n_pairs = len(pairs)

        pool_w = None

        if layout.circuit == "modpooling":
            pool_size = n_pairs * int(layout.theta_dim)

            if n_pairs > 0:
                pool_w = theta_quantum[offset : offset + pool_size].reshape(
                    n_pairs,
                    int(layout.theta_dim),
                )

            offset += pool_size

        M_l = _to_matrix_for_x(layout.fixed_mixing_matrices[layer_idx], x)
        mixed = x @ M_l
        features = mixed[:n_active] * scale_w

        qml.AngleEmbedding(
            features=features,
            wires=active_wires,
            rotation=layout.rotation,
        )

        qml.StronglyEntanglingLayers(
            weights=ent_w,
            wires=active_wires,
        )

        if layout.circuit == "modpooling":
            for pair_idx, (control, target) in enumerate(pairs):
                apply_mod_pooling_pair(
                    control=control,
                    target=target,
                    weights=pool_w[pair_idx, :],
                    mod_type=layout.mod_type,
                )

        dropped = {
            layout.dropped_wire_from_pair(control, target)
            for control, target in pairs
        }

        active_wires = [wire for wire in active_wires if wire not in dropped]

    if len(active_wires) != layout.n_outputs:
        raise RuntimeError(
            f"Active-wire mismatch. Runtime active={active_wires}, "
            f"expected={layout.output_wires}."
        )

    final_ent_size = layout.n_outputs * 3
    final_ent_w = theta_quantum[offset : offset + final_ent_size].reshape(
        1,
        layout.n_outputs,
        3,
    )
    offset += final_ent_size

    if offset != layout.quantum_param_size:
        raise RuntimeError(
            f"Parameter unpacking mismatch. "
            f"Used {offset}, expected {layout.quantum_param_size}."
        )

    qml.StronglyEntanglingLayers(
        weights=final_ent_w,
        wires=active_wires,
    )


def apply_quantum_circuit(
    x,
    theta_quantum,
    layout: CircuitLayout,
) -> None:
    if layout.circuit == "datareuploading":
        apply_datareuploading_circuit(x, theta_quantum, layout)

    elif layout.circuit in {"modpooling", "selectionpooling"}:
        apply_pooling_circuit(x, theta_quantum, layout)

    else:
        raise ValueError(f"Unknown circuit: {layout.circuit}")


def make_state_qnode(layout: CircuitLayout):
    q_layout = CircuitLayout(
        circuit=layout.circuit,
        n_layers=layout.n_layers,
        n_qubits=layout.n_qubits,
        include_readout=False,
        rotation=layout.rotation,
        n_drops=layout.n_drops,
        strategy=layout.strategy,
        keep=layout.keep,
        mod_type=layout.mod_type,
        theta_dim=layout.theta_dim,
        mixing_seed=layout.mixing_seed,
    )

    dev = qml.device("default.qubit", wires=layout.n_qubits)

    @qml.qnode(dev, interface="numpy")
    def state_qnode(x, theta_quantum):
        apply_quantum_circuit(x, theta_quantum, q_layout)
        return qml.state()

    return state_qnode, q_layout


def make_scalar_critic_model(
    layout: CircuitLayout,
    qpu_device: str = "default.qubit",
):
    full_layout = CircuitLayout(
        circuit=layout.circuit,
        n_layers=layout.n_layers,
        n_qubits=layout.n_qubits,
        include_readout=True,
        rotation=layout.rotation,
        n_drops=layout.n_drops,
        strategy=layout.strategy,
        keep=layout.keep,
        mod_type=layout.mod_type,
        theta_dim=layout.theta_dim,
        mixing_seed=layout.mixing_seed,
    )

    q_layout = CircuitLayout(
        circuit=layout.circuit,
        n_layers=layout.n_layers,
        n_qubits=layout.n_qubits,
        include_readout=False,
        rotation=layout.rotation,
        n_drops=layout.n_drops,
        strategy=layout.strategy,
        keep=layout.keep,
        mod_type=layout.mod_type,
        theta_dim=layout.theta_dim,
        mixing_seed=layout.mixing_seed,
    )

    dev = qml.device(qpu_device, wires=layout.n_qubits)
    output_wires = full_layout.output_wires

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def expval_qnode(x, theta_quantum):
        apply_quantum_circuit(x, theta_quantum, q_layout)
        return [qml.expval(qml.PauliZ(w)) for w in output_wires]

    def q_value_fn(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        theta_quantum = theta[: full_layout.quantum_param_size]
        readout_w, readout_b = unpack_readout(theta, full_layout)

        z_values = expval_qnode(x, theta_quantum)

        if isinstance(z_values, torch.Tensor):
            z = z_values.reshape(-1)
        else:
            z = torch.stack(list(z_values)).reshape(-1)

        return torch.dot(readout_w, z) + readout_b

    return q_value_fn, full_layout


class PQCMetricRunner:
    def __init__(
        self,
        state_samples: int = 5000,
        n_bins: int = 75,
        seed: int = 42,
    ):
        self.state_samples = state_samples
        self.n_bins = n_bins
        self.rng = np.random.default_rng(seed)

    def sample_data_conditioned_statevectors(
        self,
        state_qnode,
        q_layout: CircuitLayout,
        x_ref: np.ndarray,
    ) -> np.ndarray:
        x_ref = np.asarray(x_ref, dtype=np.float64)

        if x_ref.ndim != 2 or x_ref.shape[1] != q_layout.n_qubits:
            raise ValueError(
                f"x_ref must have shape (N, {q_layout.n_qubits}); "
                f"got {x_ref.shape}."
            )

        dim = 2**q_layout.n_qubits
        states = np.zeros((self.state_samples, dim), dtype=np.complex128)

        for i in range(self.state_samples):
            x = x_ref[self.rng.integers(0, len(x_ref))]
            theta_quantum = sample_theta(self.rng, q_layout, torch_tensor=False)
            states[i] = statevector_to_numpy(state_qnode(x, theta_quantum))

        return states

    def expressibility_and_entanglement(
        self,
        layout: CircuitLayout,
        x_ref: np.ndarray,
    ) -> Dict[str, float]:
        state_qnode, q_layout = make_state_qnode(layout)

        states = self.sample_data_conditioned_statevectors(
            state_qnode=state_qnode,
            q_layout=q_layout,
            x_ref=x_ref,
        )

        half = self.state_samples // 2
        bra = states[:half]
        ket = states[half : 2 * half]

        overlaps = np.einsum("ij,ij->i", bra.conj(), ket)
        fidelities = np.abs(overlaps) ** 2

        log_edges = np.logspace(-6, 0, self.n_bins)
        bin_edges = np.insert(log_edges, 0, 0.0)
        bin_widths = np.diff(bin_edges)
        bin_mids = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        pqc_hist, _ = np.histogram(fidelities, bins=bin_edges, density=False)
        pqc_hist = pqc_hist / max(pqc_hist.sum(), 1)

        haar_hist = haar_fidelity_pdf(bin_mids, layout.n_qubits) * bin_widths
        haar_hist = haar_hist / haar_hist.sum()

        q_values = np.asarray(
            [meyer_wallach(state, layout.n_qubits) for state in states],
            dtype=np.float64,
        )

        return {
            "expressibility_dkl": kl_divergence(pqc_hist, haar_hist),
            "entangling_capability_mean": float(q_values.mean()),
            "entangling_capability_std": (
                float(q_values.std(ddof=1)) if len(q_values) > 1 else 0.0
            ),
            "haar_entangling_mean": float(
                (2**layout.n_qubits - 2) / (2**layout.n_qubits + 1)
            ),
            "quantum_params": float(q_layout.quantum_param_size),
            "final_active_qubits": float(layout.n_outputs),
        }

    def empirical_fisher_scalar_critic(
        self,
        q_value_fn,
        theta: torch.Tensor,
        x_ref: torch.Tensor,
        sigma2: float = 1.0,
    ) -> torch.Tensor:
        theta = theta.detach().clone().requires_grad_(True)
        d = theta.numel()

        F = torch.zeros((d, d), dtype=torch.float64)

        for x in x_ref:
            q = q_value_fn(x, theta)

            grad = torch.autograd.grad(
                q,
                theta,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )[0].reshape(-1)

            F += torch.outer(grad, grad) / sigma2

        return (0.5 * (F + F.T) / len(x_ref)).detach()

    def effective_dimension_scalar_critic(
        self,
        layout: CircuitLayout,
        x_ref: np.ndarray,
        n_values: Iterable[int] = (1_000, 10_000, 100_000, 1_000_000),
        n_theta_samples: int = 100,
        fisher_x_samples: Optional[int] = 128,
        sigma2: float = 1.0,
    ) -> Dict[str, Dict[str, float]]:
        x_ref_np = np.asarray(x_ref, dtype=np.float64)

        if fisher_x_samples is not None and fisher_x_samples < len(x_ref_np):
            idx = self.rng.choice(
                len(x_ref_np),
                size=fisher_x_samples,
                replace=False,
            )
            x_ref_np = x_ref_np[idx]

        x_ref_t = torch.tensor(x_ref_np, dtype=torch.float64)

        q_value_fn, full_layout = make_scalar_critic_model(layout)
        d = full_layout.total_size

        theta_bank = [
            sample_theta(self.rng, full_layout, torch_tensor=True)
            for _ in range(n_theta_samples)
        ]

        print(
            f"[Effective Dimension] circuit={layout.circuit}, "
            f"layers={layout.n_layers}, d={d}, "
            f"theta_samples={n_theta_samples}, x_samples={len(x_ref_t)}, "
            f"output_qubits={full_layout.n_outputs}"
        )

        fishers: List[torch.Tensor] = []
        traces: List[torch.Tensor] = []

        for theta in theta_bank:
            F = self.empirical_fisher_scalar_critic(
                q_value_fn=q_value_fn,
                theta=theta,
                x_ref=x_ref_t,
                sigma2=sigma2,
            )

            fishers.append(F)
            traces.append(torch.trace(F))

        mean_trace = torch.stack(traces).mean().clamp_min(1e-12)

        log_sqrt_dets_by_n: Dict[int, List[torch.Tensor]] = {
            int(n): [] for n in n_values
        }

        spectrum_rows: List[Dict[str, float]] = []

        for F in fishers:
            F_hat = (d / mean_trace) * F
            eigvals = torch.linalg.eigvalsh(F_hat).clamp_min(0.0)
            eig_np = eigvals.cpu().numpy()

            spectrum_rows.append(
                {
                    "rank_eps_1e-8": float(np.sum(eig_np > 1e-8)),
                    "max_eig": float(eig_np.max(initial=0.0)),
                    "median_eig": float(np.median(eig_np)),
                    "trace": float(eig_np.sum()),
                }
            )

            for n in n_values:
                n = int(n)
                alpha = float(n) / (2.0 * math.pi * math.log(float(n)))
                log_sqrt_dets_by_n[n].append(
                    0.5 * torch.log1p(alpha * eigvals).sum()
                )

        results: Dict[str, Dict[str, float]] = {}

        for n, values in log_sqrt_dets_by_n.items():
            alpha = float(n) / (2.0 * math.pi * math.log(float(n)))
            log_mean = torch.logsumexp(torch.stack(values), dim=0) - math.log(len(values))
            d_eff = 2.0 * log_mean / math.log(alpha)

            results[str(n)] = {
                "effective_dimension": float(d_eff),
                "normalized_effective_dimension": float(d_eff / d),
                "total_params_including_readout": float(d),
                "mean_trace_before_normalization": float(mean_trace),
                "fisher_rank_eps_1e-8_mean": float(
                    np.mean([s["rank_eps_1e-8"] for s in spectrum_rows])
                ),
                "fisher_max_eig_mean": float(
                    np.mean([s["max_eig"] for s in spectrum_rows])
                ),
                "fisher_median_eig_mean": float(
                    np.mean([s["median_eig"] for s in spectrum_rows])
                ),
            }

        return results

    def run_layer(
        self,
        layout: CircuitLayout,
        x_ref: np.ndarray,
        n_theta_samples: int,
        fisher_x_samples: Optional[int],
        n_values: Iterable[int],
        sigma2: float,
    ) -> Dict[str, Any]:
        print("\n" + "=" * 80)

        print(
            f"PQC metrics | circuit={layout.circuit} | "
            f"layers={layout.n_layers} | qubits={layout.n_qubits} | "
            f"output_qubits={layout.n_outputs}"
        )

        if layout.is_pooling_circuit:
            extra = ""

            if layout.circuit == "modpooling":
                extra = f", mod={layout.mod_type.upper()}, theta_dim={layout.theta_dim}"

            print(
                f"Pooling: circuit={layout.circuit}{extra}, "
                f"keep={layout.keep}, strategy={layout.strategy}, "
                f"n_drops={layout.n_drops_repr}, "
                f"n_drops_schedule={layout.n_drops_schedule}, "
                f"active_schedule={layout.active_schedule}"
            )

        print("=" * 80)

        sim_metrics = self.expressibility_and_entanglement(
            layout=layout,
            x_ref=x_ref,
        )

        ed_all = self.effective_dimension_scalar_critic(
            layout=layout,
            x_ref=x_ref,
            n_values=n_values,
            n_theta_samples=n_theta_samples,
            fisher_x_samples=fisher_x_samples,
            sigma2=sigma2,
        )

        largest_n = str(max(int(k) for k in ed_all.keys()))
        ed_metrics = ed_all[largest_n]

        row: Dict[str, Any] = {
            "circuit": layout.circuit,
            "layer": float(layout.n_layers),
            "n_qubits": float(layout.n_qubits),
            "pooling_strategy": layout.strategy if layout.is_pooling_circuit else "none",
            "pooling_keep": layout.keep if layout.is_pooling_circuit else "none",
            "mod_type": layout.mod_type if layout.circuit == "modpooling" else "none",
            "theta_dim": float(layout.theta_dim or 0),
            "n_drops": layout.n_drops_repr if layout.is_pooling_circuit else "0",
            "n_drops_schedule": (
                ",".join(str(v) for v in layout.n_drops_schedule)
                if layout.is_pooling_circuit
                else "0"
            ),
            "active_schedule": (
                " -> ".join(str(s) for s in layout.active_schedule)
                if layout.is_pooling_circuit
                else str(layout.active_schedule)
            ),
            "final_active_qubits": float(layout.n_outputs),
            **sim_metrics,
            "effective_dimension": ed_metrics["effective_dimension"],
            "normalized_effective_dimension": ed_metrics["normalized_effective_dimension"],
            "params_including_readout": ed_metrics["total_params_including_readout"],
            "critic_params_including_readout": ed_metrics["total_params_including_readout"],
            "fisher_rank_eps_1e-8_mean": ed_metrics["fisher_rank_eps_1e-8_mean"],
            "fisher_max_eig_mean": ed_metrics["fisher_max_eig_mean"],
            "fisher_median_eig_mean": ed_metrics["fisher_median_eig_mean"],
        }

        print(f"Expressibility D_KL          : {row['expressibility_dkl']:.6f}  (lower is better)")
        print(f"Entangling capability mean   : {row['entangling_capability_mean']:.6f}")
        print(f"Haar entangling mean         : {row['haar_entangling_mean']:.6f}")
        print(f"Effective dimension          : {row['effective_dimension']:.6f}")
        print(f"Normalized effective dim     : {row['normalized_effective_dimension']:.6f}")
        print(f"Fisher rank mean, eps=1e-8   : {row['fisher_rank_eps_1e-8_mean']:.2f}")
        print(f"Quantum params               : {row['quantum_params']:.0f}")
        print(f"Params incl. scalar readout  : {row['params_including_readout']:.0f}")

        return row


def save_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("No rows to save.")

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    circuit: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    layers = [float(r["layer"]) for r in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(
        layers,
        [float(r["expressibility_dkl"]) for r in rows],
        marker="o",
    )
    plt.yscale("log")
    plt.xlabel("Number of layers")
    plt.ylabel("Expressibility D_KL, log scale (lower is better)")
    plt.title(f"{circuit}: data-conditioned expressibility")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "expressibility_dkl.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        layers,
        [float(r["entangling_capability_mean"]) for r in rows],
        marker="s",
        label="Entangling capability",
    )
    plt.plot(
        layers,
        [float(r["normalized_effective_dimension"]) for r in rows],
        marker="d",
        label="Norm. effective dimension",
    )
    plt.xlabel("Number of layers")
    plt.ylabel("Metric value")
    plt.title(f"{circuit}: entanglement and normalized effective dimension")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "entanglement_effective_dimension.png", dpi=200)
    plt.close()

    if any(float(r["final_active_qubits"]) != float(rows[0]["n_qubits"]) for r in rows):
        plt.figure(figsize=(8, 5))
        plt.plot(
            layers,
            [float(r["final_active_qubits"]) for r in rows],
            marker="o",
        )
        plt.xlabel("Number of layers")
        plt.ylabel("Final active qubits")
        plt.title(f"{circuit}: active qubits after pooling")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "final_active_qubits.png", dpi=200)
        plt.close()





# =============================================================================
# Paper VQC metric sweep: LunarLander-v3 + InvertedPendulum-v5
# =============================================================================

# Five depths, matching the visual density of the reference figure, with a hard
# maximum of 8 layers. All three architectures are evaluated at exactly the same
# depths so Data Re-uploading is depth-matched to both pooling VQCs.
DEFAULT_LAYERS: Tuple[int, ...] = (1, 2, 4, 6, 8)
MAX_ALLOWED_LAYER = 8

ARCHITECTURES: Tuple[Tuple[str, str], ...] = (
    ("datareuploading", "Data Re-uploading VQC"),
    ("modpooling", "Mod-C Pooling VQC"),
    ("selectionpooling", "Selection Pooling VQC"),
)

ENV_CONFIGS: Dict[str, Dict[str, Any]] = {
    # Critic setting from your LunarLander training:
    # obs(8) + action(2) -> prenet [32, 10] -> 10-qubit VQC.
    "LunarLander-v3": {
        "n_qubits": 10,
        "continuous": True,
        "raw_critic_dim": 10,
        "output_filename": "lunarlander_all_vqc_metrics.png",
    },
    # Critic setting from your InvertedPendulum training:
    # obs(4) + action(1) -> prenet [16, 4] -> 4-qubit VQC.
    # Because this standalone circuit-metric script does not load a trained
    # checkpoint, 5D raw critic inputs are deterministically projected to 4D.
    "InvertedPendulum-v5": {
        "n_qubits": 4,
        "continuous": False,
        "raw_critic_dim": 5,
        "output_filename": "invertedpendulum_all_vqc_metrics.png",
    },
}


def selection_schedule(n_layers: int) -> Tuple[int, ...]:
    """Truncate the trained alternating selection schedule to the requested depth.

    The LunarLander selection critic used [0,1,0,1,...]. We use the same rule for
    both environments so the architecture comparison is defined consistently.
    """
    return tuple(0 if i % 2 == 0 else 1 for i in range(n_layers))


def collect_critic_data(
    env_name: str,
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """Collect observation-action critic inputs from the actual Gymnasium env."""
    if env_name == "LunarLander-v3":
        env = gym.make(env_name, continuous=True)
    elif env_name == "InvertedPendulum-v5":
        env = gym.make(env_name)
    else:
        raise ValueError(f"Unsupported environment: {env_name}")

    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    rows: List[np.ndarray] = []

    for _ in range(n_samples):
        obs_np = np.asarray(obs, dtype=np.float64).reshape(-1)
        action = np.asarray(env.action_space.sample(), dtype=np.float64).reshape(-1)
        rows.append(np.concatenate([obs_np, action], axis=0))

        # Advance the environment with a separately sampled action.
        step_action = env.action_space.sample()
        obs, _, terminated, truncated, _ = env.step(step_action)
        if terminated or truncated:
            obs, _ = env.reset()

    env.close()
    return np.asarray(rows, dtype=np.float64)


def prepare_qnn_inputs(
    x_raw: np.ndarray,
    n_qubits: int,
    clip: float = 1.0,
) -> np.ndarray:
    """Map raw critic features to the QNN width reproducibly.

    LunarLander critic is already 10D -> 10 qubits.
    InvertedPendulum critic is 5D -> the trained prenet ended at 4 units. Since
    prenet checkpoint weights are not part of this standalone metric script, a
    deterministic SVD projection is used only to reproduce that 4D QNN input
    width. The circuit architecture itself is unchanged.
    """
    x = normalize_features(np.asarray(x_raw, dtype=np.float64), clip=5.0)

    if x.shape[1] == n_qubits:
        return np.clip(x, -clip, clip)

    if x.shape[1] < n_qubits:
        raise ValueError(
            f"Raw input width {x.shape[1]} is smaller than n_qubits={n_qubits}."
        )

    centered = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:n_qubits].T
    latent = centered @ basis
    return normalize_features(latent, clip=clip)


def architecture_layout(
    circuit: str,
    n_layers: int,
    n_qubits: int,
    rotation: str,
    mixing_seed: int,
) -> CircuitLayout:
    if circuit == "datareuploading":
        return CircuitLayout(
            circuit="datareuploading",
            n_layers=n_layers,
            n_qubits=n_qubits,
            include_readout=True,
            rotation=rotation,
            n_drops=0,
            strategy="partial",
            mixing_seed=mixing_seed,
        )

    if circuit == "modpooling":
        return CircuitLayout(
            circuit="modpooling",
            n_layers=n_layers,
            n_qubits=n_qubits,
            include_readout=True,
            rotation=rotation,
            n_drops=1,
            strategy="partial",
            keep="control",
            mod_type="c",
            mixing_seed=mixing_seed,
        )

    if circuit == "selectionpooling":
        return CircuitLayout(
            circuit="selectionpooling",
            n_layers=n_layers,
            n_qubits=n_qubits,
            include_readout=True,
            rotation=rotation,
            n_drops=selection_schedule(n_layers),
            strategy="scheduled",
            keep="control",
            mixing_seed=mixing_seed,
        )

    raise ValueError(f"Unknown circuit: {circuit}")


def metric_seed(base_seed: int, env_name: str, circuit: str, layer: int) -> int:
    env_offset = 0 if env_name == "LunarLander-v3" else 10_000
    arch_offset = {
        "datareuploading": 0,
        "modpooling": 1_000,
        "selectionpooling": 2_000,
    }[circuit]
    return base_seed + env_offset + arch_offset + layer


def load_existing_rows(csv_path: Path) -> List[Dict[str, Any]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def completed_keys(rows: Sequence[Dict[str, Any]]) -> set[Tuple[str, str, int]]:
    keys: set[Tuple[str, str, int]] = set()
    for row in rows:
        try:
            keys.add((str(row["environment"]), str(row["circuit"]), int(float(row["layer"]))))
        except (KeyError, ValueError, TypeError):
            continue
    return keys


def plot_environment_reference_style(
    rows: Sequence[Dict[str, Any]],
    env_name: str,
    layers: Sequence[int],
    out_path: Path,
) -> None:
    """Create the three-panel figure in the same layout as the supplied example."""
    panel_order = [
        ("datareuploading", "(a) Data Re-uploading VQC"),
        ("modpooling", "(b) Mod-C Pooling VQC"),
        ("selectionpooling", "(c) Selection Pooling VQC"),
    ]

    env_rows = [r for r in rows if str(r["environment"]) == env_name]
    if not env_rows:
        return

    # Index completed rows for deterministic layer ordering.
    by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for row in env_rows:
        by_key[(str(row["circuit"]), int(float(row["layer"])))] = row

    missing = [
        (circuit, layer)
        for circuit, _ in panel_order
        for layer in layers
        if (circuit, int(layer)) not in by_key
    ]
    if missing:
        print(f"Skipping final plot for {env_name}; missing {len(missing)} results.")
        return

    # Match the visual language of the provided figure.
    express_color = "#e41a1c"
    entangle_color = "#d95f02"
    effective_color = "#009e73"
    param_color = "#31688e"

    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
    })

    fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharey=True)
    right_axes = []

    # Use one common parameter scale across all three panels, as in the example.
    param_values = [float(r["quantum_params"]) for r in env_rows]
    param_max = max(param_values) if param_values else 1.0
    right_ylim = (0.0, max(1.0, param_max * 1.12))

    for idx, (circuit, panel_title) in enumerate(panel_order):
        ax = axes[idx]
        panel_rows = [by_key[(circuit, int(layer))] for layer in layers]
        x = np.asarray(layers, dtype=float)

        express = [float(r["expressibility_dkl"]) for r in panel_rows]
        entangle = [float(r["entangling_capability_mean"]) for r in panel_rows]
        effective = [float(r["normalized_effective_dimension"]) for r in panel_rows]
        params = [float(r["quantum_params"]) for r in panel_rows]

        l1, = ax.plot(
            x, express, color=express_color, marker="o", linewidth=2.2,
            markersize=6, label=r"Expressibility $D_{KL}$"
        )
        l2, = ax.plot(
            x, entangle, color=entangle_color, marker="s", linestyle="--",
            linewidth=2.2, markersize=6, label="Entangling Capacity"
        )
        l3, = ax.plot(
            x, effective, color=effective_color, marker="^", linestyle="-.",
            linewidth=2.2, markersize=7, label="Normalized Effective Dimension"
        )

        ax.set_title(panel_title)
        ax.set_xlabel("Number of VQC Layers")
        ax.set_xticks(list(layers))
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.28)

        if idx == 0:
            ax.set_ylabel("Metric Value")

        ax_r = ax.twinx()
        right_axes.append(ax_r)
        bars = ax_r.bar(
            x, params, width=0.34, color=param_color, alpha=0.88,
            edgecolor="black", linewidth=0.6, label="Quantum Parameters"
        )
        ax_r.set_ylim(*right_ylim)
        ax_r.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)

        # Only the right-most panel displays the secondary-axis labels.
        if idx == 2:
            ax_r.set_ylabel("Number of Quantum Parameters")
        else:
            ax_r.tick_params(axis="y", labelright=False)
            ax_r.yaxis.get_offset_text().set_visible(False)

    fig.suptitle(
        f"VQC Metrics for the {env_name} Critic Setting",
        fontsize=20,
        fontweight="bold",
        y=0.99,
    )

    # Figure-level legend, centered above the panels.
    from matplotlib.patches import Patch
    handles = [
        axes[0].lines[0],
        axes[0].lines[1],
        axes[0].lines[2],
        Patch(facecolor=param_color, edgecolor="black", label="Quantum Parameters"),
    ]
    labels = [
        r"Expressibility $D_{KL}$",
        "Entangling Capacity",
        "Normalized Effective Dimension",
        "Quantum Parameters",
    ]
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925),
        ncol=4, frameon=True
    )

    fig.subplots_adjust(top=0.73, left=0.055, right=0.965, bottom=0.14, wspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_and_validate_layers(text: Optional[str]) -> Tuple[int, ...]:
    if text is None:
        layers = DEFAULT_LAYERS
    else:
        layers = tuple(parse_layers(text))

    if not layers:
        raise ValueError("At least one layer depth is required.")
    if min(layers) < 1:
        raise ValueError("Every layer depth must be >= 1.")
    if max(layers) > MAX_ALLOWED_LAYER:
        raise ValueError(
            f"Maximum allowed layer is {MAX_ALLOWED_LAYER}; got {max(layers)}."
        )
    if len(set(layers)) != len(layers):
        raise ValueError("Layer depths must be unique.")
    return tuple(sorted(layers))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run VQC capability metrics for LunarLander-v3 and "
            "InvertedPendulum-v5 critic settings. Evaluates Data Re-uploading, "
            "Mod-C pooling, and Selection pooling at matched depths with a hard "
            "maximum of 8 VQC layers, then creates three-panel plots matching "
            "the supplied paper figure style."
        )
    )
    parser.add_argument(
        "--env",
        choices=["all", "lunarlander", "invertedpendulum"],
        default="all",
        help="Default: run both environments in one invocation.",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Comma-separated depths. Default: 1,2,4,6,8. Hard maximum: 8.",
    )
    parser.add_argument("--x_samples", type=int, default=1000)
    parser.add_argument("--state_samples", type=int, default=5000)
    parser.add_argument("--bins", type=int, default=75)
    parser.add_argument("--theta_samples", type=int, default=100)
    parser.add_argument("--fisher_x_samples", type=int, default=128)
    parser.add_argument("--sigma2", type=float, default=1.0)
    parser.add_argument("--rotation", choices=["X", "Y", "Z"], default="X")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixing_seed", type=int, default=1234)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results/vqc_metrics_max8",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test only; reduces Monte Carlo/Fisher samples.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute completed rows instead of resuming from all_metrics.csv.",
    )
    args = parser.parse_args()

    layers = parse_and_validate_layers(args.layers)

    if args.quick:
        args.x_samples = min(args.x_samples, 64)
        args.state_samples = min(args.state_samples, 100)
        args.theta_samples = min(args.theta_samples, 4)
        args.fisher_x_samples = min(args.fisher_x_samples, 16)
        print("WARNING: --quick is only for testing code execution, not paper results.")

    if args.env == "all":
        env_names = ["LunarLander-v3", "InvertedPendulum-v5"]
    elif args.env == "lunarlander":
        env_names = ["LunarLander-v3"]
    else:
        env_names = ["InvertedPendulum-v5"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_csv = out_dir / "all_metrics.csv"

    if args.overwrite and all_csv.exists():
        all_csv.unlink()

    rows: List[Dict[str, Any]] = load_existing_rows(all_csv)
    done = completed_keys(rows)

    print("\nMetric sweep plan")
    print("=" * 92)
    print(f"Layers             : {list(layers)} (hard maximum = {MAX_ALLOWED_LAYER})")
    print("Architectures      : Data Re-uploading, Mod-C pooling, Selection pooling")
    print("Depth matching     : identical layer grid for all three VQCs")
    print("Mod-C pooling      : partial, n_drops=1, keep=control")
    print("Selection pooling  : scheduled [0,1,0,1,...], truncated to each depth")
    print(f"Environments       : {', '.join(env_names)}")
    print("=" * 92)

    n_values = (1_000, 10_000, 100_000, 1_000_000)

    for env_name in env_names:
        cfg = ENV_CONFIGS[env_name]
        n_qubits = int(cfg["n_qubits"])

        x_raw = collect_critic_data(
            env_name=env_name,
            n_samples=args.x_samples,
            seed=args.seed,
        )
        x_ref = prepare_qnn_inputs(x_raw, n_qubits=n_qubits)

        print(
            f"\nReference inputs | {env_name} | raw={x_raw.shape} -> "
            f"QNN={x_ref.shape} | qubits={n_qubits}"
        )

        for circuit, architecture_label in ARCHITECTURES:
            for layer in layers:
                key = (env_name, circuit, int(layer))
                if key in done and not args.overwrite:
                    print(f"[resume] skip {env_name} | {circuit} | L={layer}")
                    continue

                print("\n" + "#" * 92)
                print(
                    f"{env_name} | {architecture_label} | "
                    f"layer={layer}/{max(layers)} | qubits={n_qubits}"
                )
                print("#" * 92)

                layout = architecture_layout(
                    circuit=circuit,
                    n_layers=int(layer),
                    n_qubits=n_qubits,
                    rotation=args.rotation,
                    mixing_seed=args.mixing_seed,
                )

                runner = PQCMetricRunner(
                    state_samples=args.state_samples,
                    n_bins=args.bins,
                    seed=metric_seed(args.seed, env_name, circuit, int(layer)),
                )

                metric_row = runner.run_layer(
                    layout=layout,
                    x_ref=x_ref,
                    n_theta_samples=args.theta_samples,
                    fisher_x_samples=args.fisher_x_samples,
                    n_values=n_values,
                    sigma2=args.sigma2,
                )

                row: Dict[str, Any] = {
                    "environment": env_name,
                    "setting": "critic",
                    "architecture_label": architecture_label,
                    **metric_row,
                }
                rows.append(row)
                done.add(key)

                # Preserve progress after every completed layer.
                save_csv(rows, all_csv)
                env_rows = [r for r in rows if str(r["environment"]) == env_name]
                save_csv(env_rows, out_dir / env_name / "metrics.csv")

        # Plot this environment once all requested architecture/depth rows exist.
        env_rows = [r for r in rows if str(r["environment"]) == env_name]
        plot_environment_reference_style(
            rows=env_rows,
            env_name=env_name,
            layers=layers,
            out_path=out_dir / env_name / str(cfg["output_filename"]),
        )

    print("\n" + "=" * 92)
    print("VQC METRICS COMPLETE")
    print(f"Combined CSV : {all_csv}")
    for env_name in env_names:
        cfg = ENV_CONFIGS[env_name]
        print(
            f"{env_name:22s}: "
            f"{out_dir / env_name / str(cfg['output_filename'])}"
        )
    print("=" * 92)


if __name__ == "__main__":
    main()
