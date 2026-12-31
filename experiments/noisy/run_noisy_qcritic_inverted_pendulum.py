"""Run InvertedPendulum-v5 with the existing QSAC quantum critic under
hardware-like PennyLane noise.

This file intentionally does NOT modify components/qnetworks.py.  Instead it
patches only HybridModel at runtime, then launches the existing
QuantumSACExperiment.  The SAC algorithm, replay buffer, classical actor,
normalization, logging, and environment therefore remain the same as in the
original project.

Noise model
-----------
* PennyLane ``default.mixed`` density-matrix simulator
* depolarizing noise after circuit operations
* amplitude damping after circuit operations
* phase damping after circuit operations
* bit-flip readout error at the end of the circuit
* optional finite-shot sampling

For training, ``shots: null`` is recommended because it keeps mixed-state
channel noise while retaining differentiable analytic expectation values.
Setting a finite number of shots makes the simulation more hardware-like, but
can make QSAC training dramatically slower because gradients generally require
sampling-based differentiation.
"""

import argparse
import os
import time
from typing import List

# Keep the same CPU-thread setup as the original main.py.
_NCPU = os.cpu_count() or 1
os.environ.setdefault("OMP_NUM_THREADS", str(_NCPU))
os.environ.setdefault("MKL_NUM_THREADS", str(_NCPU))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_NCPU))
os.environ.setdefault("NUMEXPR_NUM_THREADS", str(_NCPU))
os.environ.setdefault("OMP_PROC_BIND", "spread")
os.environ.setdefault("OMP_PLACES", "cores")

import pennylane as qml
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from distributed.mpi_utils import get_rank, get_world_size
from utils.helper import loadConfig, _compute_final_active_wires

# Import the module itself so HybridModel can be patched before the experiment
# creates QSACActorAgent / QuantumHybridActor instances.
import components.qnetworks as qnetworks
from components.networks import MLP


torch.set_num_threads(int(os.environ.get("CPU_THREADS", _NCPU)))
torch.set_num_interop_threads(int(os.environ.get("TORCH_INTEROP_THREADS", "1")))


def _get(cfg, path, default=None):
    """Small dot-path reader that works with OmegaConf DictConfig."""
    cur = cfg
    for key in path.split("."):
        try:
            if key not in cur:
                return default
            cur = cur[key]
        except (TypeError, KeyError):
            return default
    return cur


def _validate_probability(name: str, value: float):
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def _noise_insert():
    """Compatibility helper for recent and older PennyLane versions."""
    if hasattr(qml, "noise") and hasattr(qml.noise, "insert"):
        return qml.noise.insert
    if hasattr(qml, "transforms") and hasattr(qml.transforms, "insert"):
        return qml.transforms.insert
    raise RuntimeError(
        "This PennyLane version does not provide qml.noise.insert / "
        "qml.transforms.insert. Please upgrade PennyLane."
    )


def install_noisy_hybrid_model(config):
    """Patch components.qnetworks.HybridModel with a noisy mixed-state version."""

    noise_enabled = bool(_get(config, "noise.enabled", True))
    if not noise_enabled:
        raise ValueError("noise.enabled must be true for this runner")

    p_depol = float(_get(config, "noise.depolarizing_prob", 0.005))
    gamma_amp = float(_get(config, "noise.amplitude_damping", 0.002))
    gamma_phase = float(_get(config, "noise.phase_damping", 0.002))
    p_readout = float(_get(config, "noise.readout_bitflip", 0.01))
    shots = _get(config, "noise.shots", None)

    for name, value in (
        ("noise.depolarizing_prob", p_depol),
        ("noise.amplitude_damping", gamma_amp),
        ("noise.phase_damping", gamma_phase),
        ("noise.readout_bitflip", p_readout),
    ):
        _validate_probability(name, value)

    if shots is not None:
        shots = int(shots)
        if shots <= 0:
            raise ValueError(f"noise.shots must be null or a positive integer, got {shots}")

    insert = _noise_insert()

    def gate_noise(p_dep, amp, phase, wires):
        """Single-wire hardware-like channel sequence inserted after operations."""
        if p_dep > 0.0:
            qml.DepolarizingChannel(p_dep, wires=wires)
        if amp > 0.0:
            qml.AmplitudeDamping(amp, wires=wires)
        if phase > 0.0:
            qml.PhaseDamping(phase, wires=wires)

    class NoisyHybridModel(nn.Module):
        """Drop-in replacement for the project's original HybridModel."""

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
            out_post_act="Linear",
        ):
            super().__init__()

            self.prenet = None
            if prenet_size is not None:
                prenet_dims = [input_dim, *prenet_size]
                self.prenet = MLP(
                    layer_dims=prenet_dims,
                    hidden_act=hidden_pre_act,
                    output_act=out_pre_act,
                )
                n_qubits = prenet_dims[-1]
            else:
                n_qubits = input_dim

            # Noisy quantum channels require a mixed-state simulator.
            base_dev = qml.device("default.mixed", wires=n_qubits, shots=shots)

            # Add gate/decoherence noise after circuit operations. PennyLane's
            # insert transform applies a one-wire channel to the involved wires.
            dev = insert(
                base_dev,
                op=gate_noise,
                op_args=(p_depol, gamma_amp, gamma_phase),
                position="all",
            )

            # Approximate measurement/readout error by a bit flip immediately
            # before the terminal measurements.
            if p_readout > 0.0:
                dev = insert(
                    dev,
                    op=qml.BitFlip,
                    op_args=p_readout,
                    position="end",
                )

            VQC, weight_shapes = qnetworks.getVQC(
                n_qubits,
                qnn_layers,
                qnn_type,
                pooling_type,
                n_drops=n_drops,
                mixing_seed=mixing_seed,
            )

            # Analytic density-matrix simulation supports efficient autodiff.
            # Finite-shot execution must use a sampling-compatible gradient.
            diff_method = "backprop" if shots is None else "parameter-shift"
            qnode = qml.QNode(
                VQC,
                dev,
                interface="torch",
                diff_method=diff_method,
            )
            self.qlayer = qml.qnn.TorchLayer(qnode, weight_shapes)

            if qnn_type == "PoolingVQC":
                if pooling_type is None:
                    raise ValueError(
                        "pooling_type must be provided when qnn_type='PoolingVQC'"
                    )
                if pooling_type.startswith("mod"):
                    strategy = pooling_type[6:]
                elif pooling_type.startswith("selection"):
                    strategy = pooling_type.split("_")[-1]
                else:
                    raise ValueError(f"Unsupported pooling_type: {pooling_type}")

                final_active_wires = _compute_final_active_wires(
                    n_qubits,
                    qnn_layers,
                    strategy,
                    n_drops=n_drops,
                    keep="control",
                )
                q_out_dim = len(final_active_wires)
            else:
                q_out_dim = n_qubits

            if postnet_size is not None:
                postnet_dims = [q_out_dim, *postnet_size, output_dim]
                self.postnet = MLP(
                    postnet_dims,
                    hidden_act=hidden_post_act,
                    output_act=out_post_act,
                )
            else:
                self.postnet = qnetworks.layer_init(
                    nn.Linear(q_out_dim, output_dim),
                    init_type="kaiming_normal_",
                    w_scale=1e-3,
                )

        def forward(self, x):
            if self.prenet is not None:
                x = self.prenet(x)
            x = self.qlayer(x)
            return self.postnet(x)

    # QuantumHybridActor.__init__ resolves HybridModel from this module's global
    # namespace at runtime, so this patch changes only the quantum model created
    # for this process; no source file in the project is edited.
    qnetworks.HybridModel = NoisyHybridModel

    return {
        "device": "default.mixed",
        "depolarizing_prob": p_depol,
        "amplitude_damping": gamma_amp,
        "phase_damping": gamma_phase,
        "readout_bitflip": p_readout,
        "shots": shots,
        "diff_method": "backprop" if shots is None else "parameter-shift",
    }


def get_args():
    parser = argparse.ArgumentParser(
        description="Train noisy PennyLane QSAC quantum critic on InvertedPendulum-v5"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/QSAC_noisy_critic_InvertedPendulum-v5.yaml",
    )
    return parser.parse_args()


def main():
    args = get_args()
    config = loadConfig(configDir=args.config)
    OmegaConf.resolve(config)

    # This runner is intentionally dedicated to the requested experiment.
    if str(config["env"]["name"]) != "InvertedPendulum-v5":
        raise ValueError("This runner expects env.name: InvertedPendulum-v5")
    if str(config["train"]["mode"]).lower() != "critic":
        raise ValueError("This runner expects train.mode: Critic")

    config["resume"] = {
        "run_id": None,
        "type": None,
        "config_path": None,
    }

    noise_summary = install_noisy_hybrid_model(config)

    # Import after patching qnetworks.HybridModel.
    from experiments.QuantumSAC import QuantumSACExperiment

    if get_rank() == 0:
        print("=" * 72)
        print("Noisy QSAC quantum-critic experiment")
        print(f"Environment       : {config['env']['name']}")
        print(f"QNN               : {config['train']['qnn_type']}")
        print(f"Pooling           : {config['train']['pooling_type']}")
        print(f"QNN layers        : {config['train']['qnn_layers']}")
        print(f"PennyLane device  : {noise_summary['device']}")
        print(f"Depolarizing p    : {noise_summary['depolarizing_prob']}")
        print(f"Amplitude damping : {noise_summary['amplitude_damping']}")
        print(f"Phase damping     : {noise_summary['phase_damping']}")
        print(f"Readout bit flip  : {noise_summary['readout_bitflip']}")
        print(f"Shots             : {noise_summary['shots']}")
        print(f"Diff method       : {noise_summary['diff_method']}")
        print("=" * 72)

    start_time = time.perf_counter()

    if get_world_size() == 1:
        exp = QuantumSACExperiment(config)
    else:
        exp = QuantumSACExperiment(config, rank=get_rank())

    exp.run()

    elapsed = time.perf_counter() - start_time
    if get_world_size() == 1:
        print(f"Total runtime : {elapsed}s")
    else:
        print(f"Total runtime {get_rank()} : {elapsed}s")


if __name__ == "__main__":
    main()
