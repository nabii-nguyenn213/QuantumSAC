import torch 
import torch.nn as nn 
import pennylane as qml 
from typing import Sequence, List 

def _compute_active_dims_per_layer(n_qubits, qnn_layers, strategy, n_drops=2, keep="control"):
    active_wires = list(range(n_qubits))
    active_dims = []

    for _ in range(qnn_layers):
        active_dims.append(len(active_wires))

        if strategy == "partial":
            n_pairs = min(len(active_wires) // 2, n_drops)
        else:
            n_pairs = len(active_wires) // 2

        new_active = []
        for p in range(n_pairs):
            c = active_wires[2 * p]
            t = active_wires[2 * p + 1]
            new_active.append(c if keep == "control" else t)

        remaining = active_wires[2 * n_pairs:]
        new_active.extend(remaining)
        active_wires = new_active

    return active_dims

def _compute_final_active_wires(n_qubits, qnn_layers, strategy, n_drops=2, keep="control"): 
    active_wires=list(range(n_qubits))

    for _ in range(qnn_layers): 
        if strategy == "partial": 
            n_pairs = min(len(active_wires)//2, n_drops)
        else: 
            n_pairs = len(active_wires)//2
        new_active = []
        for p in range(n_pairs): 
            c = active_wires[2*p] 
            t = active_wires[2*p+1] 
            new_active.append(c if keep == "control" else t)
        remaining=active_wires[2*n_pairs:]
        new_active.extend(remaining)
        active_wires = new_active
    return active_wires

class ModPoolingBlock(object): 
    def __init__(self, keep:str="control", mod:str="c", strategy:str="standard", n_drops:int=2):
        self.keep = keep 
        self.mod = mod 
        self.strategy = strategy
        self.n_drops = n_drops
        if mod not in ['a', 'b', 'c']: 
            raise ValueError("Only support mod 'a', 'b', 'c'.")
    
    def apply_pair(self, control:int, target:int, theta:torch.Tensor): 
        if self.mod == "a": 
            if len(theta) != 2 : raise ValueError(f"Shape mismatch : mod-a use 2 theta found {len(theta)}")
            t0, t1 = theta[0], theta[1]
            qml.CRZ(t0, wires=[control, target])
            qml.PauliX(wires=control)
            qml.CRZ(t1, wires=[control, target])

        if self.mod == "b": 
            if len(theta) != 4 : raise ValueError(f"Shape mismatch : mod-a use 4 theta found {len(theta)}")
            t0, t1, t2, t3 = theta[0], theta[1], theta[2], theta[3] 
            qml.RY(t0, wires=control)
            qml.RY(t1, wires=target)
            qml.CNOT(wires=[control, target])
            qml.CRZ(t2, wires=[control, target])
            qml.PauliX(wires=control)
            qml.CRX(t3, wires=[control, target])

        if self.mod == 'c': 
            if len(theta) != 4 : raise ValueError(f"Shape mismatch : mod-c use 4 theta found {len(theta)}")
            t0, t1, t2, t3 = theta[0], theta[1], theta[2], theta[3] 
            qml.Hadamard(wires=control)
            qml.Hadamard(wires=target)
            qml.CZ(wires=[control, target])
            qml.RX(t0, wires=control)
            qml.RX(t1, wires=target)
            qml.CRZ(t2, wires=[control, target])
            qml.PauliX(wires=control)
            qml.CRX(t3, wires=[control, target])

    def __call__(self, active_wires: List[int], pool_weights: torch.Tensor): 
        new_active = []
        if self.strategy == "partial":
            n_pairs = self.n_drops
        else:
            n_pairs = len(active_wires) // 2
        n_pairs = min(len(active_wires)//2, n_pairs)
        for p in range(n_pairs): 
            c = active_wires[2*p]
            t = active_wires[2*p+1]
            self.apply_pair(control=c, target=t, theta=pool_weights[p])
            if self.keep=="control": 
                new_active.append(c) 
            elif self.keep=="target": 
                new_active.append(t)
        remaining = active_wires[2*n_pairs:]
        new_active.extend(remaining)
        return new_active       
