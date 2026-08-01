"""Third-party cross-check against Qiskit.

PennyLane and our simulator could in principle share a convention error, so one
independent implementation in a different framework is checked as well.

Endianness: Qiskit is little-endian (qubit 0 is the least significant bit) while
our simulator and PennyLane put wire 0 in the most significant position.  Mapping
wire ``w`` to Qiskit qubit ``n-1-w`` reconciles the two, and under that map a
Pauli label position ``w`` corresponds to our wire ``w`` directly.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from qapinn.circuits import CircuitConfig, QuantumLayer

ATOL = 1e-10


def qiskit_reference(cfg: CircuitConfig, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
    n = cfg.n_qubits
    lam = cfg.scales()
    qc = QuantumCircuit(n)
    rot = {"x": qc.rx, "y": qc.ry, "z": qc.rz}
    q = lambda w: n - 1 - w  # noqa: E731  wire -> qiskit qubit

    def variational(block):
        for j in range(n):
            for a, axis in enumerate(cfg.rot_axes):
                rot[axis](float(theta[block, j, a]), q(j))

    def entangle():
        for c, t in cfg.entangling_pairs():
            (qc.cx if cfg.entangling_gate == "cnot" else qc.cz)(q(c), q(t))

    def encode():
        for j in range(n):
            rot[cfg.encode_axis](float(lam[j] * x[j % cfg.input_dim]), q(j))

    if cfg.encoding == "angle":
        encode()
        for block in range(cfg.n_variational_blocks):
            variational(block)
            entangle()
    else:
        for block in range(cfg.n_layers):
            variational(block)
            entangle()
            encode()
        variational(cfg.n_layers)
        entangle()

    state = Statevector.from_instruction(qc)
    out = []
    for obs in cfg.observables():
        label = "".join("Z" if w in obs else "I" for w in range(n))
        out.append(np.real(state.expectation_value(SparsePauliOp(label))))
    return np.array(out)


@pytest.mark.parametrize(
    "cfg",
    [
        CircuitConfig(n_qubits=4, n_layers=3, encoding="reupload", entangler="ring"),
        CircuitConfig(n_qubits=3, n_layers=2, encoding="exp", entangler="all2all",
                      entangling_gate="cz", measurement="zz"),
        CircuitConfig(n_qubits=4, n_layers=2, encoding="angle", entangler="brickwork",
                      measurement="global_z", rot_axes="xyz"),
        CircuitConfig(n_qubits=4, n_layers=2, input_dim=2, encoding="linear"),
    ],
)
def test_matches_qiskit(cfg):
    layer = QuantumLayer(cfg, seed=11)
    theta = layer.theta.detach().numpy()
    rng = np.random.default_rng(5)
    for _ in range(3):
        x = rng.uniform(-np.pi, np.pi, size=cfg.input_dim)
        ours = layer(torch.tensor(x).reshape(1, -1)).detach().numpy()[0]
        ref = qiskit_reference(cfg, theta, x)
        np.testing.assert_allclose(ours, ref, atol=ATOL, rtol=0)
