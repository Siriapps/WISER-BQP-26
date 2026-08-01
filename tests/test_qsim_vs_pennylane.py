"""The correctness gate for the custom simulator.

Every ansatz used anywhere in the report is re-implemented independently in
PennyLane and compared to :class:`qapinn.circuits.QuantumLayer` at ``atol=1e-10``.
If these tests fail, none of the experimental results are trustworthy.
"""

from __future__ import annotations

import functools
import itertools

import numpy as np
import pennylane as qml
import pytest
import torch

from qapinn.circuits import CircuitConfig, QuantumLayer, frequency_set

ATOL = 1e-10


def _z_string(wires):
    return functools.reduce(lambda a, b: a @ b, [qml.PauliZ(w) for w in wires])


def pennylane_reference(cfg: CircuitConfig, theta: np.ndarray):
    """Independent PennyLane implementation of the same circuit."""
    dev = qml.device("default.qubit", wires=cfg.n_qubits)
    lam = cfg.scales()
    pairs = cfg.entangling_pairs()
    rot = {"x": qml.RX, "y": qml.RY, "z": qml.RZ}
    ent = qml.CNOT if cfg.entangling_gate == "cnot" else qml.CZ

    def variational(block):
        for j in range(cfg.n_qubits):
            for a, axis in enumerate(cfg.rot_axes):
                rot[axis](theta[block, j, a], wires=j)

    def entangle():
        for c, t in pairs:
            ent(wires=[c, t])

    def encode(x):
        for j in range(cfg.n_qubits):
            rot[cfg.encode_axis](lam[j] * x[j % cfg.input_dim], wires=j)

    @qml.qnode(dev)
    def circuit(x):
        if cfg.encoding == "angle":
            encode(x)
            for block in range(cfg.n_variational_blocks):
                variational(block)
                entangle()
        else:
            for block in range(cfg.n_layers):
                variational(block)
                entangle()
                encode(x)
            variational(cfg.n_layers)
            entangle()
        return [qml.expval(_z_string(obs)) for obs in cfg.observables()]

    return circuit


def _compare(cfg: CircuitConfig, n_samples: int = 6, seed: int = 0):
    torch.manual_seed(seed)
    layer = QuantumLayer(cfg, seed=seed)
    theta = layer.theta.detach().numpy()
    circuit = pennylane_reference(cfg, theta)

    rng = np.random.default_rng(seed)
    x = rng.uniform(-np.pi, np.pi, size=(n_samples, cfg.input_dim))

    ours = layer(torch.tensor(x)).detach().numpy()
    ref = np.array([np.asarray(circuit(xi), dtype=float) for xi in x])
    assert ours.shape == ref.shape, f"shape mismatch {ours.shape} vs {ref.shape}"
    np.testing.assert_allclose(ours, ref, atol=ATOL, rtol=0)


@pytest.mark.parametrize("encoding", ["angle", "reupload", "linear", "exp"])
def test_encodings(encoding):
    _compare(CircuitConfig(n_qubits=4, n_layers=3, encoding=encoding))


@pytest.mark.parametrize("entangler", ["none", "ring", "all2all", "brickwork"])
@pytest.mark.parametrize("gate", ["cnot", "cz"])
def test_entanglers(entangler, gate):
    _compare(CircuitConfig(n_qubits=4, n_layers=2, entangler=entangler, entangling_gate=gate))


@pytest.mark.parametrize("measurement", ["z0", "local_z", "zz", "global_z"])
def test_measurements(measurement):
    _compare(CircuitConfig(n_qubits=3, n_layers=2, measurement=measurement))


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4, 5, 6])
def test_qubit_counts(n_qubits):
    _compare(CircuitConfig(n_qubits=n_qubits, n_layers=2))


@pytest.mark.parametrize("n_layers", [1, 2, 4, 6])
def test_depths(n_layers):
    _compare(CircuitConfig(n_qubits=3, n_layers=n_layers))


@pytest.mark.parametrize("input_dim", [1, 2, 3])
def test_multi_input(input_dim):
    _compare(CircuitConfig(n_qubits=4, n_layers=2, input_dim=input_dim, encoding="exp"))


@pytest.mark.parametrize("axes", ["y", "yz", "xyz"])
def test_rotation_axes(axes):
    _compare(CircuitConfig(n_qubits=3, n_layers=2, rot_axes=axes))


@pytest.mark.parametrize("encode_axis", ["x", "y", "z"])
def test_encode_axis(encode_axis):
    # RZ encoding on |0> alone is a global phase, so pair it with Y rotations.
    _compare(CircuitConfig(n_qubits=3, n_layers=2, encode_axis=encode_axis, rot_axes="yz"))


def test_batched_matches_single():
    """Batched evaluation must equal looping one sample at a time."""
    cfg = CircuitConfig(n_qubits=4, n_layers=3, encoding="exp")
    layer = QuantumLayer(cfg, seed=1)
    x = torch.linspace(-3, 3, 17).unsqueeze(-1)
    batched = layer(x)
    single = torch.cat([layer(xi.reshape(1, 1)) for xi in x])
    torch.testing.assert_close(batched, single, atol=ATOL, rtol=0)


def test_output_is_bounded():
    """Pauli-Z string expectations must lie in [-1, 1]."""
    cfg = CircuitConfig(n_qubits=4, n_layers=4, measurement="zz")
    layer = QuantumLayer(cfg, seed=2)
    out = layer(torch.rand(64, 1) * 10 - 5)
    assert out.min() >= -1 - 1e-12 and out.max() <= 1 + 1e-12


def test_second_derivative_flows():
    """The PINN use-case: d2/dx2 of the circuit output must be finite and non-zero."""
    cfg = CircuitConfig(n_qubits=3, n_layers=3)
    layer = QuantumLayer(cfg, seed=3)
    x = torch.linspace(-1, 1, 8).reshape(-1, 1).requires_grad_(True)
    y = layer(x)[:, :1].sum()
    (dy,) = torch.autograd.grad(y, x, create_graph=True)
    (d2y,) = torch.autograd.grad(dy.sum(), x, create_graph=True)
    assert torch.isfinite(d2y).all()
    assert d2y.abs().max() > 1e-8
    # and it must still be connected to the circuit parameters
    (dtheta,) = torch.autograd.grad(d2y.sum(), layer.theta)
    assert torch.isfinite(dtheta).all() and dtheta.abs().max() > 1e-8


@pytest.mark.parametrize(
    "cfg",
    [
        CircuitConfig(n_qubits=3, n_layers=2, encoding="reupload"),
        CircuitConfig(n_qubits=3, n_layers=2, encoding="linear"),
        CircuitConfig(n_qubits=4, n_layers=1, encoding="exp"),
        CircuitConfig(n_qubits=2, n_layers=3, encoding="exp"),
    ],
)
def test_empirical_spectrum_is_inside_theoretical_support(cfg):
    """Core theory check: the learned function's FFT lives on the predicted grid.

    The circuit output is 2*pi-periodic in x, so sampling it on a uniform grid and
    taking an FFT recovers exactly the Fourier coefficients c_omega.  Every bin
    with non-negligible mass must be a member of the predicted frequency set.
    """
    layer = QuantumLayer(cfg, seed=7)
    omega = set(frequency_set(cfg, 0).astype(int).tolist())
    n_grid = 512
    x = torch.linspace(0, 2 * np.pi, n_grid + 1)[:-1].reshape(-1, 1)
    y = layer(x)[:, 0].detach().numpy()
    coeffs = np.abs(np.fft.rfft(y)) / n_grid
    significant = np.flatnonzero(coeffs > 1e-9)
    assert len(significant) > 0, "circuit output is constant"
    outside = [int(k) for k in significant if int(k) not in omega]
    assert not outside, f"frequencies {outside} outside predicted support max={max(omega)}"
