"""Exact, batched, fully-differentiable statevector simulator in pure PyTorch.

Why this exists
---------------
A PINN loss needs *second* derivatives of the model output with respect to its
inputs (e.g. ``u_xx``), and those are then differentiated again with respect to
the circuit parameters.  The whole ablation grid has to fit in a CPU budget, so
the inner loop is written to minimise both op count and memory traffic.

Two decisions matter for speed, and both are visible in the API:

1. **The state stays flat**, shape ``(batch, 2**n)``.  Every gate reshapes it to
   expose the target axis, which is a *view* on a contiguous tensor rather than a
   permutation copy.  An earlier version carried the state as ``(batch, 2, ..., 2)``
   and used ``movedim``; that copied the full state twice per gate and was ~3x
   slower end to end.
2. **Adjacent single-qubit rotations are fused by the caller** (see
   :mod:`qapinn.circuits`) into one 2x2 matrix before being applied here, so the
   number of autograd nodes — which double-backward triples — stays small.

Conventions
-----------
* Wire 0 is the **most significant** qubit, matching PennyLane's state ordering.
  (Qiskit is little-endian; :mod:`tests.test_qsim_vs_qiskit` reverses accordingly.)
* Rotation gates use the standard :math:`R_P(\\theta) = \\exp(-i\\theta P/2)`.
* Rotation angles may be scalars or per-sample tensors of shape ``(batch,)``,
  which is what makes data encoding batched over collocation points.

Correctness is not asserted here, it is tested: ``tests/test_qsim_vs_pennylane.py``
checks every ansatz used in the report against ``default.qubit`` to ``atol=1e-10``.
"""

from __future__ import annotations

import torch

__all__ = [
    "zero_state",
    "apply_1q",
    "rot_matrix",
    "rx",
    "ry",
    "rz",
    "cnot",
    "cz",
    "pauli_z_sign",
    "expval_z_string",
    "probabilities",
]


def _cdtype(dtype: torch.dtype) -> torch.dtype:
    """Complex dtype matching a real dtype."""
    return torch.complex128 if dtype == torch.float64 else torch.complex64


def zero_state(batch: int, n_qubits: int, dtype=torch.float64, device=None) -> torch.Tensor:
    r"""Return :math:`|0\rangle^{\otimes n}` broadcast over a batch, shape ``(batch, 2**n)``."""
    state = torch.zeros((batch, 2**n_qubits), dtype=_cdtype(dtype), device=device)
    state[:, 0] = 1.0
    return state


def apply_1q(state: torch.Tensor, mat: torch.Tensor, wire: int, n_qubits: int) -> torch.Tensor:
    """Apply a single-qubit matrix to ``wire``.

    ``mat`` is ``(2, 2)`` for a fixed gate or ``(batch, 2, 2)`` for a gate whose
    angle varies per sample (data encoding).  Both reshapes are views.
    """
    batch = state.shape[0]
    left, right = 2**wire, 2 ** (n_qubits - wire - 1)
    s = state.reshape(batch, left, 2, right)
    if mat.dim() == 2:
        out = torch.einsum("ij,bljr->blir", mat, s)
    else:
        out = torch.einsum("bij,bljr->blir", mat, s)
    return out.reshape(batch, -1)


def rot_matrix(theta: torch.Tensor, kind: str, cdtype: torch.dtype) -> torch.Tensor:
    """Build a (possibly batched) rotation matrix ``exp(-i theta P / 2)``.

    Exposed because :mod:`qapinn.circuits` fuses several of these into one matrix
    before touching the state.
    """
    half = theta / 2
    c, s = torch.cos(half), torch.sin(half)
    if kind == "rx":
        row0 = torch.stack([c.to(cdtype), -1j * s.to(cdtype)], dim=-1)
        row1 = torch.stack([-1j * s.to(cdtype), c.to(cdtype)], dim=-1)
    elif kind == "ry":
        row0 = torch.stack([c.to(cdtype), -s.to(cdtype)], dim=-1)
        row1 = torch.stack([s.to(cdtype), c.to(cdtype)], dim=-1)
    elif kind == "rz":
        e_m = torch.exp(-1j * half.to(cdtype))
        e_p = torch.exp(1j * half.to(cdtype))
        zero = torch.zeros_like(e_m)
        row0 = torch.stack([e_m, zero], dim=-1)
        row1 = torch.stack([zero, e_p], dim=-1)
    else:  # pragma: no cover - guarded by callers
        raise ValueError(f"unknown rotation {kind!r}")
    return torch.stack([row0, row1], dim=-2)


def _rot(state, theta, wire, n_qubits, kind):
    cd = state.dtype
    rd = torch.float64 if cd == torch.complex128 else torch.float32
    if not torch.is_tensor(theta):
        theta = torch.tensor(theta, dtype=rd, device=state.device)
    theta = theta.to(rd)
    if theta.dim() > 1:
        theta = theta.reshape(-1)
    return apply_1q(state, rot_matrix(theta, kind, cd), wire, n_qubits)


def rx(state, theta, wire, n_qubits):
    """Apply :math:`R_X(\\theta)` to ``wire``."""
    return _rot(state, theta, wire, n_qubits, "rx")


def ry(state, theta, wire, n_qubits):
    """Apply :math:`R_Y(\\theta)` to ``wire``."""
    return _rot(state, theta, wire, n_qubits, "ry")


def rz(state, theta, wire, n_qubits):
    """Apply :math:`R_Z(\\theta)` to ``wire``."""
    return _rot(state, theta, wire, n_qubits, "rz")


def _split_two_wires(state, w1: int, w2: int, n_qubits: int):
    """Reshape (a view) exposing both wires as separate size-2 axes.

    Returns ``(s, axis_of_w1, axis_of_w2)`` for ``s`` of shape
    ``(batch, d1, 2, d2, 2, d3)`` where the two size-2 axes are 2 and 4.
    """
    a, b = (w1, w2) if w1 < w2 else (w2, w1)
    batch = state.shape[0]
    d1, d2, d3 = 2**a, 2 ** (b - a - 1), 2 ** (n_qubits - b - 1)
    s = state.reshape(batch, d1, 2, d2, 2, d3)
    return (s, 2, 4) if w1 < w2 else (s, 4, 2)


def cnot(state: torch.Tensor, control: int, target: int, n_qubits: int) -> torch.Tensor:
    """Apply CNOT.  Control=1 flips the target, i.e. reverses the target axis."""
    if control == target:
        raise ValueError("control and target must differ")
    batch = state.shape[0]
    s, c_ax, t_ax = _split_two_wires(state, control, target, n_qubits)
    s0 = s.select(c_ax, 0)
    s1 = s.select(c_ax, 1).flip(t_ax - 1 if t_ax > c_ax else t_ax)
    return torch.stack([s0, s1], dim=c_ax).reshape(batch, -1)


def cz(state: torch.Tensor, control: int, target: int, n_qubits: int) -> torch.Tensor:
    """Apply CZ: a -1 phase on the ``|11>`` component.

    CZ is diagonal, so this is a single elementwise multiply with no restacking.
    """
    if control == target:
        raise ValueError("control and target must differ")
    batch = state.shape[0]
    s, c_ax, t_ax = _split_two_wires(state, control, target, n_qubits)
    shape = [1] * s.dim()
    shape[c_ax] = shape[t_ax] = 2
    phase = torch.ones((2, 2), dtype=state.dtype, device=state.device)
    phase[1, 1] = -1.0
    return (s * phase.reshape(shape)).reshape(batch, -1)


def pauli_z_sign(wires, n_qubits: int, dtype=torch.float64, device=None) -> torch.Tensor:
    r"""Diagonal of :math:`\bigotimes_{w \in \text{wires}} Z_w`, shaped ``(2,)*n``.

    An empty ``wires`` gives the identity (all ones), so a Z-string observable and
    the trivial observable share one code path.
    """
    sign = torch.ones((2,) * n_qubits, dtype=dtype, device=device)
    for w in wires:
        shape = [1] * n_qubits
        shape[w] = 2
        z = torch.tensor([1.0, -1.0], dtype=dtype, device=device).reshape(shape)
        sign = sign * z
    return sign


def probabilities(state: torch.Tensor) -> torch.Tensor:
    """Measurement probabilities, shape ``(batch, 2**n)``."""
    return state.real**2 + state.imag**2


def expval_z_string(state: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    r"""Expectation :math:`\langle \psi | \bigotimes Z | \psi \rangle`, shape ``(batch,)``.

    Every observable used here is diagonal in the computational basis, so this is
    a weighted sum of probabilities and needs no matrix multiplication.
    """
    return probabilities(state) @ sign.reshape(-1)
