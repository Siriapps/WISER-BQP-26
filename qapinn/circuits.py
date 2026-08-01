"""Variational circuit ansatz factory and the differentiable :class:`QuantumLayer`.

The circuit follows the standard data re-uploading form

.. math::  U(x,\\theta) = W(\\theta_L)\\, S(x)\\, W(\\theta_{L-1}) \\cdots S(x)\\, W(\\theta_0)

with :math:`L` encoding blocks and :math:`L+1` variational blocks.

Frequency support
-----------------
Encoding block :math:`S(x)` applies :math:`R_P(\\lambda_j x_{k(j)})` on qubit
:math:`j`, whose generator is :math:`\\tfrac{1}{2}\\lambda_j P`.  Following
Schuld, Sweke & Meyer (2021), the model is a truncated Fourier series

.. math::  f(x) = \\sum_{\\omega \\in \\Omega} c_\\omega(\\theta) e^{i\\omega x}

whose *frequency support is fixed by the encoding alone* — the variational
parameters only move the coefficients :math:`c_\\omega`.  For feature ``k``,

.. math::  \\Omega_k = \\Big\\{ \\textstyle\\sum_{j \\in J_k} m_j \\lambda_j
           \\;:\\; m_j \\in \\{-L, \\dots, L\\} \\Big\\}

which :func:`frequency_set` computes exactly.  This is the single most important
object in the study: every design rule in the report is a statement about how to
choose :math:`\\Omega` for a given PDE.

The scale choice ``encoding`` controls :math:`\\lambda_j`:

=============  ==========================  ====================================
``encoding``   :math:`\\lambda_j`           resulting spectrum
=============  ==========================  ====================================
``angle``      1 (single encoding block)   ``{-n_k, ..., n_k}``, highly degenerate
``reupload``   1                           ``{-L n_k, ..., L n_k}``, degenerate
``linear``     ``1, 2, 3, ...``            integers up to ``L n_k (n_k+1)/2``
``exp``        ``1, 2, 4, 8, ...``         integers up to ``L (2^{n_k} - 1)``
=============  ==========================  ====================================

``exp`` buys a frequency range exponential in qubit count from a linear number of
parameters, which is the concrete sense in which the quantum layer is "expressive".
Whether that helps is exactly what the experiments test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn

from . import qsim

ENCODINGS = ("angle", "reupload", "linear", "exp")
ENTANGLERS = ("none", "ring", "all2all", "brickwork")
MEASUREMENTS = ("z0", "local_z", "zz", "global_z")


@dataclass
class CircuitConfig:
    """Everything that defines the quantum layer."""

    n_qubits: int = 4
    n_layers: int = 4
    input_dim: int = 1
    encoding: str = "reupload"
    entangler: str = "ring"
    measurement: str = "local_z"
    rot_axes: str = "yz"
    encode_axis: str = "y"
    entangling_gate: str = "cnot"

    def __post_init__(self) -> None:
        if self.encoding not in ENCODINGS:
            raise ValueError(f"encoding must be one of {ENCODINGS}, got {self.encoding!r}")
        if self.entangler not in ENTANGLERS:
            raise ValueError(f"entangler must be one of {ENTANGLERS}, got {self.entangler!r}")
        if self.entangling_gate not in ("cnot", "cz"):
            raise ValueError(f"entangling_gate must be 'cnot' or 'cz', got {self.entangling_gate!r}")
        if self.measurement not in MEASUREMENTS:
            raise ValueError(f"measurement must be one of {MEASUREMENTS}, got {self.measurement!r}")
        if self.n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        if self.input_dim > self.n_qubits:
            raise ValueError("need at least one qubit per input feature")

    # -- derived quantities -------------------------------------------------
    @property
    def n_encoding_blocks(self) -> int:
        """Number of times the data is re-uploaded (``angle`` uploads once)."""
        return 1 if self.encoding == "angle" else self.n_layers

    @property
    def n_variational_blocks(self) -> int:
        return self.n_layers + 1

    def wires_for_feature(self, k: int) -> list[int]:
        """Qubits that encode input feature ``k`` (round-robin assignment)."""
        return [j for j in range(self.n_qubits) if j % self.input_dim == k]

    def scales(self) -> np.ndarray:
        r"""Per-qubit encoding scales :math:`\lambda_j`."""
        lam = np.ones(self.n_qubits)
        for k in range(self.input_dim):
            for order, j in enumerate(self.wires_for_feature(k)):
                if self.encoding == "linear":
                    lam[j] = order + 1
                elif self.encoding == "exp":
                    lam[j] = 2**order
                else:
                    lam[j] = 1.0
        return lam

    def observables(self) -> list[tuple[int, ...]]:
        """Pauli-Z strings measured at the end of the circuit."""
        n = self.n_qubits
        if self.measurement == "z0":
            return [(0,)]
        if self.measurement == "local_z":
            return [(j,) for j in range(n)]
        if self.measurement == "zz":
            return [(j,) for j in range(n)] + list(combinations(range(n), 2))
        return [tuple(range(n))]  # global_z

    @property
    def n_outputs(self) -> int:
        return len(self.observables())

    @property
    def n_circuit_params(self) -> int:
        return self.n_variational_blocks * self.n_qubits * len(self.rot_axes)

    def entangling_pairs(self) -> list[tuple[int, int]]:
        """Static list of (control, target) pairs applied in each layer."""
        n = self.n_qubits
        if self.entangler == "none" or n < 2:
            return []
        if self.entangler == "ring":
            pairs = [(j, (j + 1) % n) for j in range(n)]
            return pairs[:-1] if n == 2 else pairs  # avoid duplicate pair on 2 qubits
        if self.entangler == "all2all":
            return list(combinations(range(n), 2))
        even = [(j, j + 1) for j in range(0, n - 1, 2)]
        odd = [(j, j + 1) for j in range(1, n - 1, 2)]
        return even + odd  # brickwork

    def summary(self) -> dict:
        return {
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "encoding": self.encoding,
            "entangler": self.entangler,
            "measurement": self.measurement,
            "n_outputs": self.n_outputs,
            "n_circuit_params": self.n_circuit_params,
            "max_frequency": float(max(frequency_set(self, 0))) if self.input_dim else 0.0,
            "n_frequencies": int(len(frequency_set(self, 0))),
        }


def frequency_set(cfg: CircuitConfig, feature: int = 0) -> np.ndarray:
    r"""Exact accessible frequency support :math:`\Omega_k` for one input feature.

    The Minkowski sum of the per-qubit generator eigenvalue gaps over all encoding
    blocks, i.e. :math:`\{\sum_j m_j \lambda_j : m_j \in \{-L..L\}\}`.  Returns the
    non-negative half (the spectrum is symmetric) in ascending order.

    All supported ``encoding`` modes give integer :math:`\lambda_j`, so the set is
    accumulated in a boolean occupancy array rather than by explicit enumeration —
    the latter is ``(2L+1)**n_k`` elements and blows up (13**6 = 4.8M for n=6, L=6)
    while the reachable set is only a few hundred integers.
    """
    lam = cfg.scales().astype(int)
    wires = cfg.wires_for_feature(feature)
    L = cfg.n_encoding_blocks
    max_f = int(L * sum(lam[j] for j in wires))
    if max_f == 0:
        return np.array([0.0])

    reach = np.zeros(2 * max_f + 1, dtype=bool)
    reach[max_f] = True  # index = frequency + max_f
    for j in wires:
        step = int(lam[j])
        acc = np.zeros_like(reach)
        for m in range(-L, L + 1):
            shift = m * step
            if shift == 0:
                acc |= reach
            elif shift > 0:
                acc[shift:] |= reach[:-shift]
            else:
                acc[:shift] |= reach[-shift:]
        reach = acc
    return np.flatnonzero(reach[max_f:]).astype(float)


class QuantumLayer(nn.Module):
    """A variational quantum circuit as a ``torch`` layer.

    ``forward`` maps ``(batch, input_dim)`` to ``(batch, n_outputs)`` where the
    outputs are expectation values in ``[-1, 1]``.  Fully differentiable to
    arbitrary order, which is what the PINN residual needs.
    """

    def __init__(self, cfg: CircuitConfig, seed: int | None = None):
        super().__init__()
        self.cfg = cfg
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        # Small init keeps the circuit near identity at step 0, which avoids
        # starting inside a plateau; the barren-plateau study varies this.
        shape = (cfg.n_variational_blocks, cfg.n_qubits, len(cfg.rot_axes))
        theta = torch.rand(shape, generator=g, dtype=torch.get_default_dtype())
        self.theta = nn.Parameter((theta * 2 - 1) * np.pi)

        self.register_buffer("lam", torch.tensor(cfg.scales(), dtype=torch.get_default_dtype()))
        signs = torch.stack(
            [qsim.pauli_z_sign(obs, cfg.n_qubits, dtype=torch.get_default_dtype())
             for obs in cfg.observables()]
        )
        self.register_buffer("obs_signs", signs.reshape(len(cfg.observables()), -1))
        self._pairs = cfg.entangling_pairs()

    # -- circuit pieces -----------------------------------------------------
    #
    # Gates are fused into one 2x2 matrix per qubit before touching the state.
    # The circuit is  W0 E S W1 E S ... W_L E  (re-uploading) so every encoding
    # block S is immediately followed by a variational block W, and the pair can
    # be collapsed into a single batched matrix.  This cuts the number of state
    # updates by ~3x, which matters because double-backward replays all of them.

    def _var_mats(self, block: int, cdtype) -> list[torch.Tensor]:
        """Fused ``(2, 2)`` variational matrix per qubit for one block."""
        mats = []
        for j in range(self.cfg.n_qubits):
            m = None
            for a, axis in enumerate(self.cfg.rot_axes):
                g = qsim.rot_matrix(self.theta[block, j, a], "r" + axis, cdtype)
                m = g if m is None else g @ m  # later gates act last
            mats.append(m)
        return mats

    def _enc_mats(self, x: torch.Tensor, cdtype) -> list[torch.Tensor]:
        """Batched ``(B, 2, 2)`` encoding matrix per qubit."""
        axis = "r" + self.cfg.encode_axis
        return [
            qsim.rot_matrix(self.lam[j] * x[:, j % self.cfg.input_dim], axis, cdtype)
            for j in range(self.cfg.n_qubits)
        ]

    def _apply_mats(self, state, mats):
        for j, m in enumerate(mats):
            state = qsim.apply_1q(state, m, j, self.cfg.n_qubits)
        return state

    def _entangle(self, state):
        gate = qsim.cnot if self.cfg.entangling_gate == "cnot" else qsim.cz
        for c, t in self._pairs:
            state = gate(state, c, t, self.cfg.n_qubits)
        return state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        batch = x.shape[0]
        state = qsim.zero_state(batch, self.cfg.n_qubits, dtype=x.dtype, device=x.device)
        cd = state.dtype
        enc = self._enc_mats(x, cd)

        if self.cfg.encoding == "angle":
            # Single upload at the front, then the full variational stack, so that
            # depth is compared at matched parameter count against re-uploading.
            fused = [self._var_mats(0, cd)[j] @ enc[j] for j in range(self.cfg.n_qubits)]
            state = self._apply_mats(state, fused)
            state = self._entangle(state)
            for block in range(1, self.cfg.n_variational_blocks):
                state = self._apply_mats(state, self._var_mats(block, cd))
                state = self._entangle(state)
        else:
            state = self._apply_mats(state, self._var_mats(0, cd))
            state = self._entangle(state)
            for block in range(1, self.cfg.n_layers + 1):
                var = self._var_mats(block, cd)
                state = self._apply_mats(state, [var[j] @ enc[j] for j in range(self.cfg.n_qubits)])
                state = self._entangle(state)

        return qsim.probabilities(state) @ self.obs_signs.T

    def extra_repr(self) -> str:
        c = self.cfg
        return (f"n_qubits={c.n_qubits}, n_layers={c.n_layers}, encoding={c.encoding}, "
                f"entangler={c.entangler}, measurement={c.measurement}")
