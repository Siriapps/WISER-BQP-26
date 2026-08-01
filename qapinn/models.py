"""PINN and QAPINN architectures.

Baselines
---------
Three classical controls, because a single baseline is how a comparison gets
rigged without anyone noticing:

``PINN``
    Standard tanh MLP.
``PINN`` (parameter-matched)
    Same class, width chosen so the trainable-parameter count matches the QAPINN.
``FourierPINN``
    Random/​deterministic Fourier features followed by an MLP.  This is the control
    that isolates the interesting question.  A data re-uploading circuit *is* a
    truncated Fourier series, so if a QAPINN beats a plain MLP but only ties a
    Fourier-feature MLP given the same frequency set, then the gain came from the
    basis and not from anything quantum.  Most reported QAPINN advantages omit
    this comparison.

Placements
----------
Where the circuit sits changes what its fixed frequency support acts *on*:

``q_first``
    ``x -> VQC -> MLP``.  The circuit sees raw (rescaled) coordinates, so its
    support Omega is a statement about the solution's own spectrum.
``q_linear``
    ``x -> VQC -> Linear``.  The *strict* form: a linear read-out of the measured
    observables keeps the composite model exactly a trigonometric polynomial
    supported on Omega.  A nonlinear head does not -- products of components at
    frequencies in Omega generate sums and differences, so an MLP head can reach
    frequencies the circuit alone cannot represent.  Testing the frequency-support
    prediction therefore requires this placement; using ``q_first`` would silently
    let the classical head escape the very restriction under test.
``q_head``
    ``x -> MLP -> VQC -> Linear``.  The circuit sees *learned* features, so the
    network can warp coordinates before the fixed basis is applied.
``q_middle``
    ``x -> MLP -> VQC -> MLP``.

Coordinate maps are fixed, not trainable, so the frequency bookkeeping stays exact:
each input dimension is mapped affinely from its physical box onto ``[0, pi]``
before the circuit, and onto ``[-1, 1]`` before a classical MLP.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from .circuits import CircuitConfig, QuantumLayer, frequency_set

PLACEMENTS = ("q_first", "q_linear", "q_head", "q_middle")


class DomainScaler(nn.Module):
    """Fixed affine map from the physical box onto ``[lo, hi]`` per dimension."""

    def __init__(self, bounds: np.ndarray, out_range: tuple[float, float] = (0.0, np.pi)):
        super().__init__()
        b = np.asarray(bounds, dtype=float)
        self.register_buffer("lo", torch.tensor(b[:, 0], dtype=torch.get_default_dtype()))
        self.register_buffer("span", torch.tensor(b[:, 1] - b[:, 0], dtype=torch.get_default_dtype()))
        self.out_lo, self.out_span = out_range[0], out_range[1] - out_range[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_lo + self.out_span * (x - self.lo) / self.span


def mlp(sizes: list[int], activation=nn.Tanh) -> nn.Sequential:
    """Plain fully-connected stack with Glorot init (standard for PINNs)."""
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.xavier_normal_(lin.weight)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class PINN(nn.Module):
    """Classical physics-informed neural network."""

    kind = "pinn"

    def __init__(self, bounds, input_dim: int, output_dim: int, width: int = 32, depth: int = 4):
        super().__init__()
        self.scaler = DomainScaler(bounds, (-1.0, 1.0))
        self.net = mlp([input_dim] + [width] * depth + [output_dim])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.scaler(x))


class FourierPINN(nn.Module):
    """Classical control: fixed Fourier features, then an MLP.

    ``freqs`` should normally be the *same* frequency set the quantum layer can
    access, so the two models differ only in how they combine those modes.
    """

    kind = "fourier_pinn"

    def __init__(self, bounds, input_dim: int, output_dim: int, freqs,
                 width: int = 32, depth: int = 3):
        super().__init__()
        self.scaler = DomainScaler(bounds, (0.0, np.pi))
        f = torch.tensor(np.asarray(freqs, dtype=float), dtype=torch.get_default_dtype())
        self.register_buffer("freqs", f)
        n_feat = input_dim * 2 * len(f)
        self.net = mlp([n_feat] + [width] * depth + [output_dim])

    def features(self, x: torch.Tensor) -> torch.Tensor:
        s = self.scaler(x).unsqueeze(-1) * self.freqs  # (B, d, F)
        return torch.cat([torch.sin(s), torch.cos(s)], dim=-1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.features(x))


class QAPINN(nn.Module):
    """Hybrid quantum-classical PINN."""

    kind = "qapinn"

    def __init__(self, bounds, input_dim: int, output_dim: int, circuit: CircuitConfig,
                 placement: str = "q_first", width: int = 32, depth: int = 2,
                 seed: int | None = None):
        super().__init__()
        if placement not in PLACEMENTS:
            raise ValueError(f"placement must be one of {PLACEMENTS}, got {placement!r}")
        self.placement = placement
        self.circuit_cfg = circuit

        if placement in ("q_first", "q_linear"):
            if circuit.input_dim != input_dim:
                raise ValueError(
                    f"{placement} needs circuit.input_dim == {input_dim}, "
                    f"got {circuit.input_dim}"
                )
            self.scaler = DomainScaler(bounds, (0.0, np.pi))
            self.pre = None
            self.q = QuantumLayer(circuit, seed=seed)
            if placement == "q_linear":
                self.post = nn.Linear(circuit.n_outputs, output_dim)
                nn.init.xavier_normal_(self.post.weight)
                nn.init.zeros_(self.post.bias)
            else:
                self.post = mlp([circuit.n_outputs] + [width] * depth + [output_dim])
        else:
            self.scaler = DomainScaler(bounds, (-1.0, 1.0))
            self.pre = mlp([input_dim] + [width] * depth + [circuit.input_dim])
            self.q = QuantumLayer(circuit, seed=seed)
            if placement == "q_head":
                self.post = nn.Linear(circuit.n_outputs, output_dim)
                nn.init.xavier_normal_(self.post.weight)
                nn.init.zeros_(self.post.bias)
            else:  # q_middle
                self.post = mlp([circuit.n_outputs] + [width] * depth + [output_dim])

    def quantum_features(self, x: torch.Tensor) -> torch.Tensor:
        """Circuit expectation values -- the per-qubit 'neuron activations'."""
        s = self.scaler(x)
        if self.pre is not None:
            # Bound learned features to a full rotation period so the circuit is
            # driven over its whole range without wrapping ambiguity.
            s = np.pi * torch.tanh(self.pre(s))
        return self.q(s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.post(self.quantum_features(x))


# -- construction from config ----------------------------------------------


def build_model(spec: dict, pde, seed: int | None = None) -> nn.Module:
    """Instantiate a model from a plain-dict spec (as loaded from YAML)."""
    kind = spec["kind"]
    common = dict(bounds=pde.bounds, input_dim=pde.input_dim, output_dim=pde.output_dim)

    if kind == "pinn":
        return PINN(**common, width=spec.get("width", 32), depth=spec.get("depth", 4))

    if kind == "fourier_pinn":
        freqs = spec.get("freqs")
        if freqs is None:
            cfg = CircuitConfig(**spec["circuit"], input_dim=pde.input_dim)
            freqs = frequency_set(cfg, 0)
            freqs = freqs[freqs > 0]
        return FourierPINN(**common, freqs=freqs,
                           width=spec.get("width", 32), depth=spec.get("depth", 3))

    if kind == "qapinn":
        circuit_spec = dict(spec["circuit"])
        placement = spec.get("placement", "q_first")
        circuit_spec.setdefault(
            "input_dim",
            pde.input_dim if placement in ("q_first", "q_linear")
            else circuit_spec.get("input_dim", 2),
        )
        cfg = CircuitConfig(**circuit_spec)
        return QAPINN(**common, circuit=cfg, placement=placement,
                      width=spec.get("width", 32), depth=spec.get("depth", 2), seed=seed)

    raise KeyError(f"unknown model kind {kind!r}")


def matched_width(target_params: int, input_dim: int, output_dim: int, depth: int) -> int:
    """Smallest MLP width whose parameter count reaches ``target_params``.

    Used to build the parameter-matched classical baseline, so that any QAPINN
    win cannot be explained by simply having more knobs.
    """
    def n_params(w: int) -> int:
        sizes = [input_dim] + [w] * depth + [output_dim]
        return sum(sizes[i] * sizes[i + 1] + sizes[i + 1] for i in range(len(sizes) - 1))

    w = 1
    while n_params(w) < target_params and w < 4096:
        w += 1
    return w
