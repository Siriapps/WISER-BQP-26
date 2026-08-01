r"""2D Helmholtz equation -- the spectral-bias benchmark.

.. math::  u_{xx} + u_{yy} + k^2 u = q(x,y),\quad (x,y) \in [-1,1]^2

with the manufactured solution :math:`u = \sin(a_1\pi x)\sin(a_2\pi y)` and
homogeneous Dirichlet boundaries, so

.. math::  q = \big(k^2 - (a_1\pi)^2 - (a_2\pi)^2\big)\sin(a_1\pi x)\sin(a_2\pi y).

Why this problem is in the suite
--------------------------------
:math:`(a_1, a_2)` directly set the target frequency, and classical PINNs are
known to converge on this problem at a rate that degrades sharply as the
frequency rises (spectral bias / F-principle).  Sweeping :math:`a` therefore
traces out a *crossover*: the theory predicts the quantum layer helps once the
target frequency exceeds what a tanh MLP resolves easily, provided that frequency
is inside the circuit's support :math:`\Omega`.  Predicting where a crossover
happens is a stronger claim than reporting that one exists.

Under the ``[-1,1] -> [0,pi]`` coordinate map, :math:`\sin(a\pi x)` becomes a
frequency-:math:`2a` mode, so integer ``a`` gives an even integer target frequency.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import PDEProblem, grad


class Helmholtz2D(PDEProblem):
    name = "helmholtz2d"
    input_dim = 2  # (x, y)
    output_dim = 1
    n_equations = 1
    field_names = ("u",)
    axis_names = ("x", "y")

    def __init__(self, a1: float = 1.0, a2: float = 4.0, k: float = 1.0):
        self.a1, self.a2, self.k = float(a1), float(a2), float(k)
        self.bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]])

    def source(self, x: torch.Tensor) -> torch.Tensor:
        xx, yy = x[:, 0:1], x[:, 1:2]
        u = torch.sin(self.a1 * np.pi * xx) * torch.sin(self.a2 * np.pi * yy)
        return (self.k**2 - (self.a1 * np.pi) ** 2 - (self.a2 * np.pi) ** 2) * u

    def residual(self, model, x: torch.Tensor) -> torch.Tensor:
        x = x.requires_grad_(True)
        u = model(x)
        du = grad(u, x)
        u_xx = grad(du[:, 0:1], x)[:, 0:1]
        u_yy = grad(du[:, 1:2], x)[:, 1:2]
        return u_xx + u_yy + self.k**2 * u - self.source(x)

    def constraints(self, n: int, rng):
        per_edge = max(1, n // 4)
        out = {}
        for dim, axis in enumerate("xy"):
            for side, tag in enumerate(("lo", "hi")):
                p = self._edge_points(dim, side, per_edge, rng)
                out[f"bc_{axis}{tag}"] = (p, torch.zeros((p.shape[0], 1), dtype=p.dtype))
        return out

    def exact(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.a1 * np.pi * x[:, 0:1]) * torch.sin(self.a2 * np.pi * x[:, 1:2])

    def target_frequencies(self) -> dict[str, list[float]]:
        # [-1,1] -> [0,pi] halves the argument scale: sin(a*pi*x) -> freq 2a.
        return {"x": [2.0 * self.a1], "y": [2.0 * self.a2]}

    def summary(self) -> dict:
        d = super().summary()
        d.update(a1=self.a1, a2=self.a2, k=self.k)
        return d
