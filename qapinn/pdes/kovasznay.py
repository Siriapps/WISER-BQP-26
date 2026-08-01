r"""Kovasznay flow -- steady 2D incompressible Navier--Stokes with an exact solution.

.. math::
   u u_x + v u_y = -p_x + \nu(u_{xx}+u_{yy}) \\
   u v_x + v v_y = -p_y + \nu(v_{xx}+v_{yy}) \\
   u_x + v_y = 0

Exact solution (Kovasznay 1948), with :math:`Re = 1/\nu` and
:math:`\lambda = \tfrac{Re}{2} - \sqrt{\tfrac{Re^2}{4} + 4\pi^2}`:

.. math::
   u = 1 - e^{\lambda x}\cos 2\pi y,\quad
   v = \tfrac{\lambda}{2\pi} e^{\lambda x}\sin 2\pi y,\quad
   p = \tfrac{1}{2}\left(1 - e^{2\lambda x}\right).

Why this problem is in the suite
--------------------------------
It is genuine CFD -- coupled velocity/pressure, nonlinear convection, and a
divergence-free constraint -- but it has a closed-form solution, so relative
:math:`L^2` error is exact and the run costs a fraction of a lid-driven cavity.
It is also the only problem here with *three coupled outputs*, which is what makes
the measurement-operator question concrete: the circuit must supply features rich
enough for all of ``(u, v, p)`` simultaneously.

The pressure is determined only up to an additive constant, so ``p`` is declared a
gauge field and the metric code removes the mean offset before comparing.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import PDEProblem, grad


class Kovasznay2D(PDEProblem):
    name = "kovasznay"
    input_dim = 2  # (x, y)
    output_dim = 3  # (u, v, p)
    n_equations = 3
    field_names = ("u", "v", "p")
    axis_names = ("x", "y")
    gauge_fields = ("p",)

    def __init__(self, re: float = 40.0):
        self.re = float(re)
        self.nu = 1.0 / self.re
        self.lam = self.re / 2 - np.sqrt(self.re**2 / 4 + 4 * np.pi**2)
        self.bounds = np.array([[-0.5, 1.0], [-0.5, 1.5]])

    def residual(self, model, x: torch.Tensor) -> torch.Tensor:
        x = x.requires_grad_(True)
        out = model(x)
        u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]

        du, dv, dp = grad(u, x), grad(v, x), grad(p, x)
        u_x, u_y = du[:, 0:1], du[:, 1:2]
        v_x, v_y = dv[:, 0:1], dv[:, 1:2]
        p_x, p_y = dp[:, 0:1], dp[:, 1:2]
        u_xx = grad(u_x, x)[:, 0:1]
        u_yy = grad(u_y, x)[:, 1:2]
        v_xx = grad(v_x, x)[:, 0:1]
        v_yy = grad(v_y, x)[:, 1:2]

        mom_x = u * u_x + v * u_y + p_x - self.nu * (u_xx + u_yy)
        mom_y = u * v_x + v * v_y + p_y - self.nu * (v_xx + v_yy)
        cont = u_x + v_y
        return torch.cat([mom_x, mom_y, cont], dim=1)

    def constraints(self, n: int, rng):
        per_edge = max(1, n // 4)
        out = {}
        for dim, axis in enumerate("xy"):
            for side, tag in enumerate(("lo", "hi")):
                p = self._edge_points(dim, side, per_edge, rng)
                out[f"bc_{axis}{tag}"] = (p, self.exact(p))
        return out

    def exact(self, x: torch.Tensor) -> torch.Tensor:
        xx, yy = x[:, 0:1], x[:, 1:2]
        e = torch.exp(self.lam * xx)
        u = 1 - e * torch.cos(2 * np.pi * yy)
        v = (self.lam / (2 * np.pi)) * e * torch.sin(2 * np.pi * yy)
        p = 0.5 * (1 - torch.exp(2 * self.lam * xx))
        return torch.cat([u, v, p], dim=1)

    def target_frequencies(self) -> dict[str, list[float]]:
        # y in [-0.5, 1.5] (width 2) maps to [0, pi], so cos(2*pi*y) -> freq 4.
        # x-dependence is a pure exponential: not band-limited, no finite support.
        return {"y": [4.0]}

    def summary(self) -> dict:
        d = super().summary()
        d.update(re=self.re, nu=self.nu, lam=float(self.lam))
        return d
