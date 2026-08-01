r"""1D heat equation with a *prescribed* spectrum.

.. math::  u_t = \alpha u_{xx},\quad x \in [0,1],\ t \in [0,1]

with :math:`u(0,x) = \sum_k a_k \sin(k\pi x)` and homogeneous Dirichlet ends.
The exact solution is the separable series

.. math::  u(t,x) = \sum_k a_k e^{-\alpha k^2 \pi^2 t} \sin(k\pi x).

Why this problem is first in the suite
-------------------------------------
The mode set ``modes`` is an *input*, so the target's Fourier support is known
exactly and can be dialled.  That turns the frequency-matching design rule from
an anecdote into a controlled experiment: we can place target frequencies inside
or outside the circuit's accessible support :math:`\Omega` on purpose.

It is also the case where a *wide* :math:`\Omega` should actively hurt.  Diffusion
damps mode :math:`k` like :math:`e^{-\alpha k^2\pi^2 t}`, so the solution is smooth,
while the residual :math:`u_t - \alpha u_{xx}` multiplies mode :math:`k` by
:math:`\alpha k^2\pi^2`.  Any spurious high-frequency content the circuit can
express is amplified quadratically in the loss.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import PDEProblem, grad


class Heat1D(PDEProblem):
    name = "heat1d"
    input_dim = 2  # (t, x)
    output_dim = 1
    n_equations = 1
    field_names = ("u",)
    axis_names = ("t", "x")

    def __init__(self, alpha: float = 0.1, modes=(1, 4), amps=(1.0, 0.5)):
        if len(modes) != len(amps):
            raise ValueError("modes and amps must have the same length")
        self.alpha = float(alpha)
        self.modes = np.asarray(modes, dtype=float)
        self.amps = np.asarray(amps, dtype=float)
        self.bounds = np.array([[0.0, 1.0], [0.0, 1.0]])  # t, x

    def residual(self, model, x: torch.Tensor) -> torch.Tensor:
        x = x.requires_grad_(True)
        u = model(x)
        du = grad(u, x)
        u_t, u_x = du[:, 0:1], du[:, 1:2]
        u_xx = grad(u_x, x)[:, 1:2]
        return u_t - self.alpha * u_xx

    def constraints(self, n: int, rng):
        ic = self._edge_points(0, 0, n, rng)  # t = 0
        left = self._edge_points(1, 0, n // 2, rng)  # x = 0
        right = self._edge_points(1, 1, n // 2, rng)  # x = 1
        zeros = lambda p: torch.zeros((p.shape[0], 1), dtype=p.dtype)  # noqa: E731
        return {
            "ic": (ic, self.exact(ic)),
            "bc_left": (left, zeros(left)),
            "bc_right": (right, zeros(right)),
        }

    def exact(self, x: torch.Tensor) -> torch.Tensor:
        t, xx = x[:, 0:1], x[:, 1:2]
        out = torch.zeros_like(t)
        for k, a in zip(self.modes, self.amps):
            decay = torch.exp(-self.alpha * (k * np.pi) ** 2 * t)
            out = out + a * decay * torch.sin(k * np.pi * xx)
        return out

    def target_frequencies(self) -> dict[str, list[float]]:
        # Domain [0,1] maps to [0,pi], so sin(k*pi*x) -> sin(k*s): frequency k.
        # In t the solution is a sum of decaying exponentials, which is not
        # band-limited; only the spatial spectrum is stated here.
        return {"x": [float(k) for k in self.modes]}

    def summary(self) -> dict:
        d = super().summary()
        d.update(alpha=self.alpha, modes=self.modes.tolist(), amps=self.amps.tolist())
        return d
