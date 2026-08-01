r"""1D viscous Burgers equation -- the standard PINN benchmark.

.. math::  u_t + u u_x = \nu u_{xx},\quad \nu = 0.01/\pi,\ x\in[-1,1],\ t\in[0,1]

with :math:`u(0,x) = -\sin(\pi x)` and :math:`u(t,\pm1)=0`.

Reference solution
------------------
Generated here rather than downloaded, via the exact Cole--Hopf transform
:math:`u = -2\nu\,\partial_x \log \phi`.  Because :math:`-\sin(\pi x)` is
2-periodic and odd about :math:`x=\pm1`, the whole-line solution automatically
satisfies the homogeneous boundary conditions, so

.. math::  u(x,t) = \frac{\int (\eta/t)\, f(x-\eta)\, e^{-\eta^2/4\nu t}\,d\eta}
                         {\int f(x-\eta)\, e^{-\eta^2/4\nu t}\,d\eta},
           \qquad f(y) = e^{-\cos(\pi y)/2\pi\nu}.

Two numerical points matter.  First, :math:`f` spans :math:`e^{\pm 50}` at this
viscosity, so the quadrature is done in log space with a per-point max subtracted
(the offset cancels in the ratio).  Second, the substitution
:math:`\eta = \sqrt{4\nu t}\,z` puts the Gaussian on a fixed :math:`z` grid, which
keeps the sampling density adequate at small :math:`t` where a fixed
:math:`\eta` grid would under-resolve a very narrow kernel.

``tests/test_pde_residuals.py`` verifies this implementation independently by
finite-differencing the produced field and checking it satisfies the PDE.

Why this problem is in the suite
--------------------------------
As :math:`t` grows the solution steepens into a thin internal layer near
:math:`x=0`, whose Fourier spectrum is *broadband and slowly decaying*.  That is
the adversarial case for a model whose frequency support is a fixed finite set:
no choice of :math:`\Omega` covers the target, and the design rule has to trade
off resolution against spurious high-frequency amplification.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import PDEProblem, grad


class Burgers1D(PDEProblem):
    name = "burgers1d"
    input_dim = 2  # (t, x)
    output_dim = 1
    n_equations = 1
    field_names = ("u",)
    axis_names = ("t", "x")

    def __init__(self, nu: float = 0.01 / np.pi, n_quad: int = 4001, z_max: float = 10.0):
        self.nu = float(nu)
        self.bounds = np.array([[0.0, 1.0], [-1.0, 1.0]])  # t, x
        self._z = np.linspace(-z_max, z_max, n_quad)

    def residual(self, model, x: torch.Tensor) -> torch.Tensor:
        x = x.requires_grad_(True)
        u = model(x)
        du = grad(u, x)
        u_t, u_x = du[:, 0:1], du[:, 1:2]
        u_xx = grad(u_x, x)[:, 1:2]
        return u_t + u * u_x - self.nu * u_xx

    def constraints(self, n: int, rng):
        ic = self._edge_points(0, 0, n, rng)
        left = self._edge_points(1, 0, n // 2, rng)
        right = self._edge_points(1, 1, n // 2, rng)
        zeros = lambda p: torch.zeros((p.shape[0], 1), dtype=p.dtype)  # noqa: E731
        u0 = -torch.sin(np.pi * ic[:, 1:2])
        return {"ic": (ic, u0), "bc_left": (left, zeros(left)), "bc_right": (right, zeros(right))}

    # -- Cole-Hopf reference ------------------------------------------------
    def _cole_hopf(self, t: np.ndarray, x: np.ndarray, chunk: int = 512) -> np.ndarray:
        """Evaluate the exact solution at scattered ``(t, x)`` points."""
        out = np.empty_like(x)
        z, nu = self._z, self.nu
        # Trapezoid weights are uniform up to the endpoints, which carry
        # negligible mass here (exp(-100)); a plain sum is used and the constant
        # spacing cancels in the ratio.
        for s in range(0, x.size, chunk):
            sl = slice(s, min(s + chunk, x.size))
            ti, xi = t[sl][:, None], x[sl][:, None]
            small = ti[:, 0] <= 1e-12
            scale = np.sqrt(4 * nu * np.maximum(ti, 1e-30))
            y = xi - scale * z[None, :]
            logw = -np.cos(np.pi * y) / (2 * np.pi * nu) - z[None, :] ** 2
            logw -= logw.max(axis=1, keepdims=True)
            w = np.exp(logw)
            num = (w * z[None, :]).sum(axis=1)
            den = w.sum(axis=1)
            u = (scale[:, 0] / np.maximum(ti[:, 0], 1e-30)) * num / den
            # t = 0 is a removable singularity; use the initial condition there.
            u = np.where(small, -np.sin(np.pi * x[sl]), u)
            out[sl] = u
        return out

    def exact(self, x: torch.Tensor) -> torch.Tensor:
        arr = x.detach().cpu().numpy()
        u = self._cole_hopf(arr[:, 0].copy(), arr[:, 1].copy())
        return torch.tensor(u, dtype=x.dtype, device=x.device).reshape(-1, 1)

    def summary(self) -> dict:
        d = super().summary()
        d.update(nu=self.nu, reference="cole-hopf quadrature (self-generated)")
        return d
