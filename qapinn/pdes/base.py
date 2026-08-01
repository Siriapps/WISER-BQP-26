"""Common interface for the PDE benchmarks.

Every problem exposes the same three things, so the trainer, the metrics and the
analysis code are written once:

``residual(model, x)``
    PDE residual(s) at interior collocation points, shape ``(n, n_equations)``.
``constraints(n, rng)``
    Named Dirichlet-style constraint sets ``{name: (points, targets)}`` covering
    initial and boundary conditions.  Keeping them *named* is what makes the
    per-loss-term gradient-conflict analysis possible.
``exact(x)``
    Reference solution, shape ``(n, output_dim)``.

The total loss is uniform across problems::

    L = w_r * mean(residual^2) + sum_k w_k * mean((model(x_k) - u_k)^2)

Coordinate convention
---------------------
Each input dimension is mapped affinely from its physical domain onto
``[0, pi]`` before it reaches the quantum layer (see :class:`qapinn.models.DomainScaler`).
Under that map the benchmark solutions have *integer* circuit frequencies -- e.g.
``sin(k pi x)`` on ``x in [0, 1]`` becomes ``sin(k s)`` -- which is what lets the
predicted frequency support Omega be compared against the target spectrum directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch


def grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """d(sum y)/dx with the graph retained, for building higher derivatives."""
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


class PDEProblem(ABC):
    """Base class for a PDE benchmark on a box domain."""

    name: str = "pde"
    input_dim: int = 2
    output_dim: int = 1
    n_equations: int = 1
    #: physical bounds, shape (input_dim, 2)
    bounds: np.ndarray
    #: names of the model outputs, used for per-field metrics
    field_names: tuple[str, ...] = ("u",)
    #: names of the input axes, in order -- lets analysis map "x" to a feature index
    axis_names: tuple[str, ...] = ("x", "y")
    #: outputs defined only up to an additive constant (e.g. pressure)
    gauge_fields: tuple[str, ...] = ()

    # -- sampling -----------------------------------------------------------
    def sample_interior(self, n: int, rng: np.random.Generator) -> torch.Tensor:
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        pts = rng.uniform(lo, hi, size=(n, self.input_dim))
        return torch.tensor(pts, dtype=torch.get_default_dtype())

    def grid(self, n_per_dim: int = 101) -> tuple[torch.Tensor, list[np.ndarray]]:
        """Uniform tensor-product evaluation grid over the domain."""
        axes = [np.linspace(lo, hi, n_per_dim) for lo, hi in self.bounds]
        mesh = np.meshgrid(*axes, indexing="ij")
        pts = np.stack([m.ravel() for m in mesh], axis=-1)
        return torch.tensor(pts, dtype=torch.get_default_dtype()), axes

    def _edge_points(self, dim: int, side: int, n: int, rng: np.random.Generator) -> torch.Tensor:
        """Random points on one face of the box (``side`` 0 = lower, 1 = upper)."""
        pts = rng.uniform(self.bounds[:, 0], self.bounds[:, 1], size=(n, self.input_dim))
        pts[:, dim] = self.bounds[dim, side]
        return torch.tensor(pts, dtype=torch.get_default_dtype())

    # -- problem definition -------------------------------------------------
    @abstractmethod
    def residual(self, model, x: torch.Tensor) -> torch.Tensor:
        """PDE residual(s) at ``x``, shape ``(n, n_equations)``."""

    @abstractmethod
    def constraints(self, n: int, rng: np.random.Generator) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Named ``{name: (points, targets)}`` initial/boundary condition sets."""

    @abstractmethod
    def exact(self, x: torch.Tensor) -> torch.Tensor:
        """Reference solution at ``x``, shape ``(n, output_dim)``."""

    # -- reporting ----------------------------------------------------------
    def target_frequencies(self) -> dict[str, list[float]]:
        """Dominant circuit-space frequencies of the exact solution, if known.

        Used to state the frequency-matching design rule quantitatively.  Falls
        back to an empirical FFT in :mod:`qapinn.analysis.fourier` when a problem
        has no closed-form spectrum (Burgers).
        """
        return {}

    def axis_index(self, axis: str) -> int:
        """Input-dimension index of a named axis (e.g. "x" -> 1 for (t, x) problems)."""
        return self.axis_names.index(axis)

    def summary(self) -> dict:
        return {
            "name": self.name,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "n_equations": self.n_equations,
            "bounds": self.bounds.tolist(),
            "field_names": list(self.field_names),
            "axis_names": list(self.axis_names),
        }
