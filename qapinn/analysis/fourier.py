r"""Spectral analysis: what frequencies does each model actually learn?

Everything here is expressed in *circuit frequency units*.  Each physical
dimension is mapped affinely onto :math:`s \in [0,\pi]`, and the natural basis for
these Dirichlet problems is the sine series

.. math::  u(s) = \sum_k b_k \sin(k s),

so mode index :math:`k` is exactly the frequency :math:`\omega=k` that
:func:`qapinn.circuits.frequency_set` predicts the circuit can represent.  That
alignment is the whole point: it lets a claim like "the circuit cannot represent
this solution" be checked numerically rather than argued.

The sine transform is done by direct quadrature against the basis rather than an
FFT.  The solutions are not periodic on the domain, so an FFT would leak the
non-periodic part across all bins and manufacture spectral content that is an
artefact of the transform.
"""

from __future__ import annotations

import numpy as np
import torch

from ..circuits import frequency_set


def sine_basis(n_grid: int, k_max: int) -> np.ndarray:
    """Matrix ``(n_grid, k_max)`` of ``sin(k s)`` on an interior uniform grid."""
    s = (np.arange(n_grid) + 0.5) * np.pi / n_grid  # midpoints avoid the zero endpoints
    k = np.arange(1, k_max + 1)
    return np.sin(np.outer(s, k))


def sine_coefficients(values: np.ndarray, k_max: int) -> np.ndarray:
    r"""Sine-series coefficients :math:`b_k = \frac{2}{\pi}\int_0^\pi u(s)\sin(ks)\,ds`.

    ``values`` are samples of a function on the midpoint grid of ``[0, pi]``.
    """
    n = values.shape[0]
    basis = sine_basis(n, k_max)
    return 2.0 / n * (values @ basis)


def _line_points(pde, dim: int, n_grid: int, at: dict | None = None) -> torch.Tensor:
    """Grid along ``dim`` with the other coordinates held fixed (default: midpoint)."""
    at = at or {}
    pts = np.empty((n_grid, pde.input_dim))
    for d in range(pde.input_dim):
        lo, hi = pde.bounds[d]
        if d == dim:
            pts[:, d] = lo + (hi - lo) * (np.arange(n_grid) + 0.5) / n_grid
        else:
            pts[:, d] = at.get(d, 0.5 * (lo + hi))
    return torch.tensor(pts, dtype=torch.get_default_dtype())


@torch.no_grad()
def model_spectrum(model, pde, dim: int, k_max: int = 32, n_grid: int = 256,
                   at: dict | None = None, field: int = 0) -> np.ndarray:
    """Magnitude of the sine-series coefficients of the model along one dimension."""
    x = _line_points(pde, dim, n_grid, at)
    values = model(x)[:, field].detach().numpy()
    return np.abs(sine_coefficients(values, k_max))


def target_spectrum(pde, dim: int, k_max: int = 32, n_grid: int = 256,
                    at: dict | None = None, field: int = 0) -> np.ndarray:
    """Same, for the reference solution."""
    x = _line_points(pde, dim, n_grid, at)
    values = pde.exact(x)[:, field].detach().numpy()
    return np.abs(sine_coefficients(values, k_max))


def spectral_error(model, pde, dim: int, k_max: int = 32, **kw) -> np.ndarray:
    """Per-frequency absolute coefficient error -- the model's spectral bias profile.

    Plotted against training step this is the single most explanatory figure in
    the study: it shows *which* frequencies each architecture learns and in what
    order, rather than only how fast the aggregate loss falls.
    """
    return np.abs(model_spectrum(model, pde, dim, k_max, **kw)
                  - target_spectrum(pde, dim, k_max, **kw))


@torch.no_grad()
def circuit_unit_spectra(layer, k_max: int = 32, n_grid: int = 256, feature: int = 0,
                         input_dim: int | None = None) -> np.ndarray:
    """Sine spectrum of *each measured observable* of a quantum layer, shape ``(n_obs, k_max)``.

    This is the quantum analogue of plotting a hidden neuron's activation curve:
    it says which Fourier mode each qubit's expectation value actually carries,
    and is what the report compares against classical neuron tuning curves.
    """
    d = input_dim if input_dim is not None else layer.cfg.input_dim
    s = torch.tensor((np.arange(n_grid) + 0.5) * np.pi / n_grid, dtype=torch.get_default_dtype())
    x = torch.zeros(n_grid, d, dtype=s.dtype)
    x[:, feature] = s
    out = layer(x).detach().numpy()  # (n_grid, n_obs)
    return np.abs(np.stack([sine_coefficients(out[:, i], k_max) for i in range(out.shape[1])]))


def support_coverage(cfg, pde, dim_name: str) -> dict:
    r"""How much of the target's spectrum lies inside the circuit's support :math:`\Omega`.

    Returns the predicted support, the target frequencies, and whether each is
    representable.  This is the quantitative form of the frequency-matching rule.
    """
    feature = pde.axis_index(dim_name)
    omega = set(frequency_set(cfg, feature).astype(int).tolist())
    targets = pde.target_frequencies().get(dim_name, [])
    covered = [float(t) for t in targets if float(t).is_integer() and int(t) in omega]
    return {
        "omega_max": int(max(omega)) if omega else 0,
        "omega_size": len(omega),
        "target_frequencies": [float(t) for t in targets],
        "covered": covered,
        "fully_covered": len(covered) == len(targets) and len(targets) > 0,
    }


def effective_bandwidth(spectrum: np.ndarray, threshold: float = 0.01) -> int:
    """Highest mode index carrying at least ``threshold`` of the peak coefficient.

    A compact scalar for "how much spectral content does this solution have",
    used to place each PDE on the smooth/broadband axis in the report.
    """
    if spectrum.size == 0 or spectrum.max() == 0:
        return 0
    significant = np.flatnonzero(spectrum >= threshold * spectrum.max())
    return int(significant[-1] + 1) if significant.size else 0
