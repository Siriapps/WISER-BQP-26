"""Loss-landscape geometry: filter-normalised slices and Hessian curvature.

Two complementary views:

* :func:`loss_surface` follows Li et al. (2018).  Random directions are rescaled
  *per parameter tensor* to match that tensor's own norm, without which the plot
  mostly reflects the fact that different layers have different scales, and
  landscapes of two architectures cannot be compared at all.
* :func:`hessian_spectrum` uses matrix-free Hessian-vector products with Lanczos,
  so no dense Hessian is ever formed.  The top eigenvalue measures sharpness; the
  fraction of negative eigenvalues measures how non-convex the basin is.
"""

from __future__ import annotations

import numpy as np
import torch


def _flat_params(model) -> list[torch.Tensor]:
    return [p for p in model.parameters() if p.requires_grad]


def _filter_normalised_direction(params, generator) -> list[torch.Tensor]:
    """Random direction with each tensor rescaled to its parameter's norm."""
    directions = []
    for p in params:
        d = torch.randn(p.shape, generator=generator, dtype=p.dtype)
        d = d * (p.norm() / (d.norm() + 1e-12))
        directions.append(d)
    return directions


def loss_surface(model, loss_fn, n_grid: int = 21, span: float = 1.0, seed: int = 0) -> dict:
    """2D filter-normalised slice of the loss around the current parameters."""
    params = _flat_params(model)
    original = [p.detach().clone() for p in params]
    g = torch.Generator().manual_seed(seed)
    d1 = _filter_normalised_direction(params, g)
    d2 = _filter_normalised_direction(params, g)

    alphas = np.linspace(-span, span, n_grid)
    surface = np.empty((n_grid, n_grid))
    try:
        for i, a in enumerate(alphas):
            for j, b in enumerate(alphas):
                with torch.no_grad():
                    for p, p0, u, v in zip(params, original, d1, d2):
                        p.copy_(p0 + a * u + b * v)
                surface[i, j] = float(loss_fn().detach())
    finally:
        with torch.no_grad():
            for p, p0 in zip(params, original):
                p.copy_(p0)
    return {"alphas": alphas, "surface": surface}


def _hvp(loss_fn, params, vec: list[torch.Tensor]) -> list[torch.Tensor]:
    loss = loss_fn()
    grads = torch.autograd.grad(loss, params, create_graph=True)
    dot = sum((g * v).sum() for g, v in zip(grads, vec))
    hv = torch.autograd.grad(dot, params, retain_graph=False)
    return [h.detach() for h in hv]


def hessian_spectrum(model, loss_fn, k: int = 20, n_iter: int = 40, seed: int = 0) -> dict:
    """Extremal Hessian eigenvalues via Lanczos on Hessian-vector products.

    Returns Ritz values from a ``n_iter``-step Lanczos run, which approximate the
    outer part of the spectrum well -- enough for sharpness and for detecting
    negative curvature.
    """
    params = _flat_params(model)
    g = torch.Generator().manual_seed(seed)
    q = [torch.randn(p.shape, generator=g, dtype=p.dtype) for p in params]
    nrm = torch.sqrt(sum((x**2).sum() for x in q))
    q = [x / nrm for x in q]

    basis = [q]
    alphas, betas = [], []
    for i in range(n_iter):
        w = _hvp(loss_fn, params, basis[-1])
        alpha = float(sum((a * b).sum() for a, b in zip(w, basis[-1])))
        alphas.append(alpha)
        w = [wi - alpha * bi for wi, bi in zip(w, basis[-1])]
        if i > 0:
            w = [wi - betas[-1] * bi for wi, bi in zip(w, basis[-2])]
        # Full reorthogonalisation: Lanczos loses orthogonality fast in float,
        # and without this the Ritz values develop spurious duplicates.
        for b in basis:
            proj = float(sum((wi * bi).sum() for wi, bi in zip(w, b)))
            w = [wi - proj * bi for wi, bi in zip(w, b)]
        beta = float(torch.sqrt(sum((wi**2).sum() for wi in w)))
        if beta < 1e-10:
            break
        betas.append(beta)
        basis.append([wi / beta for wi in w])

    t = np.diag(alphas) + np.diag(betas[: len(alphas) - 1], 1) + np.diag(betas[: len(alphas) - 1], -1)
    ritz = np.linalg.eigvalsh(t)[::-1]
    top = ritz[:k]
    return {
        "ritz_values": ritz.tolist(),
        "top_eigenvalue": float(ritz[0]),
        "min_eigenvalue": float(ritz[-1]),
        "negative_fraction": float((ritz < 0).mean()),
        "sharpness_ratio": float(abs(ritz[0]) / (abs(ritz[-1]) + 1e-30)),
        "top_k": top.tolist(),
    }


def roughness(surface: np.ndarray) -> float:
    """Mean absolute discrete Laplacian of a loss slice, normalised by its range.

    A scale-free scalar for "how corrugated is this landscape", so slices from
    different architectures can be compared as numbers rather than by eye.
    """
    s = np.asarray(surface, dtype=float)
    lap = (s[:-2, 1:-1] + s[2:, 1:-1] + s[1:-1, :-2] + s[1:-1, 2:] - 4 * s[1:-1, 1:-1])
    rng = s.max() - s.min()
    return float(np.abs(lap).mean() / rng) if rng > 0 else float("nan")
