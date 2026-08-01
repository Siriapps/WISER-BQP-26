r"""Explainability: how does learning differ inside a PINN and a QAPINN?

The challenge asks to "compare individual neuron or layer behaviour", which needs
a representation shared by both model families.  The one used here is the
**tuning curve**: the response of a single unit as one input coordinate is swept,
together with that curve's sine spectrum.

* In a classical PINN a unit is a hidden neuron's post-activation value.
* In a QAPINN a unit is one measured observable, i.e. one qubit's expectation.

Both are scalar functions of the input, so both can be decomposed on the same
basis and plotted on the same axes.  That is what makes the comparison an actual
measurement rather than an analogy, and it is what produces the report's claim
about *which unit carries which frequency*.

Also here: input attribution (integrated gradients), representational similarity
(CKA), and per-loss-term gradient conflict.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .fourier import sine_coefficients


# -- unit-level behaviour ---------------------------------------------------


@torch.no_grad()
def classical_tuning_curves(model, pde, dim: int = 1, n_grid: int = 256,
                            layer_index: int | None = None) -> np.ndarray:
    """Post-activation response of every hidden neuron along one input axis.

    Returns ``(n_units, n_grid)``.  ``layer_index`` selects which ``Tanh`` output to
    read; the default is the last hidden activation.
    """
    x = _sweep_points(pde, dim, n_grid)
    acts: list[torch.Tensor] = []
    handles = []
    net = getattr(model, "net", model)
    for m in net.modules():
        if isinstance(m, nn.Tanh):
            handles.append(m.register_forward_hook(lambda _m, _i, o: acts.append(o.detach())))
    try:
        model(x)
    finally:
        for h in handles:
            h.remove()
    if not acts:
        return np.zeros((0, n_grid))
    chosen = acts[-1 if layer_index is None else layer_index]
    return chosen.T.numpy()


@torch.no_grad()
def quantum_tuning_curves(model, pde, dim: int = 1, n_grid: int = 256) -> np.ndarray:
    """Expectation value of every measured observable along one input axis."""
    x = _sweep_points(pde, dim, n_grid)
    return model.quantum_features(x).detach().T.numpy()


def _sweep_points(pde, dim: int, n_grid: int) -> torch.Tensor:
    pts = np.empty((n_grid, pde.input_dim))
    for d in range(pde.input_dim):
        lo, hi = pde.bounds[d]
        pts[:, d] = (lo + (hi - lo) * (np.arange(n_grid) + 0.5) / n_grid
                     if d == dim else 0.5 * (lo + hi))
    return torch.tensor(pts, dtype=torch.get_default_dtype())


def unit_spectra(curves: np.ndarray, k_max: int = 24) -> np.ndarray:
    """Sine spectrum of each tuning curve, shape ``(n_units, k_max)``."""
    if curves.size == 0:
        return np.zeros((0, k_max))
    return np.abs(np.stack([sine_coefficients(c, k_max) for c in curves]))


def dominant_frequency(curves: np.ndarray, k_max: int = 24) -> np.ndarray:
    """Peak sine mode of each unit -- 'which frequency did this unit specialise in'."""
    spec = unit_spectra(curves, k_max)
    if spec.size == 0:
        return np.zeros(0)
    return np.argmax(spec, axis=1) + 1


def frequency_specialisation(curves: np.ndarray, k_max: int = 24) -> dict:
    """How sharply units divide the spectrum between them.

    ``mean_participation`` is the average number of modes a unit meaningfully uses
    (entropy-based).  Low values mean each unit is tuned to one frequency -- the
    behaviour a Fourier-type basis produces; high values mean units are broadband,
    which is what tanh neurons typically do.
    """
    spec = unit_spectra(curves, k_max)
    if spec.size == 0:
        return {"mean_participation": float("nan"), "dominant": []}
    power = spec**2
    total = power.sum(axis=1, keepdims=True)
    p = np.divide(power, total, out=np.zeros_like(power), where=total > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    return {
        "mean_participation": float(np.exp(entropy).mean()),
        "dominant": dominant_frequency(curves, k_max).tolist(),
        "spectra": spec,
    }


# -- input attribution ------------------------------------------------------


def integrated_gradients(model, x: torch.Tensor, baseline: torch.Tensor | None = None,
                         steps: int = 64, field: int = 0) -> np.ndarray:
    """Integrated gradients attribution of each input coordinate.

    Satisfies completeness (attributions sum to ``f(x) - f(baseline)``), which is
    checked in ``tests/test_analysis.py``.
    """
    if baseline is None:
        baseline = torch.zeros_like(x)
    alphas = torch.linspace(1.0 / (2 * steps), 1 - 1.0 / (2 * steps), steps, dtype=x.dtype)
    total = torch.zeros_like(x)
    for a in alphas:
        pt = (baseline + a * (x - baseline)).requires_grad_(True)
        out = model(pt)[:, field].sum()
        (g,) = torch.autograd.grad(out, pt)
        total = total + g
    return ((x - baseline) * total / steps).detach().numpy()


# -- representation similarity ---------------------------------------------


def linear_cka(a: np.ndarray, b: np.ndarray) -> float:
    """Linear CKA between two representation matrices ``(n_samples, n_features)``.

    Scale- and rotation-invariant, so representations of different widths (and of
    a quantum layer versus a hidden layer) are comparable.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    hsic = np.linalg.norm(b.T @ a, "fro") ** 2
    na = np.linalg.norm(a.T @ a, "fro")
    nb = np.linalg.norm(b.T @ b, "fro")
    return float(hsic / (na * nb)) if na > 0 and nb > 0 else float("nan")


# -- loss-term interaction --------------------------------------------------


def gradient_conflict(model, pde, n_points: int = 512, seed: int = 0) -> dict:
    """Pairwise cosine similarity between the gradients of each loss term.

    Negative cosine means the residual term and a boundary term pull the shared
    parameters in opposing directions -- a standard failure mode of soft-constrained
    PINNs, and something the quantum layer can make better or worse.
    """
    rng = np.random.default_rng(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    x = pde.sample_interior(n_points, rng)

    terms = {"residual": (pde.residual(model, x) ** 2).mean()}
    for name, (pts, target) in pde.constraints(n_points // 4, rng).items():
        terms[name] = ((model(pts)[:, : target.shape[1]] - target) ** 2).mean()

    flat = {}
    for name, loss in terms.items():
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        flat[name] = torch.cat([
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, params)
        ]).detach()

    names = list(flat)
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ga, gb = flat[a], flat[b]
            denom = ga.norm() * gb.norm()
            out[f"cos_{a}_{b}"] = float(ga @ gb / denom) if denom > 0 else float("nan")
    out["mean_cosine"] = float(np.mean([v for v in out.values() if np.isfinite(v)])) if out else float("nan")
    out["grad_norm_ratio_residual_vs_constraints"] = float(
        flat["residual"].norm() / (sum(flat[n].norm() for n in names if n != "residual") + 1e-30)
    )
    return out
