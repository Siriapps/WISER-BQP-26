"""Evaluation metrics reported for every run."""

from __future__ import annotations

import resource

import numpy as np
import torch


def relative_l2(pred: torch.Tensor, ref: torch.Tensor, gauge: bool = False) -> float:
    r"""Relative :math:`L^2` error :math:`\|pred-ref\|_2 / \|ref\|_2`.

    ``gauge=True`` removes a constant offset first, for fields that the PDE only
    determines up to a constant (pressure in Kovasznay flow).  Comparing pressure
    without this reports an arbitrary offset as if it were model error.
    """
    if gauge:
        pred = pred - pred.mean() + ref.mean()
    denom = torch.linalg.vector_norm(ref)
    if denom == 0:
        denom = torch.tensor(1.0, dtype=ref.dtype)
    return float(torch.linalg.vector_norm(pred - ref) / denom)


@torch.no_grad()
def _predict(model, x: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    return torch.cat([model(x[i:i + chunk]) for i in range(0, x.shape[0], chunk)])


def solution_errors(model, pde, n_per_dim: int = 101) -> dict:
    """Relative L2 per field plus the max pointwise error, on a uniform grid."""
    x, _ = pde.grid(n_per_dim)
    pred = _predict(model, x)
    ref = pde.exact(x)
    out = {}
    for i, name in enumerate(pde.field_names):
        gauge = name in pde.gauge_fields
        out[f"rel_l2_{name}"] = relative_l2(pred[:, i:i + 1], ref[:, i:i + 1], gauge=gauge)
    out["rel_l2"] = float(np.mean([out[f"rel_l2_{n}"] for n in pde.field_names]))
    out["max_abs_error"] = float((pred - ref).abs().max())
    return out


def residual_metrics(model, pde, n: int = 4000, seed: int = 12345) -> dict:
    """RMS and max PDE residual on fresh interior points (not the training set)."""
    rng = np.random.default_rng(seed)
    x = pde.sample_interior(n, rng)
    res = pde.residual(model, x).detach()
    return {
        "residual_rms": float(torch.sqrt((res**2).mean())),
        "residual_max": float(res.abs().max()),
    }


def extrapolation_errors(model, pde, factor: float = 0.25) -> dict:
    """Relative L2 on a *band outside* the training box, per dimension.

    The quantum layer's basis is periodic, so it extrapolates periodically.
    Whether that is a gain or a catastrophe depends entirely on whether the
    solution is itself periodic in that direction -- which is a concrete,
    falsifiable claim worth measuring rather than asserting.
    """
    out = {}
    for d in range(pde.input_dim):
        lo, hi = pde.bounds[d]
        width = (hi - lo) * factor
        ext = pde.bounds.copy()
        ext[d] = [hi, hi + width]
        axes = [np.linspace(a, b, 41) for a, b in ext]
        mesh = np.meshgrid(*axes, indexing="ij")
        pts = torch.tensor(np.stack([m.ravel() for m in mesh], -1), dtype=torch.get_default_dtype())
        try:
            ref = pde.exact(pts)
        except Exception:  # pragma: no cover - reference may not extend
            continue
        pred = _predict(model, pts)
        errs = [
            relative_l2(pred[:, i:i + 1], ref[:, i:i + 1], gauge=n in pde.gauge_fields)
            for i, n in enumerate(pde.field_names)
        ]
        out[f"extrap_rel_l2_dim{d}"] = float(np.mean(errs))
    if out:
        out["extrap_rel_l2"] = float(np.mean(list(out.values())))
    return out


def peak_memory_mb() -> float:
    """Peak resident set size of this process, in MB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / 1024.0  # Linux reports KB


def statevector_bytes(n_qubits: int, batch: int, complex_bytes: int = 16) -> int:
    """Memory held by the simulated state for one forward pass."""
    return (2**n_qubits) * batch * complex_bytes
