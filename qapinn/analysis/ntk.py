r"""Neural tangent kernel analysis of PINN training dynamics.

Why the NTK is the right lens here
----------------------------------
In the lazy/NTK regime, gradient descent on a PINN evolves the residual along the
eigendirections of the tangent kernel, and the component of the error on
eigenvector :math:`v_i` decays like :math:`e^{-\lambda_i \eta t}` (Wang, Yu &
Perdikaris 2022).  So the *eigenvalue spectrum of the kernel predicts which parts
of the solution are learned quickly and which stall*.

That converts the central question from a vague one ("does the quantum layer help?")
into a measurable one: does inserting a VQC change the NTK eigenspectrum, and does
that change match the measured per-frequency convergence from
:mod:`qapinn.analysis.fourier`?  If the prediction and the measurement agree, the
mechanism is established rather than asserted.

Two kernels are computed:

``K_uu``
    :math:`J_u J_u^\top` from the model output -- the fitting kernel.
``K_rr``
    :math:`J_r J_r^\top` from the PDE residual -- the kernel that actually governs
    residual decay, and the one where the :math:`\omega^k` weighting of the
    differential operator shows up.
"""

from __future__ import annotations

import numpy as np
import torch


def _jacobian(outputs: torch.Tensor, params: list[torch.Tensor]) -> np.ndarray:
    """Row-wise Jacobian ``(n_outputs, n_params)`` by one backward pass per row.

    Sample counts here are small (a few hundred), so the simple loop is fast
    enough and avoids depending on functorch transforms behaving with the
    double-backward graph the residual already builds.
    """
    rows = []
    n = outputs.shape[0]
    for i in range(n):
        grads = torch.autograd.grad(outputs[i], params, retain_graph=(i < n - 1),
                                    allow_unused=True)
        rows.append(torch.cat([
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, params)
        ]).detach())
    return torch.stack(rows).numpy()


def compute_ntk(model, pde, n_samples: int = 150, seed: int = 0) -> dict:
    """Tangent kernels and their spectra at the model's current parameters."""
    params = [p for p in model.parameters() if p.requires_grad]
    rng = np.random.default_rng(seed)
    x = pde.sample_interior(n_samples, rng)

    u = model(x)[:, 0:1].reshape(-1)
    j_u = _jacobian(u, params)

    x_r = pde.sample_interior(n_samples, rng)
    r = pde.residual(model, x_r)[:, 0:1].reshape(-1)
    j_r = _jacobian(r, params)

    k_uu = j_u @ j_u.T
    k_rr = j_r @ j_r.T
    return {
        "K_uu": k_uu,
        "K_rr": k_rr,
        "eig_uu": np.linalg.eigvalsh(k_uu)[::-1],
        "eig_rr": np.linalg.eigvalsh(k_rr)[::-1],
        "x_u": x.detach().numpy(),
        "x_r": x_r.detach().numpy(),
    }


def spectrum_stats(eigenvalues: np.ndarray) -> dict:
    """Summary statistics of a kernel spectrum.

    ``decay_exponent`` fits ``lambda_i ~ i^(-a)``; a *smaller* ``a`` means a flatter
    spectrum, i.e. high-frequency directions are learned at a rate closer to the
    low-frequency ones -- less spectral bias.
    ``effective_rank`` is the entropy-based participation number of the spectrum.
    """
    ev = np.maximum(np.asarray(eigenvalues, dtype=float), 0.0)
    ev = ev[ev > ev.max() * 1e-14] if ev.max() > 0 else ev
    if ev.size < 3:
        return {"decay_exponent": float("nan"), "effective_rank": float(ev.size),
                "condition_number": float("nan"), "trace": float(ev.sum())}

    idx = np.arange(1, ev.size + 1)
    slope, _ = np.polyfit(np.log(idx), np.log(ev), 1)
    p = ev / ev.sum()
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    return {
        "decay_exponent": float(-slope),
        "effective_rank": eff_rank,
        "condition_number": float(ev[0] / ev[-1]),
        "trace": float(ev.sum()),
        "max_eigenvalue": float(ev[0]),
    }


def kernel_target_alignment(kernel: np.ndarray, targets: np.ndarray) -> float:
    r"""Alignment :math:`\frac{y^\top K y}{\|K\|_F \|y\|^2} \in [0,1]`.

    High alignment means the directions the kernel learns fastest are the
    directions the target actually occupies -- a model can have a favourable
    spectrum yet still be slow if it is aimed at the wrong subspace.
    """
    y = np.asarray(targets, dtype=float).reshape(-1)
    denom = np.linalg.norm(kernel, "fro") * (y @ y)
    if denom == 0:
        return float("nan")
    return float((y @ kernel @ y) / denom)


def convergence_prediction(eigenvalues: np.ndarray, lr: float, steps: int) -> np.ndarray:
    r"""Predicted residual decay :math:`e^{-\lambda_i \eta T}` per eigendirection.

    Compared in the report against the *measured* per-frequency error curves.
    """
    ev = np.maximum(np.asarray(eigenvalues, dtype=float), 0.0)
    return np.exp(-ev * lr * steps)


def ntk_report(model, pde, n_samples: int = 150, seed: int = 0) -> dict:
    """Kernel spectra, summary statistics and target alignment in one call."""
    data = compute_ntk(model, pde, n_samples, seed)
    x = torch.tensor(data["x_u"], dtype=torch.get_default_dtype())
    y = pde.exact(x)[:, 0].detach().numpy()
    out = {
        "eig_uu": data["eig_uu"].tolist(),
        "eig_rr": data["eig_rr"].tolist(),
        "alignment_uu": kernel_target_alignment(data["K_uu"], y),
    }
    out.update({f"uu_{k}": v for k, v in spectrum_stats(data["eig_uu"]).items()})
    out.update({f"rr_{k}": v for k, v in spectrum_stats(data["eig_rr"]).items()})
    return out
