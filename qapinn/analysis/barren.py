r"""Barren-plateau diagnostics for the quantum layer.

For deep hardware-efficient ansätze that approximate a 2-design, the gradient of a
cost built from a *global* observable concentrates as

.. math::  \mathrm{Var}\big[\partial_\theta \langle O\rangle\big] \sim 2^{-n},

so the training signal vanishes exponentially in qubit count (McClean et al. 2018);
*local* observables are provably milder (Cerezo et al. 2021).  This module measures
that scaling directly for the ansätze used in the study.

One trap specific to *hybrid* models is measured explicitly by
:func:`hybrid_gradient_signal`.  A classical head sitting after the circuit can
rescale its output, so the raw gradient norm reaching the circuit parameters may
look perfectly healthy while the *relative* signal -- the gradient's size compared
to the variation it has to explain -- has already collapsed.  Reporting only the
absolute norm would hide the plateau; both are reported here.
"""

from __future__ import annotations

import numpy as np
import torch

from ..circuits import CircuitConfig, QuantumLayer


def gradient_variance(cfg: CircuitConfig, n_repeats: int = 60, n_points: int = 32,
                      seed: int = 0, param_index: int | None = None) -> dict:
    r"""Variance of :math:`\partial \langle O \rangle / \partial \theta_k` over random parameters.

    The cost is the mean of the first measured observable over a fixed set of input
    points, and ``theta`` is redrawn uniformly from :math:`[-\pi,\pi]` each repeat.
    """
    rng = np.random.default_rng(seed)
    x = torch.tensor(rng.uniform(0, np.pi, size=(n_points, cfg.input_dim)),
                     dtype=torch.get_default_dtype())

    grads = []
    for r in range(n_repeats):
        layer = QuantumLayer(cfg, seed=int(rng.integers(1 << 30)))
        out = layer(x)[:, 0].mean()
        (g,) = torch.autograd.grad(out, layer.theta)
        g = g.reshape(-1).detach().numpy()
        grads.append(g if param_index is None else g[param_index])

    grads = np.asarray(grads)
    per_param_var = grads.var(axis=0) if grads.ndim == 2 else np.array([grads.var()])
    return {
        "var_mean": float(per_param_var.mean()),
        "var_first": float(per_param_var[0]),
        "var_max": float(per_param_var.max()),
        "grad_abs_mean": float(np.abs(grads).mean()),
        "n_params": int(grads.shape[1]) if grads.ndim == 2 else 1,
    }


def scaling_study(n_qubits_list=(2, 3, 4, 5, 6, 7, 8), layers_list=(2, 4, 8),
                  measurements=("z0", "global_z"), entangler: str = "ring",
                  n_repeats: int = 60, seed: int = 0) -> list[dict]:
    """Gradient variance across qubit count, depth and observable locality.

    The expected signature is an exponential decay in ``n_qubits`` for
    ``global_z`` and a much flatter curve for the local ``z0``.
    """
    rows = []
    for measurement in measurements:
        for n_layers in layers_list:
            for n in n_qubits_list:
                cfg = CircuitConfig(n_qubits=n, n_layers=n_layers, entangler=entangler,
                                    measurement=measurement, encoding="reupload")
                stats = gradient_variance(cfg, n_repeats=n_repeats, seed=seed)
                rows.append({"n_qubits": n, "n_layers": n_layers,
                             "measurement": measurement, "entangler": entangler, **stats})
    return rows


def fit_decay_rate(rows: list[dict], measurement: str, n_layers: int) -> float:
    r"""Fit :math:`\log_2 \mathrm{Var} = -b\,n + c` and return :math:`b`.

    :math:`b \approx 1` is the textbook :math:`2^{-n}` barren plateau.
    """
    sel = [r for r in rows if r["measurement"] == measurement and r["n_layers"] == n_layers]
    if len(sel) < 3:
        return float("nan")
    n = np.array([r["n_qubits"] for r in sel], dtype=float)
    v = np.array([r["var_mean"] for r in sel], dtype=float)
    ok = v > 0
    if ok.sum() < 3:
        return float("nan")
    slope, _ = np.polyfit(n[ok], np.log2(v[ok]), 1)
    return float(-slope)


def hybrid_gradient_signal(model, pde, n_points: int = 256, seed: int = 0) -> dict:
    """Gradient norms reaching the quantum vs classical parameters of a QAPINN.

    ``relative_quantum_signal`` normalises the circuit gradient by the scale of the
    classical head that follows it, which is what distinguishes a genuinely healthy
    training signal from one that a large output weight has merely inflated.
    """
    rng = np.random.default_rng(seed)
    x = pde.sample_interior(n_points, rng)
    res = pde.residual(model, x)
    loss = (res**2).mean()

    q_params = [p for n, p in model.named_parameters() if n.startswith("q.")]
    c_params = [p for n, p in model.named_parameters() if not n.startswith("q.")]
    if not q_params:
        return {}

    grads = torch.autograd.grad(loss, q_params + c_params, allow_unused=True)
    gq = grads[: len(q_params)]
    gc = grads[len(q_params):]
    norm = lambda gs: float(torch.sqrt(sum((g**2).sum() for g in gs if g is not None)))  # noqa: E731

    q_norm, c_norm = norm(gq), norm(gc)
    head_scale = float(torch.sqrt(sum((p**2).sum() for p in c_params)).detach()) or 1.0
    return {
        "grad_norm_quantum": q_norm,
        "grad_norm_classical": c_norm,
        "grad_ratio_q_over_c": q_norm / c_norm if c_norm else float("nan"),
        "relative_quantum_signal": q_norm / head_scale,
    }
