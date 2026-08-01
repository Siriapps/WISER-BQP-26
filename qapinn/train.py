"""Training loop shared by every model and PDE in the study.

Adam to get into the basin, then L-BFGS to polish -- the standard PINN recipe.
Loss terms are kept *named and separate* throughout, because the per-term gradient
conflict is one of the things the XAI section measures.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .metrics import (
    extrapolation_errors,
    peak_memory_mb,
    residual_metrics,
    solution_errors,
)


@dataclass
class TrainConfig:
    epochs_adam: int = 4000
    epochs_lbfgs: int = 300
    lr: float = 5e-3
    lr_decay: float = 0.5
    lr_decay_every: int = 1500
    n_collocation: int = 4000
    n_constraint: int = 400
    batch_size: int = 512
    w_residual: float = 1.0
    w_constraint: float = 20.0
    eval_every: int = 250
    #: collocation points used by L-BFGS; the quasi-Newton phase costs ~10 function
    #: evaluations per iteration, so running it on the full set dominates the budget.
    lbfgs_points: int = 1500
    seed: int = 0
    grad_clip: float = 0.0


def _losses(model, pde, x_batch, constraints) -> tuple[torch.Tensor, dict]:
    """Residual and per-constraint MSEs, kept separate for later analysis."""
    res = pde.residual(model, x_batch)
    parts = {"residual": (res**2).mean()}
    for name, (pts, target) in constraints.items():
        pred = model(pts)[:, : target.shape[1]]
        parts[name] = ((pred - target) ** 2).mean()
    return res, parts


def _total(parts: dict, cfg: TrainConfig) -> torch.Tensor:
    total = cfg.w_residual * parts["residual"]
    for name, value in parts.items():
        if name != "residual":
            total = total + cfg.w_constraint * value
    return total


def train(model, pde, cfg: TrainConfig, verbose: bool = False) -> dict:
    """Train ``model`` on ``pde`` and return history plus final metrics."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    collocation = pde.sample_interior(cfg.n_collocation, rng)
    constraints = pde.constraints(cfg.n_constraint, rng)

    history = {"step": [], "total": [], "residual": [], "constraint": [], "rel_l2": []}
    t0 = time.perf_counter()

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg.lr_decay_every, gamma=cfg.lr_decay)

    n_batch = min(cfg.batch_size, cfg.n_collocation)
    for step in range(cfg.epochs_adam):
        idx = torch.tensor(rng.choice(cfg.n_collocation, n_batch, replace=False))
        x_batch = collocation[idx].clone()

        opt.zero_grad(set_to_none=True)
        _, parts = _losses(model, pde, x_batch, constraints)
        total = _total(parts, cfg)
        total.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()

        if step % cfg.eval_every == 0 or step == cfg.epochs_adam - 1:
            _record(history, step, parts, total, model, pde)
            if verbose:
                print(f"  step {step:5d}  loss {float(total):.3e}  relL2 {history['rel_l2'][-1]:.3e}")

    adam_time = time.perf_counter() - t0

    # L-BFGS refinement on the full collocation set.
    lbfgs_time = 0.0
    if cfg.epochs_lbfgs > 0:
        t1 = time.perf_counter()
        opt2 = torch.optim.LBFGS(
            model.parameters(),
            max_iter=cfg.epochs_lbfgs,
            history_size=50,
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
            line_search_fn="strong_wolfe",
        )
        state = {"n": 0}
        n_lb = min(cfg.lbfgs_points, cfg.n_collocation)
        lb_points = collocation[torch.tensor(rng.choice(cfg.n_collocation, n_lb, replace=False))].clone()

        def closure():
            opt2.zero_grad(set_to_none=True)
            _, parts = _losses(model, pde, lb_points, constraints)
            total = _total(parts, cfg)
            total.backward()
            state["n"] += 1
            return total

        try:
            opt2.step(closure)
        except RuntimeError as exc:  # pragma: no cover - rare line-search failure
            if verbose:
                print(f"  L-BFGS stopped early: {exc}")
        lbfgs_time = time.perf_counter() - t1
        with torch.enable_grad():
            _, parts = _losses(model, pde, lb_points, constraints)
            _record(history, cfg.epochs_adam + state["n"], parts, _total(parts, cfg), model, pde)

    metrics = {
        "train_time_s": adam_time + lbfgs_time,
        "adam_time_s": adam_time,
        "lbfgs_time_s": lbfgs_time,
        "peak_memory_mb": peak_memory_mb(),
        "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    metrics.update(solution_errors(model, pde))
    metrics.update(residual_metrics(model, pde))
    metrics.update(extrapolation_errors(model, pde))
    return {"history": history, "metrics": metrics}


def _record(history, step, parts, total, model, pde) -> None:
    constraint = float(sum(v.detach() for k, v in parts.items() if k != "residual"))
    history["step"].append(int(step))
    history["total"].append(float(total.detach()))
    history["residual"].append(float(parts["residual"].detach()))
    history["constraint"].append(constraint)
    history["rel_l2"].append(solution_errors(model, pde, n_per_dim=51)["rel_l2"])
