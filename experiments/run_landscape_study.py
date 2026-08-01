#!/usr/bin/env python3
"""Loss-landscape, curvature and representation-similarity study.

    python experiments/run_landscape_study.py

These analyses need *live* models (a filter-normalised landscape scan perturbs the
parameters; CKA needs two models evaluated on the same inputs), which the main
sweep does not checkpoint.  Short runs are trained here specifically for them --
the geometry of the basin a model settles into is visible well before the run is
fully converged, and using the same shortened budget for every architecture keeps
the comparison fair.

Writes ``results/landscape_study.json`` and the landscape figure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import qapinn  # noqa: E402
from qapinn.analysis import landscape, xai  # noqa: E402
from qapinn.models import build_model  # noqa: E402
from qapinn.pdes import make_pde  # noqa: E402
from qapinn.train import TrainConfig, _losses, _total, train  # noqa: E402
from sweeps import DEFAULT_CIRCUIT  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dcdbd6"

MODELS = {
    "PINN": {"kind": "pinn", "width": 50, "depth": 4},
    "Fourier-PINN": {"kind": "fourier_pinn", "circuit": dict(DEFAULT_CIRCUIT),
                     "width": 32, "depth": 3},
    "QAPINN": {"kind": "qapinn", "circuit": dict(DEFAULT_CIRCUIT),
               "placement": "q_first", "width": 32, "depth": 2},
}


def _loss_closure(model, pde, cfg, collocation, constraints):
    def fn():
        _, parts = _losses(model, pde, collocation, constraints)
        return _total(parts, cfg)
    return fn


def study_one(pde_name: str, steps: int, seed: int = 0) -> dict:
    pde = make_pde(pde_name)
    cfg = TrainConfig(epochs_adam=steps, epochs_lbfgs=0, n_collocation=1200,
                      batch_size=384, n_constraint=200, eval_every=steps, seed=seed,
                      w_constraint=20.0 if pde_name != "helmholtz2d" else 100.0)
    rng = np.random.default_rng(seed)
    collocation = pde.sample_interior(600, rng)
    constraints = pde.constraints(120, rng)

    out, reps = {}, {}
    probe = pde.sample_interior(256, np.random.default_rng(99))
    for label, spec in MODELS.items():
        torch.manual_seed(seed)
        model = build_model(dict(spec), pde, seed=seed)
        train(model, pde, cfg)

        closure = _loss_closure(model, pde, cfg, collocation, constraints)
        surf = landscape.loss_surface(model, closure, n_grid=17, span=0.6, seed=seed)
        hess = landscape.hessian_spectrum(model, closure, k=12, n_iter=18, seed=seed)
        out[label] = {
            "surface": surf["surface"].tolist(),
            "alphas": surf["alphas"].tolist(),
            "roughness": landscape.roughness(surf["surface"]),
            "top_eigenvalue": hess["top_eigenvalue"],
            "min_eigenvalue": hess["min_eigenvalue"],
            "negative_fraction": hess["negative_fraction"],
            "top_k": hess["top_k"],
            "gradient_conflict": xai.gradient_conflict(model, pde, n_points=256),
        }
        with torch.no_grad():
            if hasattr(model, "quantum_features"):
                reps[label] = model.quantum_features(probe).numpy()
            elif hasattr(model, "features"):
                reps[label] = model.features(probe).numpy()
            else:
                reps[label] = xai.classical_tuning_curves(model, pde, dim=1, n_grid=256).T
        print(f"  {pde_name}/{label}: roughness={out[label]['roughness']:.3f} "
              f"top_eig={hess['top_eigenvalue']:.3e} "
              f"neg_frac={hess['negative_fraction']:.2f}", flush=True)

    # Representation similarity between architectures on identical inputs.
    labels = list(reps)
    out["cka"] = {
        f"{a}__vs__{b}": xai.linear_cka(reps[a], reps[b])
        for i, a in enumerate(labels) for b in labels[i + 1:]
        if reps[a].shape[0] == reps[b].shape[0]
    }
    return out


def plot(data: dict) -> None:
    pdes = [p for p in data if isinstance(data[p], dict) and "PINN" in data[p]]
    if not pdes:
        return
    labels = list(MODELS)
    fig, axes = plt.subplots(len(pdes), len(labels),
                             figsize=(3.2 * len(labels), 3.0 * len(pdes)), squeeze=False)
    for r, pde in enumerate(pdes):
        for c, label in enumerate(labels):
            ax = axes[r][c]
            entry = data[pde].get(label)
            if not entry:
                continue
            s = np.array(entry["surface"])
            a = np.array(entry["alphas"])
            cs = ax.contourf(a, a, np.log10(np.maximum(s, 1e-14)).T, levels=18, cmap="Blues")
            ax.grid(False)
            ax.set_title(f"{pde} — {label}\nroughness {entry['roughness']:.3f}", fontsize=8)
            ax.set_xlabel(r"$\alpha$", fontsize=8)
            if c == 0:
                ax.set_ylabel(r"$\beta$", fontsize=8)
            fig.colorbar(cs, ax=ax, fraction=0.046)
    fig.suptitle(r"Filter-normalised loss slices, $\log_{10}\mathcal{L}$", y=1.01)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / "fig12_loss_landscape.png"
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--pdes", nargs="*", default=["heat1d", "helmholtz2d"])
    args = ap.parse_args()

    qapinn.set_precision()
    torch.set_num_threads(1)
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "figure.dpi": 150})

    data = {"steps": args.steps}
    for pde_name in args.pdes:
        print(f"{pde_name}:", flush=True)
        data[pde_name] = study_one(pde_name, args.steps)

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "landscape_study.json").write_text(json.dumps(data, indent=1))
    plot(data)
    print("\nCKA between architectures (1.0 = identical representation):")
    for pde_name in args.pdes:
        for k, v in data[pde_name].get("cka", {}).items():
            print(f"  {pde_name:12s} {k:28s} {v:.3f}")


if __name__ == "__main__":
    main()
