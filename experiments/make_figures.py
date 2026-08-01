#!/usr/bin/env python3
"""Regenerate every report figure from ``results/*.json``.

    python experiments/make_figures.py

No training happens here -- the result records are self-describing, so figures can
be rebuilt without re-running the sweep.  Every function tolerates missing runs so
the figures can be inspected while a sweep is still in flight.

Palette: categorical slots 1-4 of the validated reference palette, assigned to
models in fixed order and never cycled.  Two of the four slots fall below 3:1
contrast on the light surface, so the relief rule applies -- bars carry direct
value labels, and the report reproduces every figure as a table.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# -- design tokens ----------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#dcdbd6"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7", "#e34948"]

MODEL_ORDER = ["pinn_standard", "pinn_matched", "fourier_pinn", "qapinn_default"]
MODEL_LABEL = {
    "pinn_standard": "PINN (standard)",
    "pinn_matched": "PINN (param-matched)",
    "fourier_pinn": "Fourier-feature PINN",
    "qapinn_default": "QAPINN",
}
MODEL_COLOR = dict(zip(MODEL_ORDER, SERIES))
PDE_LABEL = {"heat1d": "Heat 1D", "helmholtz2d": "Helmholtz 2D",
             "burgers1d": "Burgers 1D", "kovasznay": "Kovasznay 2D NS"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "grid.color": GRID,
    "axes.grid": True, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "legend.frameon": False, "lines.linewidth": 2.0, "figure.dpi": 150,
})


# -- loading ----------------------------------------------------------------


def load_results() -> list[dict]:
    out = []
    for p in sorted(RESULTS.glob("*.json")):
        if p.name == "barren_study.json":
            continue
        try:
            out.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            print(f"  skipping unreadable {p.name}")
    return out


def group_by_name(records: list[dict]) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for r in records:
        out[r["name"]].append(r)
    return out


def agg(records: list[dict], key: str = "rel_l2") -> tuple[float, float]:
    """Mean and standard deviation of a metric across seeds."""
    vals = [r["metrics"][key] for r in records if key in r["metrics"]]
    if not vals:
        return float("nan"), 0.0
    return float(np.mean(vals)), float(np.std(vals))


def _save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


def _label_bars(ax, bars, values, fmt="{:.1e}") -> None:
    """Direct value labels -- required relief for the low-contrast palette slots."""
    for b, v in zip(bars, values):
        if not np.isfinite(v):
            continue
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=6.5, color=INK2, rotation=90)


# -- figures ----------------------------------------------------------------


def fig_headline(by_name: dict) -> None:
    """Relative L2 per PDE for each model: the main comparison."""
    pdes = [p for p in PDE_LABEL if any(f"{p}__{m}" in by_name for m in MODEL_ORDER)]
    if not pdes:
        return
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    width = 0.2
    xs = np.arange(len(pdes))
    for i, model in enumerate(MODEL_ORDER):
        means, errs = [], []
        for pde in pdes:
            m, s = agg(by_name.get(f"{pde}__{model}", []))
            means.append(m)
            errs.append(s)
        bars = ax.bar(xs + (i - 1.5) * width, means, width * 0.9, yerr=errs,
                      label=MODEL_LABEL[model], color=MODEL_COLOR[model],
                      error_kw={"elinewidth": 0.8, "ecolor": INK2}, zorder=3)
        _label_bars(ax, bars, means)
    ax.set_yscale("log")
    ax.set_xticks(xs, [PDE_LABEL[p] for p in pdes])
    ax.set_ylabel("relative $L^2$ error")
    ax.set_title("Solution accuracy by model and PDE (lower is better; bars = mean over seeds)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_axisbelow(True)
    _save(fig, "fig01_headline_accuracy.png")


def fig_frequency_matching(by_name: dict) -> None:
    """The controlled test: accuracy vs target mode k for known supports Omega."""
    circuits = [("omega4", r"VQC  $\Omega_{\max}=4$", 4),
                ("omega8", r"VQC  $\Omega_{\max}=8$", 8),
                ("omega28", r"VQC  $\Omega_{\max}=28$", 28),
                ("pinn", "classical PINN", None)]
    ks = [2, 5, 9]
    if not any(f"freqmatch__k{ks[0]}__{c}" in by_name for c, _, _ in circuits):
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (cname, label, omega) in enumerate(circuits):
        means, errs = [], []
        for k in ks:
            m, s = agg(by_name.get(f"freqmatch__k{k}__{cname}", []))
            means.append(m)
            errs.append(s)
        ax.errorbar(ks, means, yerr=errs, marker="o", markersize=7, capsize=3,
                    color=SERIES[i], label=label, zorder=3)
        if omega is not None and omega <= max(ks):
            ax.axvline(omega, color=SERIES[i], linestyle=":", linewidth=1.2, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xlabel("target spatial mode $k$  (heat equation, single mode)")
    ax.set_ylabel("relative $L^2$ error")
    ax.set_title("Accuracy collapses exactly when $k$ leaves the circuit's support $\\Omega$\n"
                 "(dotted lines mark each circuit's $\\Omega_{\\max}$)")
    ax.legend()
    ax.set_axisbelow(True)
    _save(fig, "fig02_frequency_matching.png")


def fig_frequency_matching_strict(by_name: dict) -> None:
    """The clean support test -- and the prediction it refutes.

    With a linear read-out the model is exactly band-limited to Omega, so a cliff
    at Omega_max was the prediction.  What the data shows instead is that the
    Omega_max=4 and Omega_max=8 curves lie on top of each other: failure at k=5
    is identical whether or not the target is representable.  The figure is drawn
    to make that coincidence the visible point.
    """
    circuits = [("omega4", r"$\Omega_{\max}=4$  (4q, $L$=2, 29 par)", 4),
                ("omega8", r"$\Omega_{\max}=8$  (4q, $L$=4, 45 par)", 8),
                ("omega28", r"$\Omega_{\max}=28$  (6q, exp, 67 par)", 28)]
    ks = [2, 5, 9]
    if not any(f"freqstrict__k{k}__{c}" in by_name for k in ks for c, _, _ in circuits):
        return

    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    for i, (cname, label, omega) in enumerate(circuits):
        xs, means, errs = [], [], []
        for k in ks:
            recs = by_name.get(f"freqstrict__k{k}__{cname}", [])
            if not recs:
                continue
            m, sd = agg(recs)
            xs.append(k)
            means.append(m)
            errs.append(sd)
        if not xs:
            continue
        ax.errorbar(xs, means, yerr=errs, marker="o", markersize=8, capsize=3,
                    color=SERIES[i], label=label, zorder=3,
                    linestyle="-" if len(xs) > 1 else "none")
        if omega <= max(ks):
            ax.axvline(omega, color=SERIES[i], linestyle=":", linewidth=1.3, alpha=0.75)

    ax.axhline(1.0, color=INK2, linestyle="--", linewidth=1.1, alpha=0.7, zorder=1)
    ax.annotate("rel. $L^2$ = 1: no better than predicting zero",
                xy=(8.9, 1.0), xytext=(0, -14), textcoords="offset points",
                ha="right", fontsize=8, color=INK2)
    # The refutation: at k=5 the representable circuit fails just as hard.
    m8 = agg(by_name.get("freqstrict__k5__omega8", []))[0]
    if np.isfinite(m8):
        ax.annotate("$k=5$ IS inside $\\Omega$ here —\nand it fails identically",
                    xy=(5, m8), xytext=(5.9, 0.33), fontsize=8.5, color=SERIES[1],
                    arrowprops=dict(arrowstyle="->", color=SERIES[1], lw=1.2))
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xlim(1.5, 9.6)
    ax.set_xlabel("target spatial mode $k$   (dotted lines mark each circuit's $\\Omega_{\\max}$)")
    ax.set_ylabel("relative $L^2$ error")
    ax.set_title("Membership in $\\Omega$ does not predict failure\n"
                 "representability is necessary, but the coefficient map is what binds")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_axisbelow(True)
    _save(fig, "fig02b_frequency_matching_strict.png")


def fig_spectra(by_name: dict) -> None:
    """Learned vs target sine spectrum, per model."""
    pdes = [p for p in ("heat1d", "helmholtz2d") if f"{p}__qapinn_default" in by_name]
    if not pdes:
        return
    fig, axes = plt.subplots(1, len(pdes), figsize=(5.2 * len(pdes), 3.4), squeeze=False)
    for col, pde in enumerate(pdes):
        ax = axes[0][col]
        dim = 1
        ref = None
        for i, model in enumerate(MODEL_ORDER):
            recs = by_name.get(f"{pde}__{model}", [])
            if not recs:
                continue
            spec = recs[0]["analysis"].get("spectra", {})
            model_spec = np.array(spec.get(f"model_dim{dim}", []))
            ref = np.array(spec.get(f"target_dim{dim}", []))
            if model_spec.size:
                ax.plot(np.arange(1, model_spec.size + 1), model_spec + 1e-12,
                        color=MODEL_COLOR[model], label=MODEL_LABEL[model], marker="o",
                        markersize=3.5, zorder=3)
        if ref is not None and ref.size:
            ax.plot(np.arange(1, ref.size + 1), ref + 1e-12, color=INK, linestyle="--",
                    linewidth=1.6, label="exact solution", zorder=4)
        ax.set_yscale("log")
        ax.set_xlabel("sine mode $k$ (circuit frequency units)")
        ax.set_ylabel("$|b_k|$" if col == 0 else "")
        ax.set_title(PDE_LABEL[pde])
        ax.set_axisbelow(True)
        if col == 0:
            ax.legend(fontsize=7)
    fig.suptitle("Learned spectra vs the exact solution", y=1.02)
    _save(fig, "fig03_spectra.png")


def fig_ablations(by_name: dict) -> None:
    """One-factor-at-a-time effect of each circuit design choice."""
    factors = {
        "n_qubits": ["2", "3", "4", "6"], "n_layers": ["1", "2", "4", "6"],
        "encoding": ["angle", "reupload", "linear", "exp"],
        "entangler": ["none", "ring", "all2all", "brickwork"],
        "measurement": ["z0", "local_z", "zz", "global_z"],
        "placement": ["q_first", "q_head", "q_middle"],
    }
    pdes = ["heat1d", "helmholtz2d"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    default = {"n_qubits": "4", "n_layers": "4", "encoding": "reupload",
               "entangler": "ring", "measurement": "local_z", "placement": "q_first"}

    for ax, (factor, levels) in zip(axes.ravel(), factors.items()):
        any_data = False
        for i, pde in enumerate(pdes):
            means, errs, labels = [], [], []
            for lvl in levels:
                key = (f"{pde}__qapinn_default" if lvl == default[factor]
                       else f"{pde}__abl_{factor}_{lvl}")
                recs = by_name.get(key, [])
                if not recs:
                    continue
                m, s = agg(recs)
                means.append(m)
                errs.append(s)
                labels.append(lvl)
            if means:
                any_data = True
                ax.errorbar(range(len(means)), means, yerr=errs, marker="o", markersize=6,
                            capsize=3, color=SERIES[i], label=PDE_LABEL[pde], zorder=3)
                ax.set_xticks(range(len(labels)), labels, rotation=20, fontsize=7.5)
        ax.set_yscale("log")
        ax.set_title(factor)
        ax.set_axisbelow(True)
        if not any_data:
            ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes, color=INK2)
    axes[0][0].set_ylabel("relative $L^2$")
    axes[1][0].set_ylabel("relative $L^2$")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Circuit design ablations (one factor at a time around the default)", y=1.09)
    fig.tight_layout()
    _save(fig, "fig04_ablations.png")


def fig_barren() -> None:
    """Gradient-variance scaling: locality only protects while the light cone is small."""
    path = RESULTS / "barren_study.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    rows, fits = data["rows"], data["decay_rates"]

    show = [("z0|none|L4", "local $Z_0$, no entangler"),
            ("global_z|none|L4", "global $Z^{\\otimes n}$, no entangler"),
            ("z0|ring|L4", "local $Z_0$, ring CNOT"),
            ("global_z|ring|L4", "global $Z^{\\otimes n}$, ring CNOT")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (key, label) in enumerate(show):
        sel = sorted([r for r in rows if r["key"] == key], key=lambda r: r["n_qubits"])
        if not sel:
            continue
        n = [r["n_qubits"] for r in sel]
        v = [r["var_mean"] for r in sel]
        ax.plot(n, v, marker="o", markersize=6, color=SERIES[i],
                label=f"{label}  ($b$={fits.get(key, float('nan')):.2f})", zorder=3)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("number of qubits $n$")
    ax.set_ylabel(r"$\mathrm{Var}[\partial_\theta \langle O \rangle]$")
    ax.set_title("Barren-plateau scaling: entanglement, not locality, sets the decay\n"
                 r"($b$ is the fitted exponent in $\mathrm{Var}\sim 2^{-bn}$)")
    ax.legend(fontsize=7.5)
    ax.set_axisbelow(True)
    _save(fig, "fig05_barren_plateaus.png")


def fig_ntk(by_name: dict) -> None:
    """NTK eigenspectra: what the kernel says about learning rates per direction."""
    pdes = [p for p in ("heat1d", "helmholtz2d") if f"{p}__qapinn_default" in by_name]
    if not pdes:
        return
    fig, axes = plt.subplots(1, len(pdes), figsize=(5.2 * len(pdes), 3.4), squeeze=False)
    for col, pde in enumerate(pdes):
        ax = axes[0][col]
        for model in MODEL_ORDER:
            recs = by_name.get(f"{pde}__{model}", [])
            if not recs:
                continue
            ntk_data = recs[0]["analysis"].get("ntk", {})
            ev = np.array(ntk_data.get("eig_uu", []), dtype=float)
            ev = ev[ev > 0]
            if ev.size:
                decay = ntk_data.get("uu_decay_exponent", float("nan"))
                ax.plot(np.arange(1, ev.size + 1), ev, color=MODEL_COLOR[model],
                        label=f"{MODEL_LABEL[model]} ($a$={decay:.2f})", zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("eigenvalue index $i$")
        ax.set_ylabel(r"$\lambda_i$" if col == 0 else "")
        ax.set_title(PDE_LABEL[pde])
        ax.legend(fontsize=7)
        ax.set_axisbelow(True)
    fig.suptitle(r"NTK eigenspectra ($\lambda_i \sim i^{-a}$; flatter = less spectral bias)", y=1.02)
    _save(fig, "fig06_ntk_spectra.png")


def fig_tuning_curves(by_name: dict) -> None:
    """Unit-level comparison: hidden neurons vs measured observables."""
    pde = "helmholtz2d" if "helmholtz2d__qapinn_default" in by_name else "heat1d"
    pairs = [("pinn_standard", "classical PINN: hidden-neuron tuning curves"),
             ("qapinn_default", "QAPINN: measured observables")]
    have = [(m, t) for m, t in pairs if by_name.get(f"{pde}__{m}")]
    if len(have) < 2:
        return

    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2))
    for row, (model, title) in enumerate(have):
        rec = by_name[f"{pde}__{model}"][0]
        info = rec["analysis"].get("unit_analysis", {})
        curves = np.array(info.get("curves", []), dtype=float)
        ax = axes[row][0]
        if curves.size:
            s = np.linspace(0, np.pi, curves.shape[1])
            for i, c in enumerate(curves[:8]):
                ax.plot(s, c, color=SERIES[i % len(SERIES)], linewidth=1.4, alpha=0.9)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("$s$ (mapped coordinate)")
        ax.set_ylabel("unit response")
        ax.set_axisbelow(True)

        ax2 = axes[row][1]
        dom = np.array(info.get("dominant_frequencies", []), dtype=float)
        if dom.size:
            bins = np.arange(0.5, max(12, dom.max() + 1.5), 1.0)
            ax2.hist(dom, bins=bins, color=SERIES[0 if row == 0 else 3], zorder=3)
        part = info.get("mean_participation", float("nan"))
        ax2.set_title(f"dominant mode per unit (mean participation {part:.2f})", fontsize=9)
        ax2.set_xlabel("sine mode $k$")
        ax2.set_ylabel("units")
        ax2.set_axisbelow(True)
    fig.suptitle(f"How individual units divide the spectrum -- {PDE_LABEL[pde]}", y=1.01)
    fig.tight_layout()
    _save(fig, "fig07_tuning_curves.png")


def fig_cost(by_name: dict) -> None:
    """Accuracy against its two costs: parameters and wall-clock time."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for model in MODEL_ORDER:
        px, py, tx = [], [], []
        for pde in PDE_LABEL:
            recs = by_name.get(f"{pde}__{model}", [])
            if not recs:
                continue
            err, _ = agg(recs)
            px.append(np.mean([r["metrics"]["n_params"] for r in recs]))
            tx.append(np.mean([r["metrics"]["train_time_s"] for r in recs]))
            py.append(err)
        if px:
            axes[0].scatter(px, py, s=55, color=MODEL_COLOR[model],
                            label=MODEL_LABEL[model], zorder=3, edgecolor=SURFACE, linewidth=1.2)
            axes[1].scatter(tx, py, s=55, color=MODEL_COLOR[model], zorder=3,
                            edgecolor=SURFACE, linewidth=1.2)
    for ax, xlabel in zip(axes, ["trainable parameters", "training wall-clock time (s)"]):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("relative $L^2$ error")
    axes[0].legend(fontsize=7)
    fig.suptitle("Accuracy versus cost (each point is one PDE)", y=1.02)
    fig.tight_layout()
    _save(fig, "fig08_cost.png")


def fig_convergence(by_name: dict) -> None:
    """Error against optimisation step."""
    pdes = [p for p in PDE_LABEL if f"{p}__qapinn_default" in by_name]
    if not pdes:
        return
    fig, axes = plt.subplots(1, len(pdes), figsize=(3.1 * len(pdes), 3.0), squeeze=False)
    for col, pde in enumerate(pdes):
        ax = axes[0][col]
        for model in MODEL_ORDER:
            recs = by_name.get(f"{pde}__{model}", [])
            if not recs:
                continue
            h = recs[0]["history"]
            ax.plot(h["step"], h["rel_l2"], color=MODEL_COLOR[model],
                    label=MODEL_LABEL[model], zorder=3)
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_title(PDE_LABEL[pde], fontsize=9)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("relative $L^2$")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout()
    _save(fig, "fig09_convergence.png")


def fig_generalisation(by_name: dict) -> None:
    """In-domain vs outside-the-training-box error."""
    pdes = [p for p in PDE_LABEL if f"{p}__qapinn_default" in by_name]
    if not pdes:
        return
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    width, xs = 0.2, np.arange(len(pdes))
    for i, model in enumerate(MODEL_ORDER):
        vals = []
        for pde in pdes:
            recs = by_name.get(f"{pde}__{model}", [])
            m, _ = agg(recs, "extrap_rel_l2") if recs else (float("nan"), 0)
            vals.append(m)
        bars = ax.bar(xs + (i - 1.5) * width, vals, width * 0.9, color=MODEL_COLOR[model],
                      label=MODEL_LABEL[model], zorder=3)
        _label_bars(ax, bars, vals)
    ax.set_yscale("log")
    ax.set_xticks(xs, [PDE_LABEL[p] for p in pdes])
    ax.set_ylabel("relative $L^2$ outside training box")
    ax.set_title("Extrapolation beyond the training domain (25% band past each upper bound)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_axisbelow(True)
    _save(fig, "fig10_extrapolation.png")


def fig_solution_fields(by_name: dict) -> None:
    """Qualitative check: predicted field and error map for the CFD case."""
    import qapinn
    from qapinn.pdes import make_pde
    pde_name = "kovasznay"
    if f"{pde_name}__qapinn_default" not in by_name:
        return
    qapinn.set_precision()
    pde = make_pde(pde_name)
    x, axes_grid = pde.grid(81)
    ref = pde.exact(x).detach().numpy()
    shape = (len(axes_grid[0]), len(axes_grid[1]))

    fig, axs = plt.subplots(1, 3, figsize=(10, 3.0))
    im0 = axs[0].pcolormesh(axes_grid[0], axes_grid[1], ref[:, 0].reshape(shape).T,
                            cmap="Blues", shading="auto")
    axs[0].set_title("exact $u$")
    fig.colorbar(im0, ax=axs[0], fraction=0.046)
    for ax, field, idx in zip(axs[1:], ("v", "p"), (1, 2)):
        im = ax.pcolormesh(axes_grid[0], axes_grid[1], ref[:, idx].reshape(shape).T,
                           cmap="Blues", shading="auto")
        ax.set_title(f"exact ${field}$")
        fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in axs:
        ax.grid(False)
        ax.set_xlabel("$x$")
    axs[0].set_ylabel("$y$")
    fig.suptitle("Kovasznay flow reference solution (Re = 40)", y=1.03)
    fig.tight_layout()
    _save(fig, "fig11_kovasznay_fields.png")


def main() -> None:
    records = load_results()
    print(f"loaded {len(records)} result records")
    by_name = group_by_name(records)
    for fn in (fig_headline, fig_frequency_matching, fig_frequency_matching_strict,
               fig_spectra, fig_ablations,
               fig_ntk, fig_tuning_curves, fig_cost, fig_convergence,
               fig_generalisation, fig_solution_fields):
        try:
            fn(by_name)
        except Exception as exc:
            print(f"  {fn.__name__} failed: {type(exc).__name__}: {exc}")
    try:
        fig_barren()
    except Exception as exc:
        print(f"  fig_barren failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
