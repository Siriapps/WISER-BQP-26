#!/usr/bin/env python3
"""Emit the report's result tables as Markdown from ``results/*.json``.

    python experiments/make_tables.py > report/tables.md

Numbers in the report are generated, never transcribed by hand, so they cannot
drift from the runs that produced them.  Cells with no completed run show "--".
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))

MODEL_ORDER = ["pinn_standard", "pinn_matched", "fourier_pinn", "qapinn_default"]
MODEL_LABEL = {
    "pinn_standard": "PINN (standard)",
    "pinn_matched": "PINN (param-matched)",
    "fourier_pinn": "Fourier-feature PINN",
    "qapinn_default": "QAPINN (4q, L=4)",
}
PDE_LABEL = {"heat1d": "Heat 1D", "helmholtz2d": "Helmholtz 2D",
             "burgers1d": "Burgers 1D", "kovasznay": "Kovasznay 2D NS"}


def load() -> dict[str, list[dict]]:
    out = defaultdict(list)
    for p in sorted(RESULTS.glob("*.json")):
        if p.name == "barren_study.json":
            continue
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        out[r["name"]].append(r)
    return out


def stat(recs, key, fmt="{:.2e}", with_std=True):
    vals = [r["metrics"][key] for r in recs if key in r["metrics"]
            and r["metrics"][key] is not None and np.isfinite(r["metrics"][key])]
    if not vals:
        return "--"
    m = np.mean(vals)
    if with_std and len(vals) > 1:
        return f"{fmt.format(m)} ± {fmt.format(np.std(vals))}"
    return fmt.format(m)


def table_headline(by_name) -> str:
    lines = ["### Main comparison: accuracy, cost and generalisation", "",
             "Mean ± standard deviation over 3 seeds. `n_par` is trainable parameters.", "",
             "| PDE | Model | rel. $L^2$ | PDE residual (RMS) | n_par | train time (s) | extrapolation rel. $L^2$ |",
             "|---|---|---|---|---|---|---|"]
    for pde, plabel in PDE_LABEL.items():
        for model in MODEL_ORDER:
            recs = by_name.get(f"{pde}__{model}", [])
            if not recs:
                continue
            lines.append(
                f"| {plabel} | {MODEL_LABEL[model]} | {stat(recs, 'rel_l2')} | "
                f"{stat(recs, 'residual_rms')} | {stat(recs, 'n_params', '{:.0f}', False)} | "
                f"{stat(recs, 'train_time_s', '{:.0f}', False)} | {stat(recs, 'extrap_rel_l2')} |")
    return "\n".join(lines)


def table_frequency_matching(by_name) -> str:
    circuits = [("omega4", "VQC, 4 qubits, L=2", 4), ("omega8", "VQC, 4 qubits, L=4", 8),
                ("omega28", "VQC, 6 qubits, L=4, exp", 28), ("pinn", "classical PINN", None)]
    lines = ["### Frequency-matching test (heat equation, single spatial mode $k$)", "",
             "Prediction: error collapses when $k > \\Omega_{\\max}$, and only then.", "",
             "| Model | $\\Omega_{\\max}$ | $k=2$ | $k=5$ | $k=9$ |", "|---|---|---|---|---|"]
    for cname, label, omega in circuits:
        cells = [stat(by_name.get(f"freqmatch__k{k}__{cname}", []), "rel_l2") for k in (2, 5, 9)]
        if all(c == "--" for c in cells):
            continue
        om = "unbounded" if omega is None else str(omega)
        lines.append(f"| {label} | {om} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_ablations(by_name) -> str:
    factors = {
        "n_qubits": ["2", "3", "4", "6"], "n_layers": ["1", "2", "4", "6"],
        "encoding": ["angle", "reupload", "linear", "exp"],
        "entangler": ["none", "ring", "all2all", "brickwork"],
        "measurement": ["z0", "local_z", "zz", "global_z"],
        "placement": ["q_first", "q_head", "q_middle"],
    }
    default = {"n_qubits": "4", "n_layers": "4", "encoding": "reupload",
               "entangler": "ring", "measurement": "local_z", "placement": "q_first"}
    lines = ["### Circuit design ablations (relative $L^2$, 2 seeds)", "",
             "Bold marks the default configuration held fixed while other factors vary.", "",
             "| Factor | Level | Heat 1D | Helmholtz 2D |", "|---|---|---|---|"]
    for factor, levels in factors.items():
        for lvl in levels:
            cells = []
            for pde in ("heat1d", "helmholtz2d"):
                key = (f"{pde}__qapinn_default" if lvl == default[factor]
                       else f"{pde}__abl_{factor}_{lvl}")
                cells.append(stat(by_name.get(key, []), "rel_l2"))
            if all(c == "--" for c in cells):
                continue
            shown = f"**{lvl}**" if lvl == default[factor] else lvl
            lines.append(f"| {factor} | {shown} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_support(by_name) -> str:
    """Accessible frequency support for each circuit used, computed not asserted."""
    from qapinn.circuits import CircuitConfig, frequency_set
    lines = ["### Accessible frequency support $\\Omega$ by circuit", "",
             "Computed from the encoding generators; independent of the trained parameters.", "",
             "| qubits | layers | encoding | qubits/feature | $\\Omega_{\\max}$ | $|\\Omega|$ | circuit params |",
             "|---|---|---|---|---|---|---|"]
    seen = set()
    for n in (2, 4, 6):
        for L in (1, 2, 4, 6):
            for enc in ("reupload", "linear", "exp"):
                cfg = CircuitConfig(n_qubits=n, n_layers=L, encoding=enc, input_dim=2)
                omega = frequency_set(cfg, 1)
                # With one qubit per feature every encoding gives the same support,
                # so collapse rows that are genuinely identical rather than implying
                # the encoding choice did something.
                key = (n, L, int(omega.max()), len(omega))
                if key in seen:
                    continue
                seen.add(key)
                lines.append(f"| {n} | {L} | {enc} | {len(cfg.wires_for_feature(1))} | "
                             f"{int(omega.max())} | {len(omega)} | {cfg.n_circuit_params} |")
    return "\n".join(lines)


def table_barren() -> str:
    path = RESULTS / "barren_study.json"
    if not path.exists():
        return ""
    data = json.loads(path.read_text())
    lines = ["### Barren-plateau decay rates", "",
             "Fitted $b$ in $\\mathrm{Var}[\\partial_\\theta \\langle O\\rangle] \\sim 2^{-bn}$ "
             "over $n = 2\\ldots7$. Larger $b$ means faster gradient concentration.", "",
             "| observable | entangler | depth | $b$ |", "|---|---|---|---|"]
    for key, b in sorted(data["decay_rates"].items(), key=lambda kv: kv[1]):
        meas, ent, depth = key.split("|")
        lines.append(f"| {meas} | {ent} | {depth[1:]} | {b:.2f} |")
    return "\n".join(lines)


def table_xai(by_name) -> str:
    lines = ["### Unit-level and optimisation diagnostics", "",
             "`participation` is the mean number of sine modes a single unit carries "
             "(1.0 = each unit is a pure tone). `grad cosine` is the mean pairwise cosine "
             "between loss-term gradients (negative = terms fight).", "",
             "| PDE | Model | units | participation | grad cosine | NTK decay $a$ |",
             "|---|---|---|---|---|---|"]
    for pde, plabel in PDE_LABEL.items():
        for model in MODEL_ORDER:
            recs = by_name.get(f"{pde}__{model}", [])
            if not recs:
                continue
            a = recs[0]["analysis"]
            unit = a.get("unit_analysis", {})
            gc = a.get("gradient_conflict", {})
            nt = a.get("ntk", {})
            fmt = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) and np.isfinite(v) else "--"  # noqa: E731
            lines.append(f"| {plabel} | {MODEL_LABEL[model]} | {unit.get('n_units', '--')} | "
                         f"{fmt(unit.get('mean_participation', float('nan')))} | "
                         f"{fmt(gc.get('mean_cosine', float('nan')))} | "
                         f"{fmt(nt.get('uu_decay_exponent', float('nan')))} |")
    return "\n".join(lines)


def main() -> None:
    by_name = load()
    n = sum(len(v) for v in by_name.values())
    blocks = [f"<!-- generated by experiments/make_tables.py from {n} run records -->",
              table_headline(by_name), table_frequency_matching(by_name),
              table_ablations(by_name), table_xai(by_name),
              table_support(by_name), table_barren()]
    print("\n\n".join(b for b in blocks if b))


if __name__ == "__main__":
    main()
