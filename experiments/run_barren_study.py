#!/usr/bin/env python3
"""Standalone barren-plateau scaling study (no training required).

Measures Var[d<O>/dtheta] over random parameter draws as a function of qubit
count, circuit depth, observable locality and entanglement topology, and fits the
decay rate ``b`` in ``Var ~ 2^{-b n}``.

The interesting axis turns out not to be locality on its own but the *light cone*:
a local observable is only protected while entanglement has not yet spread it
across the register.  The entangler sweep is what makes that visible.

    python experiments/run_barren_study.py --repeats 80
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import qapinn  # noqa: E402
from qapinn.analysis.barren import fit_decay_rate, gradient_variance  # noqa: E402
from qapinn.circuits import CircuitConfig  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
QUBITS = (2, 3, 4, 5, 6, 7)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=80)
    ap.add_argument("--out", type=Path, default=RESULTS / "barren_study.json")
    args = ap.parse_args()

    qapinn.set_precision()
    torch.set_num_threads(1)

    rows = []
    # (depth, measurement, entangler) combinations that isolate one factor each.
    combos = [
        (4, "z0", "none"), (4, "global_z", "none"),
        (4, "z0", "ring"), (4, "global_z", "ring"),
        (4, "z0", "all2all"), (4, "zz", "ring"),
        (1, "z0", "ring"), (2, "z0", "ring"), (8, "z0", "ring"),
        (1, "global_z", "ring"), (8, "global_z", "ring"),
    ]
    for n_layers, measurement, entangler in combos:
        key = f"{measurement}|{entangler}|L{n_layers}"
        for n in QUBITS:
            cfg = CircuitConfig(n_qubits=n, n_layers=n_layers, entangler=entangler,
                                measurement=measurement, encoding="reupload")
            stats = gradient_variance(cfg, n_repeats=args.repeats)
            rows.append({"key": key, "n_qubits": n, "n_layers": n_layers,
                         "measurement": measurement, "entangler": entangler, **stats})
            print(f"{key} n={n}: var={stats['var_mean']:.3e}", flush=True)

    fits = {}
    for key in sorted({r["key"] for r in rows}):
        sel = [dict(r, measurement=r["key"]) for r in rows if r["key"] == key]
        fits[key] = fit_decay_rate(sel, key, sel[0]["n_layers"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "decay_rates": fits,
                                    "repeats": args.repeats}, indent=1))
    print("\ndecay rates b in Var ~ 2^{-b n}:")
    for key, b in sorted(fits.items(), key=lambda kv: kv[1]):
        print(f"  {key:24s} b = {b:5.2f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
