#!/usr/bin/env python3
"""Run one training configuration and write a JSON result record.

    python experiments/run_experiment.py --config experiments/configs/heat1d_qapinn.yaml
    python experiments/run_experiment.py --json '{"name": "...", ...}'

Each record is self-describing: it carries the full config, the metrics, the
training history and the per-run analyses, so ``results/`` alone is enough to
regenerate every figure without re-training.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qapinn  # noqa: E402
from qapinn.analysis import fourier, ntk, xai  # noqa: E402
from qapinn.analysis.barren import hybrid_gradient_signal  # noqa: E402
from qapinn.circuits import CircuitConfig, frequency_set  # noqa: E402
from qapinn.models import QAPINN, build_model, matched_width  # noqa: E402
from qapinn.pdes import make_pde  # noqa: E402
from qapinn.train import TrainConfig, train  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def run_analyses(model, pde, spec: dict) -> dict:
    """Per-run diagnostics that are cheap enough to compute for every run."""
    out: dict = {}

    # Spectral: what did the model learn, mode by mode?
    k_max = int(spec.get("k_max", 24))
    spectra = {}
    for d in range(pde.input_dim):
        spectra[f"model_dim{d}"] = fourier.model_spectrum(model, pde, d, k_max).tolist()
        spectra[f"target_dim{d}"] = fourier.target_spectrum(pde, d, k_max).tolist()
    out["spectra"] = spectra
    out["effective_bandwidth"] = {
        f"dim{d}": fourier.effective_bandwidth(np.array(spectra[f"target_dim{d}"]))
        for d in range(pde.input_dim)
    }

    # Tuning curves: unit-level behaviour, comparable across model families.
    try:
        if isinstance(model, QAPINN):
            curves = xai.quantum_tuning_curves(model, pde, dim=pde.input_dim - 1)
        else:
            curves = xai.classical_tuning_curves(model, pde, dim=pde.input_dim - 1)
        spec_info = xai.frequency_specialisation(curves)
        out["unit_analysis"] = {
            "n_units": int(curves.shape[0]),
            "mean_participation": spec_info["mean_participation"],
            "dominant_frequencies": spec_info["dominant"],
            "curves": curves[:16].tolist(),
        }
    except Exception as exc:  # pragma: no cover - diagnostics must never kill a run
        out["unit_analysis"] = {"error": str(exc)}

    # Optimisation geometry.
    try:
        out["gradient_conflict"] = xai.gradient_conflict(model, pde)
    except Exception as exc:  # pragma: no cover
        out["gradient_conflict"] = {"error": str(exc)}

    if spec.get("ntk", True):
        try:
            out["ntk"] = ntk.ntk_report(model, pde, n_samples=int(spec.get("ntk_samples", 120)))
        except Exception as exc:  # pragma: no cover
            out["ntk"] = {"error": str(exc)}

    if isinstance(model, QAPINN):
        try:
            out["hybrid_gradients"] = hybrid_gradient_signal(model, pde)
        except Exception as exc:  # pragma: no cover
            out["hybrid_gradients"] = {"error": str(exc)}
        cfg = model.circuit_cfg
        out["circuit"] = cfg.summary()
        out["circuit"]["frequency_set"] = frequency_set(cfg, 0).tolist()
        out["support_coverage"] = {
            axis: fourier.support_coverage(cfg, pde, axis)
            for axis in pde.target_frequencies()
        }
    return out


def run(config: dict, out_dir: Path = RESULTS, overwrite: bool = False) -> dict:
    qapinn.set_precision()
    torch.set_num_threads(1)  # tensors are tiny; parallelism comes from many processes

    name = config["name"]
    seed = int(config.get("seed", 0))
    out_path = out_dir / f"{name}__seed{seed}.json"
    if out_path.exists() and not overwrite:
        return json.loads(out_path.read_text())

    pde = make_pde(config["pde"]["name"], **config["pde"].get("params", {}))
    spec = dict(config["model"])

    # Parameter-matched classical baseline: width is resolved against a reference
    # circuit so the comparison is not simply "more parameters wins".
    if spec.get("match_params_to"):
        ref = dict(spec.pop("match_params_to"))
        cfg = CircuitConfig(**ref["circuit"], input_dim=pde.input_dim)
        head = [cfg.n_outputs] + [ref.get("width", 32)] * ref.get("depth", 2) + [pde.output_dim]
        target = cfg.n_circuit_params + sum(
            head[i] * head[i + 1] + head[i + 1] for i in range(len(head) - 1)
        )
        spec["width"] = matched_width(target, pde.input_dim, pde.output_dim, spec.get("depth", 4))

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(spec, pde, seed=seed)

    tcfg = TrainConfig(seed=seed, **config.get("train", {}))
    t0 = time.perf_counter()
    result = train(model, pde, tcfg)
    wall = time.perf_counter() - t0

    record = {
        "name": name,
        "seed": seed,
        "config": config,
        "pde": pde.summary(),
        "model_kind": spec["kind"],
        "metrics": result["metrics"],
        "history": result["history"],
        "analysis": run_analyses(model, pde, config.get("analysis", {})),
        "wall_time_s": wall,
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jsonable(record), indent=1))
    os.replace(tmp, out_path)  # atomic: a killed run never leaves a half-written record
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, help="YAML config file")
    ap.add_argument("--json", type=str, help="inline JSON config")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.config:
        import yaml
        config = yaml.safe_load(args.config.read_text())
    elif args.json:
        config = json.loads(args.json)
    else:
        ap.error("one of --config or --json is required")

    if args.seed is not None:
        config["seed"] = args.seed

    record = run(config, overwrite=args.overwrite)
    m = record["metrics"]
    print(f"{record['name']} seed={record['seed']}: "
          f"relL2={m['rel_l2']:.4e} residual={m['residual_rms']:.3e} "
          f"params={m['n_params']} time={m['train_time_s']:.0f}s")


if __name__ == "__main__":
    main()
