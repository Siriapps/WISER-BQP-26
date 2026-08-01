#!/usr/bin/env python3
"""Run a suite of configurations across worker processes.

    python experiments/run_suite.py --suite smoke
    python experiments/run_suite.py --suite all --workers 4

Torch is pinned to one thread per worker: the simulated states are small enough
that intra-op threading buys nothing (measured: 149 ms vs 156 ms per step at 1 vs
4 threads), so throughput comes from running independent configs concurrently.

Completed runs are skipped on restart, and each result is written atomically, so
the suite is resumable if the session dies part-way through a long sweep.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_experiment import RESULTS, run  # noqa: E402
from sweeps import SUITES  # noqa: E402


def _run_one(config: dict) -> dict:
    import torch
    torch.set_num_threads(1)
    name, seed = config["name"], config.get("seed", 0)
    t0 = time.perf_counter()
    try:
        record = run(config)
        return {
            "name": name, "seed": seed, "ok": True,
            "rel_l2": record["metrics"]["rel_l2"],
            "residual": record["metrics"]["residual_rms"],
            "n_params": record["metrics"]["n_params"],
            "seconds": time.perf_counter() - t0,
        }
    except Exception:
        return {"name": name, "seed": seed, "ok": False,
                "error": traceback.format_exc(limit=4),
                "seconds": time.perf_counter() - t0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", default="smoke", choices=sorted(SUITES))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    configs = SUITES[args.suite]()
    if not args.overwrite:
        pending = [c for c in configs
                   if not (RESULTS / f"{c['name']}__seed{c.get('seed', 0)}.json").exists()]
    else:
        pending = configs
    print(f"suite={args.suite}: {len(configs)} configs, {len(pending)} to run, "
          f"{args.workers} workers", flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    done, failed, t0 = 0, 0, time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_one, c): c for c in pending}
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            if r["ok"]:
                print(f"[{done}/{len(pending)}] {r['name']} s{r['seed']}: "
                      f"relL2={r['rel_l2']:.4e} params={r['n_params']} "
                      f"({r['seconds']:.0f}s)", flush=True)
            else:
                failed += 1
                print(f"[{done}/{len(pending)}] FAILED {r['name']} s{r['seed']}\n"
                      f"{r['error']}", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"suite={args.suite} finished: {done - failed} ok, {failed} failed, "
          f"{elapsed / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
