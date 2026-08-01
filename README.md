# WISER-BQP-26 — Quantum-Assisted Physics-Informed Neural Networks for CFD

A study of **what a variational quantum circuit actually changes** when it is inserted
into a physics-informed neural network — when it helps, when it hurts, and why.

The work is organised around one structural fact and its consequences: a data
re-uploading circuit is a **truncated Fourier series whose frequency support $\Omega$ is
fixed by the encoding and cannot be learned**, while a PDE residual of order $p$ weights
frequency $\omega$ by $\omega^{p}$. Together these predict both the benefit (the circuit
supplies high-frequency basis functions a tanh MLP learns slowly) and the harm (support
that reaches past the solution's bandwidth is actively penalised). Both sides are tested.

- **Technical report:** [`report/report.md`](report/report.md)
- **Key findings:** [`docs/FINDINGS.md`](docs/FINDINGS.md)
- **Future work:** [`docs/FUTURE_WORK.md`](docs/FUTURE_WORK.md)
- **Slides:** [`slides/`](slides/)

---

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/ -q                        # the correctness gate (see below)
python experiments/run_suite.py --suite smoke     # ~15 min on 4 workers
python experiments/make_figures.py
```

## Reproducing the study

```bash
# 1. Full sweep: 140 configurations (4 PDEs x 4 models x seeds, ablations,
#    and the controlled frequency-matching study). ~2.5 h on 4 CPU cores.
python experiments/run_suite.py --suite all --workers 4

# 2. Barren-plateau scaling study (no training; ~10 min)
python experiments/run_barren_study.py --repeats 80

# 3. Figures and tables
python experiments/make_figures.py     # -> figures/
python experiments/build_report.py     # injects generated tables into report/report.md
```

Individual runs are reproducible from YAML:

```bash
python experiments/run_experiment.py --config experiments/configs/heat1d_qapinn.yaml
python experiments/run_experiment.py --config experiments/configs/burgers1d_pinn.yaml --seed 1
```

Every run writes a self-describing JSON record to `results/` (config, metrics, training
history, and all analyses), so figures and tables can be rebuilt without re-training.
Completed runs are skipped on restart and records are written atomically — an interrupted
sweep leaves no partial files and resumes where it stopped.

### Determinism

Seeds fix `torch`, NumPy sampling and circuit initialisation, so runs reproduce on the
same machine. Training uses **float64 throughout**: the residual involves second
derivatives, where float32 round-off becomes a significant fraction of the loss once it
falls below ~$10^{-6}$.

## The correctness gate

Results are only as trustworthy as the simulator and the PDE definitions, so both are
tested before any compute is spent:

| Test file | What it guarantees |
|---|---|
| `tests/test_qsim_vs_pennylane.py` | Every ansatz used in the report matches PennyLane `default.qubit` to `atol=1e-10`; second derivatives flow through the circuit; the model's empirical FFT lies inside the *predicted* frequency support |
| `tests/test_qsim_vs_qiskit.py` | Independent cross-check against Qiskit `Statevector` (endianness reconciled) |
| `tests/test_pdes.py` | Each PDE's residual vanishes on its own exact solution; Kovasznay flow is divergence-free; the Cole–Hopf Burgers field satisfies the PDE under finite differences and matches the inviscid characteristic solution away from the shock |
| `tests/test_analysis.py` | Each analysis function against an analytically known answer (sine-coefficient recovery, $\Omega$ vs brute-force enumeration, integrated-gradients completeness, CKA invariances, Hessian eigenvalues of a quadratic, NTK power-law recovery) |

`pennylane` and `qiskit` are **test-only** dependencies; the `qapinn` package does not
import them at runtime.

## Repository layout

```
qapinn/
  qsim.py          exact batched statevector simulator (pure PyTorch, higher-order autodiff)
  circuits.py      CircuitConfig ansatz factory, QuantumLayer, frequency_set()
  models.py        PINN, parameter-matched PINN, Fourier-feature PINN, QAPINN (3 placements)
  pdes/            heat, Helmholtz, Burgers (Cole-Hopf), Kovasznay 2D Navier-Stokes
  train.py         Adam -> L-BFGS trainer with named, separable loss terms
  metrics.py       relative L2 (with pressure gauge removal), residual, memory, extrapolation
  analysis/        fourier, ntk, landscape, barren, xai
experiments/       run_experiment.py, run_suite.py, sweeps.py, make_figures.py, make_tables.py
results/           one JSON record per run (committed: this is the evidence)
figures/  report/  slides/  docs/  tests/
```

## Design notes worth knowing

**Coordinates are mapped to $[0,\pi]$ before the circuit.** Under this map the benchmark
solutions have *integer* circuit frequencies ($\sin(k\pi x)$ on $[0,1]$ becomes
$\sin(ks)$), so the predicted support $\Omega$ and the target spectrum are directly
comparable. Every frequency quoted in the report is in these units.

**Spectra use direct sine quadrature, not FFT.** The solutions are not periodic on their
domains; an FFT would leak the non-periodic part across all bins and manufacture spectral
content that is an artefact of the transform.

**The Fourier-feature PINN is the control that matters.** Since the circuit *is* a Fourier
series, comparing a QAPINN only against a plain MLP cannot separate a quantum effect from
a basis effect. Every headline comparison includes a classical model given the circuit's
own frequency set.

**L-BFGS runs on a 1500-point subsample.** At ~10 function evaluations per iteration it
otherwise dominated the budget — over half of a 997 s QAPINN run.

**Simulator honesty.** The custom PyTorch simulator was written expecting a large speed-up
over PennyLane and, after optimisation (flat state layout so gate reshapes are views, and
fused rotations), delivers only ~1.5×. Its real value is clean higher-order autodiff
through the circuit, which the PINN residual requires.

## Data provenance

All data is self-generated or analytic — no external datasets. Heat, Helmholtz and
Kovasznay have closed-form solutions; the Burgers reference is produced here by Cole–Hopf
quadrature (validated against finite differences and against the inviscid characteristic
solution) rather than downloaded, so the repository is self-contained.

## Platform

Python 3.11, PyTorch (CPU), with PennyLane and Qiskit used for verification only. All
quantum work is simulator-based. The full sweep runs on 4 CPU cores; no GPU is required.
