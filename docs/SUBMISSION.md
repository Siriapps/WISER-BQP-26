# Google Form — submission answers

> Numbers marked **[final]** come from completed runs. Items marked **[pending]** depend on
> sweep configurations still running; check `docs/FINDINGS.md` before submitting and update
> if any changed.

---

## Team member roles / primary contribution

*(Individual participant — adapt the name.)*

**[Your name] — sole participant.** Responsible for the entire project end to end:
research and literature grounding; mathematical modelling (deriving the circuit's Fourier
support and the residual's frequency-weighting argument); software engineering (an exact
differentiable statevector simulator in PyTorch, a PDE benchmark suite, and a 140-run
experiment harness); data analysis (spectral, neural-tangent-kernel, loss-landscape,
barren-plateau and explainability diagnostics); verification and testing; and all writing,
figure design and presentation development.

---

## Project Title

**Frequency Is the Whole Story: When a Quantum Layer Helps a Physics-Informed Neural
Network, and Why It Usually Does Not**

*(Shorter alternative: "Quantum-Assisted PINNs: A Frequency-Support Theory of When the
Quantum Layer Helps")*

---

## Project Summary (≤250 words)

Quantum-Assisted Physics-Informed Neural Networks (QAPINNs) replace part of a PINN with a
variational quantum circuit. We asked not whether a QAPINN can be tuned to win, but what
the quantum layer structurally changes.

We start from an exact fact: a data re-uploading circuit is a truncated Fourier series
whose frequency support Ω is fixed by the data encoding and cannot be learned — the
variational parameters only move the coefficients. We derive Ω in closed form and verify
it numerically. Separately, a PDE residual of order p weights frequency ω by ω^p. These
two facts give a two-sided, falsifiable prediction: the circuit helps only when the
solution's spectrum lies inside Ω and is hard for a tanh network, and it actively *hurts*
when Ω extends past the solution's bandwidth, because the residual amplifies every
spurious high-frequency coefficient the circuit can express.

We tested this on four PDEs (heat, Helmholtz, Burgers, and Kovasznay flow — 2D steady
Navier–Stokes with an exact solution) against three classical baselines, including a
Fourier-feature PINN given the circuit's own frequency set. That control is essential and
usually omitted: since the circuit *is* a Fourier series, comparing only against a plain
MLP cannot separate a quantum effect from a basis effect.

Findings: on the smooth diffusive heat equation the QAPINN was 44× less accurate than a
standard PINN and 25× worse than a parameter-matched one, at 14× the training cost —
exactly the predicted harm. Gradient concentration was governed by entanglement spreading
the observable's light cone, not by observable locality.

*(≈243 words)*

---

## Describe your team's proposed solution and what makes it stand out

Our solution is a **design methodology plus the evidence to justify it**, not another
architecture claimed to win.

The core is a frequency-matching rule derived from first principles. We prove the circuit's
accessible support is Ω = {Σⱼ mⱼλⱼ : mⱼ ∈ {−L…L}}, computable before training from the
encoding scales λⱼ and re-uploading depth L alone. Choosing a circuit then becomes an
explicit spectral question — does Ω cover the solution's bandwidth without extending
far past it? — rather than trial and error. Encoding choice, qubit count, depth,
entanglement and measurement all enter as statements about Ω or about the coefficient map.

Four things make this stand out:

1. **A falsifiable prediction, tested on purpose.** We build heat-equation problems whose
   spectrum we choose, then place the target frequency inside and outside Ω deliberately,
   predicting in advance where accuracy must collapse. Most QAPINN work reports benchmark
   numbers; we designed an experiment that could have refuted our own thesis.
2. **The control that decides the question.** Every comparison includes a classical
   Fourier-feature PINN given the circuit's own frequency set, isolating "quantum" from
   "oscillatory basis".
3. **A sharp statement of the real trade-off.** The quantum layer buys frequency *range*
   (Ω_max grows exponentially in qubits) at O(nL) parameters, but *not* coefficient
   freedom: it must steer up to O(L·2ⁿ) Fourier coefficients through a low-dimensional,
   unitarity-constrained image. This single sentence explains every result we measured.
4. **Verification treated as a gate, not a footnote.** Every ansatz is checked against
   PennyLane to 1e-10 and cross-checked against Qiskit; every PDE residual is verified to
   vanish on its own exact solution before any compute is spent.

---

## Limitations encountered

**Technical / compute.** All work ran on 4 CPU cores with no GPU. A QAPINN training run
cost ~900 s versus ~60 s for a classical PINN, roughly 14×, which capped the study at
4–6 qubits, ~140 runs, and 2–3 seeds. Several small ablation differences we report fall
within seed-to-seed noise and are labelled as such rather than interpreted.

**Simulation only.** Everything is noiseless statevector simulation, so we can say nothing
empirical about hardware. We expect shot noise to be the dominant practical obstacle,
possibly more than barren plateaus at these sizes: the PINN residual takes *second*
derivatives of expectation values, which amplifies estimator noise sharply.

**Methodological.** Our design rule needs the solution's spectrum, which for a genuinely
unknown solution is partly circular; we mitigate this with manufactured problems where the
spectrum is known, but a practical adaptive scheme remains future work. The NTK analysis
assumes near-lazy training, which small QAPINNs may violate.

**An engineering assumption that proved wrong.** We wrote a custom PyTorch statevector
simulator expecting a large speed-up over PennyLane; after optimisation it delivered only
~1.5×, because at these register sizes the cost is dominated by autograd graph overhead,
not linear algebra. It was still worth keeping for clean higher-order differentiation, but
the original justification did not hold and we report it as such.

**Scope.** Kovasznay flow is genuine Navier–Stokes but laminar with a closed-form solution;
we did not reach turbulent or 3D CFD.

---

## How the project could be tested, improved, expanded, or implemented

**Tested.** The repository is a reproducible artifact: `pytest tests/` runs the full
correctness gate (simulator vs PennyLane and Qiskit, PDE residuals against exact solutions,
analysis functions against analytically known answers), and
`python experiments/run_suite.py --suite all` regenerates every number from scratch. Each
run emits a self-describing JSON record, so all figures and tables rebuild without
retraining. Independent verification needs no special hardware.

**Improved.** The binding constraint is coefficient freedom, not frequency range. Three
concrete moves: measure multiple bases (X, Y, Z) to multiply read-out channels at no extra
depth; run several small circuits in parallel rather than one large one, which multiplies
coefficient freedom linearly while avoiding the 2⁻ⁿ gradient concentration a wider register
pays; and make the encoding scales λⱼ trainable, turning support selection into learning
(at the cost of the exact predictability our theory relies on).

**Expanded.** Non-periodic encodings are the highest-value change for CFD specifically: the
circuit's basis is periodic, which suits wakes and vortex shedding but fits boundary layers
and exponential profiles poorly. Adaptive support — growing Ω during training using the
residual's high-mode content as a refinement indicator, a spectral analogue of adaptive
mesh refinement — would remove the circularity in our design rule. Beyond that: lid-driven
cavity at increasing Re, flow past a cylinder, and 3D.

**Implemented.** Near-term, the honest deployment is *classical*: our Fourier-feature PINN
captures most of the benefit at a fraction of the cost, and the frequency-matching analysis
is directly useful for choosing classical spectral features. The quantum path becomes
practical only once shot-noise-robust second-derivative estimators exist, which we identify
as the key enabling result to target.
