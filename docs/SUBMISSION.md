# Google Form — submission answers

All numbers below come from completed runs in `results/`. Regenerate with
`python experiments/make_tables.py`.

---

## Team member roles / primary contribution

*(Individual participant — insert your name.)*

**[Your name] — sole participant.** Responsible for the project end to end: research and
literature grounding; mathematical modelling (deriving the circuit's Fourier support in
closed form, and the residual's frequency-weighting argument); software engineering (an
exact differentiable statevector simulator in PyTorch, a four-PDE benchmark suite, and a
reproducible experiment harness); data analysis (spectral, neural-tangent-kernel,
loss-landscape, barren-plateau and explainability diagnostics); verification and testing;
and all writing, figure design and presentation development.

---

## Project Title

**Frequency Is the Whole Story: When a Quantum Layer Helps a Physics-Informed Neural
Network, and Why It Usually Does Not**

---

## Project Summary (≤250 words)

Quantum-Assisted Physics-Informed Neural Networks (QAPINNs) replace part of a PINN with a
variational quantum circuit. We asked not whether a QAPINN can be tuned to win, but what
the quantum layer structurally changes.

We start from an exact fact: a data re-uploading circuit is a truncated Fourier series
whose frequency support Ω is fixed by the encoding and cannot be learned. We derive Ω in
closed form and verify it numerically. Separately, a PDE residual of order p weights
frequency ω by ω^p. Together these predict that the circuit helps only when the solution's
spectrum sits inside Ω, and *hurts* when Ω extends past it.

We tested four PDEs (heat, Helmholtz, Burgers, Kovasznay flow — 2D steady Navier–Stokes)
against three classical baselines, including a Fourier-feature PINN given the circuit's own
frequency set. That control is essential and usually omitted: since the circuit *is* a
Fourier series, comparing only against a plain MLP cannot separate a quantum effect from a
basis effect.

Findings. The harm prediction is confirmed: at a fixed target, widening Ω alone (29→67
parameters) worsened error from 0.13 to 0.93. The representability prediction is
**refuted** — a circuit whose support contains the target failed exactly as badly as one
whose support did not (1.07 vs 1.01). What binds is not frequency support but the
coefficient map: O(nL) parameters cannot steer O(L·2ⁿ) coefficients through a
unitarity-constrained image. On the heat equation the QAPINN was 44× worse than a PINN at
14× the cost. Gradient concentration was set by entanglement spreading the observable's
light cone, not by observable locality.

*(≈248 words)*

---

## Describe your team's proposed solution and what makes it stand out

Our contribution is a **design methodology, the mathematics behind it, and an honest
account of where that mathematics stops working** — not another architecture claimed to win.

The core is a frequency-matching analysis. We prove the accessible support is
Ω = {Σⱼ mⱼλⱼ : mⱼ ∈ {−L…L}}, computable before training from the encoding scales and
re-uploading depth alone. Circuit design then becomes an explicit spectral question, and
every knob — encoding, qubit count, depth, entanglement, measurement — enters as a
statement about Ω or about the coefficient map.

Four things make this stand out:

1. **We designed an experiment that could refute us, and it did.** We predicted a sharp
   accuracy cliff exactly at Ω_max, built heat problems whose spectrum we control, and
   used a strict *linear* read-out so the model was genuinely band-limited (an MLP head
   generates harmonics and would have let the network escape the restriction under test).
   No cliff appeared: a circuit that *could* represent the target failed just as completely
   as one that could not. We report that refutation as our headline result, because it
   shows the standard way of invoking the data re-uploading theorem — as an expressivity
   budget — predicts the wrong failure point.
2. **The control that decides the question.** Every comparison includes a classical
   Fourier-feature PINN given the circuit's own frequency set, isolating "quantum" from
   "oscillatory basis". On Helmholtz that control reaches 4.5e−3 against 4.3e−2 for a plain
   PINN — the basis was doing the work, not the quantum layer.
3. **A sharp statement of the real trade-off.** The quantum layer buys frequency *range*
   (Ω_max exponential in qubits) at O(nL) parameters, but *not* coefficient freedom. That
   single sentence explains every result we measured.
4. **Verification as a gate, not a footnote.** Every ansatz is checked against PennyLane to
   1e−10 and cross-checked against Qiskit; every PDE residual is verified to vanish on its
   own exact solution before any compute is spent.

---

## Limitations encountered

**Technical / compute.** 4 CPU cores, no GPU. A QAPINN run cost ~900 s against ~60 s for a
classical PINN (≈14×), capping the study at 2–6 qubits and 2–3 seeds. Ablation differences
smaller than the seed spread are labelled as such rather than interpreted, and the full
ablation grid did not finish within the available time — the report marks those cells
explicitly instead of quietly showing fewer bars.

**A confound we could not fully separate.** Our widest-support circuit also uses 6 qubits
rather than 4, so excess-support harm and gradient concentration push the same way in that
comparison. We state this rather than claiming a clean attribution.

**Simulation only.** Noiseless statevector throughout, so we can say nothing empirical about
hardware. We expect shot noise to be the dominant practical obstacle — possibly more than
barren plateaus at these sizes — because the PINN residual takes *second* derivatives of
expectation values, which amplifies estimator noise sharply.

**Methodological.** The design rule needs the solution's spectrum, which for a genuinely
unknown solution is partly circular; we mitigate with manufactured problems where the
spectrum is known. The NTK analysis assumes near-lazy training, which small QAPINNs may
violate.

**An engineering assumption that proved wrong.** We wrote a custom PyTorch statevector
simulator expecting a large speed-up over PennyLane; after optimisation it delivered only
~1.5×, because at these register sizes the cost is autograd graph overhead, not linear
algebra. We kept it for clean higher-order differentiation but report that the original
justification did not hold.

**Scope.** Kovasznay flow is genuine Navier–Stokes but laminar with a closed-form solution;
we did not reach turbulent or 3D CFD.

---

## How the project could be tested, improved, expanded, or implemented

**Tested.** The repository is a reproducible artifact: `pytest tests/` runs the full
correctness gate (simulator vs PennyLane and Qiskit, PDE residuals against exact solutions,
analysis functions against analytically known answers), and
`python experiments/run_suite.py --suite all` regenerates every number. Each run emits a
self-describing JSON record, so all figures and tables rebuild without retraining, and an
interrupted sweep resumes where it stopped. Independent verification needs no special
hardware.

**Improved.** Our own results say the binding constraint is coefficient freedom, not
frequency range, so that is where effort belongs: measure multiple bases (X, Y, Z) to
multiply read-out channels at no extra depth; run several small circuits in parallel rather
than one large one, multiplying coefficient freedom linearly while avoiding the 2⁻ⁿ
gradient concentration a wider register pays; and make the encoding scales λⱼ trainable,
turning support selection into learning — at the cost of the exact predictability the
theory relies on.

**Expanded.** Non-periodic encodings are the highest-value change for CFD specifically: the
circuit's basis is periodic, which suits wakes and vortex shedding but fits boundary layers
and exponential profiles poorly. Adaptive support — growing Ω during training using the
residual's high-mode content as a refinement indicator, a spectral analogue of adaptive
mesh refinement — would remove the circularity in the design rule. Beyond that: lid-driven
cavity at increasing Re, flow past a cylinder, and 3D.

**Implemented.** Near-term, the honest deployment is *classical*: our Fourier-feature PINN
captured the available benefit at a fraction of the cost, and the frequency-matching
analysis is directly useful for choosing classical spectral features. The quantum path
becomes practical only once shot-noise-robust second-derivative estimators exist, which we
identify as the key enabling result to target.
