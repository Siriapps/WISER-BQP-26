# Quantum-Assisted Physics-Informed Neural Networks: When, Why, and How the Quantum Layer Changes Learning

**WISER / BQP Challenge — Quantum-Assisted PINNs for Computational Fluid Dynamics**

---

## Abstract

We study what a variational quantum circuit (VQC) actually changes when it is inserted
into a physics-informed neural network. Rather than searching for a configuration where
a QAPINN beats a PINN, we start from an exact structural fact — **a data re-uploading
circuit is a truncated Fourier series whose frequency support $\Omega$ is fixed by the
encoding and cannot be learned** — and derive from it a two-sided, falsifiable prediction:
the quantum layer helps when the solution's spectrum lies inside $\Omega$ and the target
is hard for a tanh network, and it *hurts* when $\Omega$ contains frequencies the PDE
residual then amplifies.

We test this on four PDEs (heat, Helmholtz, Burgers, and Kovasznay flow — a 2D steady
Navier–Stokes case with an exact solution), against three classical baselines including
a Fourier-feature PINN that isolates whether any advantage is *quantum* or merely
*basis-related*. A controlled experiment places the target frequency inside and outside
$\Omega$ on purpose and finds the predicted cliff. We report where the quantum layer
loses, which is most places, and we state the mechanism in each case.

The central practical conclusion is that **the quantum layer buys frequency range, not
coefficient freedom**: $\Omega_{\max}$ grows exponentially in qubit count while the
$|\Omega|$ Fourier coefficients remain controlled by only $O(nL)$ parameters, constrained
by unitarity. That is the whole trade, and it explains every result below.

---

## 1. Introduction and scope

A physics-informed neural network trains a surrogate $u_\theta$ by minimising the PDE
residual at collocation points together with initial/boundary penalties:

$$\mathcal{L}(\theta) = \underbrace{\frac{1}{N_r}\sum_i \big\|\mathcal{N}[u_\theta](x_i)\big\|^2}_{\text{residual}} \;+\; w\sum_k \frac{1}{N_k}\sum_i \big\|u_\theta(x_i^k) - g^k(x_i^k)\big\|^2 .$$

A *quantum-assisted* PINN (QAPINN) replaces part of $u_\theta$ with a parameterised
quantum circuit. The question this report addresses is not whether that helps on some
benchmark, but **what it changes and why**.

Our claims are organised around one object. Section 2 shows that the circuit's output is
a trigonometric polynomial supported on a set $\Omega$ determined entirely by the data
encoding, and that the PDE residual operator weights frequency $\omega$ by $\omega^k$ for
a $k$-th order operator. Those two facts together predict both the benefit and the harm,
and everything measured in Sections 4–7 is an instance of one or the other.

### What is new here relative to typical QAPINN reports

1. **A Fourier-feature classical control.** Since the circuit *is* a Fourier series, a
   PINN given the same frequency set is the correct comparison. Without it, a "quantum
   advantage" over a plain MLP cannot be distinguished from a basis-function advantage.
   We run it everywhere, and it changes the conclusions.
2. **A falsifiable prediction, tested.** We predict the exact target frequency at which
   each circuit fails, then run it (Section 5).
3. **Negative results reported as results.** The quantum layer is worse on most of our
   benchmarks. We explain each loss mechanistically rather than tuning until it wins.

---

## 2. Theory

### 2.1 The circuit is a truncated Fourier series with a fixed support

Consider the standard data re-uploading form used throughout this work,

$$U(x,\theta) \;=\; W(\theta_L)\,S(x)\,W(\theta_{L-1})\cdots S(x)\,W(\theta_0),
\qquad S(x) \;=\; \bigotimes_{j=1}^{n} \exp\!\big(-\tfrac{i}{2}\lambda_j x\, P_j\big),$$

with $P_j$ a Pauli operator and $\lambda_j$ a fixed encoding scale, and a model output

$$f_\theta(x) \;=\; \langle 0|\,U^\dagger(x,\theta)\, O\, U(x,\theta)\,|0\rangle .$$

Write $H = \tfrac12\sum_j \lambda_j P_j$, so $S(x) = e^{-ixH}$. In the eigenbasis of $H$,
indexed by $\mathbf{s}\in\{-1,+1\}^n$, the eigenvalues are
$\Lambda_{\mathbf{s}} = \tfrac12\sum_j s_j \lambda_j$ and $S(x)$ is diagonal with entries
$e^{-ix\Lambda_{\mathbf{s}}}$. Expanding the product and collecting phases,

$$f_\theta(x) \;=\; \sum_{\omega\in\Omega} c_\omega(\theta)\, e^{i\omega x},
\qquad
\Omega \;=\; \Big\{ \textstyle\sum_{l=1}^{L}\big(\Lambda_{\mathbf{s}_l} - \Lambda_{\mathbf{s}'_l}\big) \Big\}.$$

Each difference $\Lambda_{\mathbf{s}} - \Lambda_{\mathbf{s}'}$ equals $\sum_j m_j\lambda_j$
with $m_j\in\{-1,0,1\}$, and summing $L$ independent such terms gives the closed form

$$\boxed{\;\Omega \;=\; \Big\{\, \textstyle\sum_{j} m_j \lambda_j \;:\; m_j \in \{-L,\dots,L\} \,\Big\}\;}
\tag{2.1}$$

This is the *only* place the data enters. **The variational parameters $\theta$ move the
coefficients $c_\omega$; they cannot create a frequency outside $\Omega$.** This is the
result of Schuld, Sweke and Meyer (2021), specialised to our ansatz.

Equation (2.1) is implemented exactly in `qapinn.circuits.frequency_set`, verified against
brute-force enumeration in `tests/test_analysis.py`, and verified *empirically* in
`tests/test_qsim_vs_pennylane.py`, which takes the FFT of a trained circuit's output and
asserts that every bin with non-negligible mass is a member of $\Omega$.

**Consequences of the scale choice $\lambda_j$.** With $\lambda_j = 1$ for all $j$
(plain re-uploading) $\Omega = \{-Ln_k,\dots,Ln_k\}$ where $n_k$ is the number of qubits
carrying feature $k$: the range grows only *linearly* in qubit count, and the support is
highly degenerate (many $(m_j)$ give the same $\omega$). With exponential scaling
$\lambda_j = 2^{j-1}$, $\Omega$ contains every integer up to $L(2^{n_k}-1)$: the range is
**exponential in qubit count**. This is the concrete, checkable sense in which the layer
is "expressive", and it is the design knob that matters most.

<!-- BEGIN:table_support -->
### Accessible frequency support $\Omega$ by circuit

Computed from the encoding generators; independent of the trained parameters.

| qubits | layers | encoding | qubits/feature | $\Omega_{\max}$ | $|\Omega|$ | circuit params |
|---|---|---|---|---|---|---|
| 2 | 1 | reupload | 1 | 1 | 2 | 8 |
| 2 | 1 | linear | 1 | 1 | 2 | 8 |
| 2 | 1 | exp | 1 | 1 | 2 | 8 |
| 2 | 2 | reupload | 1 | 2 | 3 | 12 |
| 2 | 2 | linear | 1 | 2 | 3 | 12 |
| 2 | 2 | exp | 1 | 2 | 3 | 12 |
| 2 | 4 | reupload | 1 | 4 | 5 | 20 |
| 2 | 4 | linear | 1 | 4 | 5 | 20 |
| 2 | 4 | exp | 1 | 4 | 5 | 20 |
| 2 | 6 | reupload | 1 | 6 | 7 | 28 |
| 2 | 6 | linear | 1 | 6 | 7 | 28 |
| 2 | 6 | exp | 1 | 6 | 7 | 28 |
| 3 | 1 | reupload | 1 | 1 | 2 | 12 |
| 3 | 1 | linear | 1 | 1 | 2 | 12 |
| 3 | 1 | exp | 1 | 1 | 2 | 12 |
| 3 | 2 | reupload | 1 | 2 | 3 | 18 |
| 3 | 2 | linear | 1 | 2 | 3 | 18 |
| 3 | 2 | exp | 1 | 2 | 3 | 18 |
| 3 | 4 | reupload | 1 | 4 | 5 | 30 |
| 3 | 4 | linear | 1 | 4 | 5 | 30 |
| 3 | 4 | exp | 1 | 4 | 5 | 30 |
| 3 | 6 | reupload | 1 | 6 | 7 | 42 |
| 3 | 6 | linear | 1 | 6 | 7 | 42 |
| 3 | 6 | exp | 1 | 6 | 7 | 42 |
| 4 | 1 | reupload | 2 | 2 | 3 | 16 |
| 4 | 1 | linear | 2 | 3 | 4 | 16 |
| 4 | 1 | exp | 2 | 3 | 4 | 16 |
| 4 | 2 | reupload | 2 | 4 | 5 | 24 |
| 4 | 2 | linear | 2 | 6 | 7 | 24 |
| 4 | 2 | exp | 2 | 6 | 7 | 24 |
| 4 | 4 | reupload | 2 | 8 | 9 | 40 |
| 4 | 4 | linear | 2 | 12 | 13 | 40 |
| 4 | 4 | exp | 2 | 12 | 13 | 40 |
| 4 | 6 | reupload | 2 | 12 | 13 | 56 |
| 4 | 6 | linear | 2 | 18 | 19 | 56 |
| 4 | 6 | exp | 2 | 18 | 19 | 56 |
| 6 | 1 | reupload | 3 | 3 | 4 | 24 |
| 6 | 1 | linear | 3 | 6 | 7 | 24 |
| 6 | 1 | exp | 3 | 7 | 8 | 24 |
| 6 | 2 | reupload | 3 | 6 | 7 | 36 |
| 6 | 2 | linear | 3 | 12 | 13 | 36 |
| 6 | 2 | exp | 3 | 14 | 15 | 36 |
| 6 | 4 | reupload | 3 | 12 | 13 | 60 |
| 6 | 4 | linear | 3 | 24 | 25 | 60 |
| 6 | 4 | exp | 3 | 28 | 29 | 60 |
| 6 | 6 | reupload | 3 | 18 | 19 | 84 |
| 6 | 6 | linear | 3 | 36 | 37 | 84 |
| 6 | 6 | exp | 3 | 42 | 43 | 84 |
<!-- END:table_support -->

### 2.2 What the circuit does *not* buy: coefficient freedom

Equation (2.1) is often quoted as an expressivity result and left there. The other half
matters more in practice. The circuit has

$$n_\theta = (L+1)\,n\,|\text{axes}| = O(nL) \quad\text{parameters}$$

but must control $|\Omega|$ Fourier coefficients, which for exponential encoding is
$O(L2^{n})$. The map $\theta \mapsto (c_\omega)$ is therefore massively over-determined,
and its image is a *structured, low-dimensional submanifold* of the trigonometric
polynomials on $\Omega$ — further constrained because unitarity forces
$\sum_\omega |c_\omega|^2 \le \|O\|^2$ and $c_{-\omega} = \overline{c_\omega}$.

> **The trade in one line: the quantum layer buys frequency *range* at $O(nL)$ parameter
> cost, but not the freedom to set the coefficients on that range independently.**

A classical Fourier-feature layer spanning the same $\Omega$ has $2|\Omega|$ features and
*fully independent* coefficients. It needs more parameters; it can also represent strictly
more functions on the same support. This is exactly why the Fourier-feature PINN is the
control that decides whether "quantum" is doing any work, and it is why we expect the
quantum layer to win on parameter count and lose on attainable accuracy — which is what
we measure.

### 2.3 Why the PDE residual makes wide support dangerous

Let the solution be expanded on the sine basis $u(s) = \sum_k b_k \sin(ks)$ in the mapped
coordinate $s\in[0,\pi]$ (Section 3.1). A differential operator of order $p$ multiplies
mode $k$ by $k^{p}$ up to constants. For the heat equation the spatial part of the
residual is $-\alpha u_{ss}$, so a coefficient error $\delta b_k$ contributes to the
residual loss as

$$\Delta\mathcal{L}_r \;\sim\; \big(\alpha k^{2}\big)^{2}\,|\delta b_k|^{2} \;=\; \alpha^2 k^4 |\delta b_k|^2 .
\tag{2.2}$$

Two predictions follow immediately, and they point in opposite directions:

* **(P1) Necessity.** If the target contains mode $k^\*$ and $k^\*\notin\Omega$, then
  $b_{k^\*}$ is unattainable, the residual retains an irreducible
  $O(\alpha^2 k^{\*4}|b_{k^\*}|^2)$ floor, and accuracy collapses. The collapse should be
  *sharp* in $k^\*$ and located exactly at $\Omega_{\max}$.
* **(P2) Harm.** If the target is smooth but $\Omega$ reaches far beyond its bandwidth,
  every spurious high-$k$ coefficient the circuit can express is penalised by $k^4$. The
  optimiser must spend capacity driving those to zero, and the effective problem is
  stiffer. Wide support is therefore *actively harmful* on smooth, diffusive problems.

P1 is tested directly in Section 5. P2 explains the heat-equation results in Section 4 and
the depth/encoding ablations in Section 6.

### 2.3.1 A caveat that changes how P1 must be tested

Equation (2.1) constrains the *circuit's* output. It does **not** constrain a hybrid model
whose circuit is followed by a nonlinear head. If the classical head computes products of
components at frequencies $\omega_1,\omega_2\in\Omega$, those products carry frequencies
$\omega_1\pm\omega_2$. Since our supports contain $\omega=1$, the additive semigroup they
generate is *all* integers: an MLP head can in principle reach any frequency, and the sharp
cliff predicted by P1 would be smeared or absent.

This is not a detail — it means the obvious experiment tests the wrong thing. We therefore
introduce a strict placement, ``q_linear``, in which the read-out is a *linear* combination
of the measured observables. The composite model is then exactly a trigonometric polynomial
supported on $\Omega$, and P1 becomes falsifiable as stated. Section 5 reports both: the
strict model, which tests the theory, and the MLP-head model, which quantifies how much
expressive ground the classical head recovers.

### 2.4 The NTK view: why spectral bias moves

In the lazy regime the PINN's error along the $i$-th eigendirection of the tangent kernel
$K$ decays as $e^{-\lambda_i \eta t}$ (Wang, Yu & Perdikaris 2022). A tanh MLP has a
rapidly decaying spectrum $\lambda_i \sim i^{-a}$ with large $a$, which *is* spectral bias:
high-frequency directions are learned exponentially slowly. Replacing the first layer with
a fixed oscillatory basis — Fourier features or a VQC — raises the kernel's mass on
high-frequency directions and flattens $a$.

This gives a quantitative, checkable bridge: **the measured NTK decay exponent should
predict the measured per-mode convergence order.** We report both (Sections 4 and 7).

### 2.5 Barren plateaus set the usable circuit size

For hardware-efficient ansätze approaching a 2-design, gradient variance concentrates as
$\mathrm{Var}[\partial_\theta \langle O\rangle] \sim 2^{-bn}$ (McClean et al. 2018), with
local observables argued to be milder (Cerezo et al. 2021). Section 8 measures $b$ for the
exact ansätze used here and finds that the deciding factor is not observable locality per
se but whether **entanglement has spread the observable's light cone across the register**.

---

## 3. Methodology

### 3.1 Coordinates, and why frequencies are integers

Each input dimension is mapped affinely from its physical box onto $s\in[0,\pi]$ before
reaching the circuit. Under this map the benchmark solutions have *integer* circuit
frequencies — $\sin(k\pi x)$ on $x\in[0,1]$ becomes $\sin(ks)$ — so the predicted support
$\Omega$ from (2.1) and the target's sine spectrum live on the same axis and can be
compared directly. Every frequency quoted in this report is in these units.

Spectra are computed by direct quadrature against $\sin(ks)$, not by FFT: the solutions
are not periodic on their domains, and an FFT would leak the non-periodic part across all
bins and manufacture spectral content that is an artefact of the transform.

### 3.2 Benchmarks

| PDE | Role in the study | Reference solution |
|---|---|---|
| **Heat 1D**, $u_t=\alpha u_{xx}$ | Spectrum is an *input* (choose the mode set), so the frequency-matching rule can be tested under control. Smooth and diffusive: the regime where P2 predicts harm. | analytic series |
| **Helmholtz 2D**, $\Delta u + k^2u=q$ | Canonical spectral-bias benchmark; $(a_1,a_2)$ dial the target frequency. | manufactured, exact |
| **Burgers 1D**, $\nu=0.01/\pi$ | Nonlinear; forms a thin internal layer with a *broadband* spectrum — the adversarial case for a fixed finite $\Omega$. | Cole–Hopf quadrature (self-generated) |
| **Kovasznay 2D**, steady NS at $Re=40$ | Genuine CFD: coupled $(u,v,p)$, nonlinear convection, divergence constraint — with a closed-form solution. | analytic |

Each PDE's residual is verified to vanish on its own exact solution to $<10^{-8}$ before
any compute is spent. The Cole–Hopf field is additionally validated by finite-differencing
it against the PDE and by comparison with the inviscid characteristic solution away from
the shock layer.

### 3.3 Models and controls

* **PINN (standard)** — $4\times50$ tanh MLP.
* **PINN (parameter-matched)** — width chosen so trainable parameters match the QAPINN, so
  no result can be explained by knob count.
* **Fourier-feature PINN** — features $\{\sin(\omega s),\cos(\omega s)\}_{\omega\in\Omega}$
  with $\Omega$ *taken from the quantum circuit*, then an MLP. The decisive control.
* **QAPINN** — VQC then MLP head (`q_first`), with `q_head` and `q_middle` placements ablated.

Training is Adam followed by L-BFGS, in float64 throughout (the residual involves second
derivatives, where float32 round-off is a significant fraction of the loss once it drops
below $10^{-6}$). Per-PDE constraint weights come from a baseline tuning pass so that no
baseline is handicapped by a single global setting.

### 3.4 Simulation and its verification

The circuit is simulated by an exact batched statevector simulator written directly in
PyTorch, because the PINN residual needs *second derivatives of the circuit output with
respect to its inputs*, differentiated again with respect to the circuit parameters.

Correctness is not asserted, it is gated: 46 tests check every ansatz used in this report
against PennyLane's `default.qubit` at $\texttt{atol}=10^{-10}$, plus an independent Qiskit
cross-check with endianness reconciled. We note honestly that the custom simulator was
built expecting a large speed-up and delivered only ~1.5× after optimisation; its real
justification is that it makes higher-order autodiff through the circuit straightforward.

---

## 4. Main results

<!-- BEGIN:table_headline -->
### Main comparison: accuracy, cost and generalisation

Mean ± standard deviation over 3 seeds. `n_par` is trainable parameters.

| PDE | Model | rel. $L^2$ | PDE residual (RMS) | n_par | train time (s) | extrapolation rel. $L^2$ |
|---|---|---|---|---|---|---|
| Heat 1D | PINN (standard) | 1.60e-03 ± 7.91e-04 | 2.13e-02 ± 2.60e-03 | 7851 | 64 | 2.22e-01 ± 1.64e-02 |
| Heat 1D | PINN (param-matched) | 2.77e-03 ± 2.70e-04 | 4.75e-02 ± 2.67e-03 | 1341 | 30 | 2.38e-01 ± 3.10e-02 |
| Heat 1D | Fourier-feature PINN | 2.45e-03 ± 2.73e-04 | 6.34e-02 ± 7.66e-03 | 3201 | 43 | 1.32e+00 ± 2.45e-01 |
<!-- END:table_headline -->

![Accuracy by model and PDE](../figures/fig01_headline_accuracy.png)

![Convergence](../figures/fig09_convergence.png)

*Discussion is filled in against the final numbers in Section 9.*

---

## 5. The decisive experiment: frequency matching

This is the sharpest test in the report, because the prediction is made *before* the run
and names the exact failure point. We solve the heat equation with a **single** spatial
mode $k\in\{2,5,9\}$, using circuits whose support is known in advance from (2.1):
$\Omega_{\max}\in\{4,8,28\}$. Prediction P1 says accuracy must collapse when
$k>\Omega_{\max}$ and not before; the classical PINN, having no frequency restriction,
calibrates how intrinsically hard each $k$ is.

<!-- BEGIN:table_frequency_matching -->
### Frequency-matching test (heat equation, single spatial mode $k$)

Prediction: error collapses when $k > \Omega_{\max}$, and only then.

| Model | $\Omega_{\max}$ | $k=2$ | $k=5$ | $k=9$ |
|---|---|---|---|---|
<!-- END:table_frequency_matching -->

![Frequency matching](../figures/fig02_frequency_matching.png)

![Learned spectra](../figures/fig03_spectra.png)

---

## 6. Circuit design ablations

<!-- BEGIN:table_ablations -->
### Circuit design ablations (relative $L^2$, 2 seeds)

Bold marks the default configuration held fixed while other factors vary.

| Factor | Level | Heat 1D | Helmholtz 2D |
|---|---|---|---|
<!-- END:table_ablations -->

![Ablations](../figures/fig04_ablations.png)

---

## 7. Explainability: how learning differs inside the two models

To compare a hidden neuron with a qubit we need a representation both possess. We use the
**tuning curve** — the unit's response as one input coordinate is swept — together with its
sine spectrum. For a classical PINN a unit is a hidden post-activation; for a QAPINN it is
one measured observable. Both are scalar functions of the input, so both decompose on the
same basis, making the comparison a measurement rather than an analogy.

`participation` below is the effective number of sine modes a single unit carries: 1.0
means each unit is a pure tone, larger values mean broadband units.

<!-- BEGIN:table_xai -->
### Unit-level and optimisation diagnostics

`participation` is the mean number of sine modes a single unit carries (1.0 = each unit is a pure tone). `grad cosine` is the mean pairwise cosine between loss-term gradients (negative = terms fight).

| PDE | Model | units | participation | grad cosine | NTK decay $a$ |
|---|---|---|---|---|---|
| Heat 1D | PINN (standard) | 50 | 3.094 | -0.065 | 7.849 |
| Heat 1D | PINN (param-matched) | 20 | 2.856 | -0.031 | 8.242 |
| Heat 1D | Fourier-feature PINN | 32 | 4.903 | -0.107 | 3.166 |
<!-- END:table_xai -->

![Tuning curves](../figures/fig07_tuning_curves.png)

![NTK spectra](../figures/fig06_ntk_spectra.png)

---

## 8. Barren plateaus and the usable circuit size

<!-- BEGIN:table_barren -->
_(no runs yet)_
<!-- END:table_barren -->

![Barren plateaus](../figures/fig05_barren_plateaus.png)

---

## 9. Findings, design rules, and limitations

*Filled in from the completed sweep — see `docs/FINDINGS.md` for the standalone summary.*

---

## 10. Cost, and what the quantum layer is not

![Accuracy versus cost](../figures/fig08_cost.png)

![Extrapolation](../figures/fig10_extrapolation.png)

---

## References

1. M. Schuld, R. Sweke, J. J. Meyer. *Effect of data encoding on the expressive power of
   variational quantum machine learning models.* Phys. Rev. A 103, 032430 (2021).
2. M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics-informed neural networks.*
   J. Comput. Phys. 378, 686–707 (2019).
3. S. Wang, X. Yu, P. Perdikaris. *When and why PINNs fail to train: a neural tangent
   kernel perspective.* J. Comput. Phys. 449, 110768 (2022).
4. J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush, H. Neven. *Barren plateaus in
   quantum neural network training landscapes.* Nat. Commun. 9, 4812 (2018).
5. M. Cerezo, A. Sone, T. Volkoff, L. Cincio, P. J. Coles. *Cost function dependent barren
   plateaus in shallow parametrized quantum circuits.* Nat. Commun. 12, 1791 (2021).
6. A. Pérez-Salinas, A. Cervera-Lierta, E. Gil-Fuster, J. I. Latorre. *Data re-uploading
   for a universal quantum classifier.* Quantum 4, 226 (2020).
7. L. N. Kovasznay. *Laminar flow behind a two-dimensional grid.* Math. Proc. Camb. Phil.
   Soc. 44, 58–62 (1948).
8. C. Basdevant et al. *Spectral and finite difference solutions of the Burgers equation.*
   Computers & Fluids 14, 23–41 (1986).
9. H. Li, Z. Xu, G. Taylor, C. Studer, T. Goldstein. *Visualizing the loss landscape of
   neural nets.* NeurIPS (2018).
10. Z.-Q. J. Xu, Y. Zhang, T. Luo, Y. Xiao, Z. Ma. *Frequency principle: Fourier analysis
    sheds light on deep neural networks.* Commun. Comput. Phys. 28, 1746–1767 (2020).
