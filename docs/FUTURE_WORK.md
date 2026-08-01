# Recommendations for future research

Ordered by what would most change the conclusions of this study.

## 1. Break the coefficient bottleneck, not the frequency bottleneck

The central limitation identified here is that a data re-uploading circuit buys
*frequency range* at $O(nL)$ parameter cost but not *coefficient freedom*: it must control
$|\Omega|$ Fourier coefficients — up to $O(L2^{n})$ under exponential encoding — through a
low-dimensional, unitarity-constrained image. Every accuracy ceiling we measured traces
back to this, not to the support being too small.

Concrete directions:

- **Multiple measurement bases as independent coefficient channels.** Measuring
  $\{X_j, Y_j, Z_j\}$ rather than $Z_j$ alone multiplies the number of read-out functions
  sharing one state preparation, at no extra circuit depth. Does the attainable
  coefficient manifold grow proportionally, or is it still rank-limited?
- **Several small circuits in parallel instead of one large one.** $m$ independent
  4-qubit circuits give $m$ times the coefficient freedom with $m$ times the parameters
  and *no* barren-plateau penalty, whereas one $4m$-qubit circuit pays $2^{-4m}$. Our
  scaling data suggests the parallel arrangement dominates; it should be tested directly.
- **Trainable encoding scales $\lambda_j$.** We deliberately kept $\lambda_j$ fixed so
  that $\Omega$ stays exactly predictable. Making them trainable turns support selection
  into a learning problem — at the cost of the clean theory. Quantifying that trade
  (adaptive support vs analysability) is an open and practically important question.

## 2. Adaptive support: match $\Omega$ to the solution during training

Our design rule requires knowing the solution's spectrum in advance, which for a genuinely
unknown PDE solution is circular. A practical method would estimate the spectrum from the
current iterate and grow $\Omega$ accordingly — a spectral analogue of adaptive mesh
refinement. The residual's $\omega^{p}$ weighting gives a natural refinement indicator:
grow the support while the residual's high-mode content is still falling.

## 3. Non-periodic encodings for non-periodic solutions

The circuit's basis is periodic, which is why extrapolation outside the training box
behaves the way it does, and why the exponentially-varying $x$-direction of Kovasznay flow
is a poor fit. Encodings whose generators produce non-harmonic spectra — Chebyshev-like
maps, or a learned monotone warp $x \mapsto g(x)$ before a periodic encoding — would match
boundary-layer and exponential structure much better. This is probably the single highest
-value change for CFD specifically.

## 4. Hardware noise, which this study cannot speak to

Everything here is noiseless simulation. Shot noise makes the expectation values stochastic
with variance $\sim 1/N_{\text{shots}}$, and a PINN residual takes *second derivatives* of
those estimates — an operation that amplifies noise by roughly $1/h^2$ in any
finite-difference reading and degrades parameter-shift gradients correspondingly. We
expect this to be the dominant obstacle on real hardware, plausibly more damaging than
barren plateaus at these circuit sizes. Required work: a shot-noise model, then
error-mitigated gradient estimators, then real-device runs.

## 5. Larger and harder CFD

Kovasznay flow is real Navier–Stokes but laminar and closed-form. The natural next steps
are lid-driven cavity at increasing $Re$, flow past a cylinder (vortex shedding, where the
periodic basis should genuinely suit the wake), and 3D. Each needs a compute budget beyond
CPU simulation.

## 6. Beyond the lazy/NTK regime

Our NTK analysis assumes near-lazy training. QAPINNs with few parameters and large
learning rates plausibly leave that regime, where the kernel evolves during training.
Measuring NTK drift over training — and whether the quantum layer's kernel moves more or
less than a classical one's — would test how far the predictions in Section 2.4 can be
pushed.

## 7. Better statistics

We used 3 seeds for headline comparisons and 2 for ablations, which resolves large effects
but not small ones. Several ablation differences we report are within seed noise and are
labelled as such; distinguishing them needs ~10 seeds. Any future claim of a *modest*
quantum advantage should carry that level of statistics, since the seed-to-seed spread of
PINN training is routinely a factor of 2.

## 8. Methodological recommendation for the field

Report the Fourier-feature control. A data re-uploading QAPINN is a truncated Fourier
series; comparing it only against a plain MLP measures the value of an oscillatory basis,
not of quantum computation. It costs one extra baseline and changes the interpretation of
the result.
