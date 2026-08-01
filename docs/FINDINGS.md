# Summary of key findings

All numbers are means over seeds from `results/`. Regenerate with
`python experiments/make_tables.py`.

---

## 1. The quantum layer's effect is a statement about frequency support

A data re-uploading circuit is exactly a truncated Fourier series

$$f_\theta(x) = \sum_{\omega\in\Omega} c_\omega(\theta)e^{i\omega x},\qquad
\Omega = \Big\{\textstyle\sum_j m_j\lambda_j : m_j\in\{-L,\dots,L\}\Big\}$$

with $\Omega$ fixed by the *encoding* and untouchable by training. We compute $\Omega$ in
closed form, verify it against brute-force enumeration, and verify empirically that a
trained circuit's FFT lives inside it. Every design choice — qubits, depth, encoding scale,
entanglement, measurement — is a statement about $\Omega$ or about the coefficient map.

## 2. Excess frequency support is actively harmful (predicted, confirmed)

Holding the target fixed at the easiest mode ($k=2$ heat equation) and widening the support
*alone*:

| support | $\Omega_{\max}=4$ | $\Omega_{\max}=8$ | $\Omega_{\max}=28$ |
|---|---|---|---|
| rel. $L^2$ | 0.13 | 0.12 | **0.93** |
| parameters | 29 | 45 | 67 |

The widest-support model is also the largest and performs ~8× worse on an easier target, so
this is not a capacity limit. It is the $\omega^{2p}$ weighting of the residual: a PDE of
order $p$ multiplies mode $\omega$ by $\omega^p$, so the loss charges $\omega^{2p}$ for every
spurious high-frequency coefficient the circuit can express.

*Caveat stated plainly:* the $\Omega_{\max}=28$ circuit uses 6 qubits rather than 4, so
excess-support harm and gradient concentration both push the same direction in that column.

## 3. Being inside the support is necessary but far from sufficient (predicted, **refuted**)

We predicted a sharp accuracy cliff exactly at $\Omega_{\max}$. It does not happen. At
$k=5$, the $\Omega_{\max}=8$ circuit — which *can* represent $\sin(5s)$ — fails as
completely as the $\Omega_{\max}=4$ circuit which cannot:

| | $k=2$ | $k=5$ | $k=9$ |
|---|---|---|---|
| $\Omega_{\max}=4$ | 0.13 | 1.01 | 1.30 |
| $\Omega_{\max}=8$ | 0.12 | **1.07** ← inside support, still fails | — |

Relative $L^2\approx 1$ means "no better than predicting zero".

**This is the study's most useful negative result.** The usual invocation of the data
re-uploading theorem treats $\Omega$ as the expressivity budget and predicts the wrong
failure point. What actually binds is the **coefficient map**: $O(nL)$ parameters must steer
up to $O(L2^{n})$ Fourier coefficients through a low-dimensional, unitarity-constrained
image. The circuit can express the target; it cannot be optimised onto it.

## 4. The quantum layer buys range, not freedom

The one-line summary of the whole study, and the explanation for every result above:

> $\Omega_{\max}$ grows *exponentially* in qubit count from only $O(nL)$ parameters — but the
> coefficients on that range are not independently settable. A classical Fourier-feature
> layer spans the same $\Omega$ with fully independent coefficients: more parameters,
> strictly more representable functions.

## 5. On smooth diffusive problems the quantum layer simply loses

Heat equation, mean over 3 seeds:

| model | rel. $L^2$ | parameters | train time |
|---|---|---|---|
| PINN (standard) | 1.6e−3 | 7851 | 64 s |
| PINN (param-matched) | 2.8e−3 | 1341 | 30 s |
| Fourier-feature PINN | 2.4e−3 | 3201 | 43 s |
| **QAPINN** | **7.1e−2** | 1289 | 894 s |

44× worse than a standard PINN, 25× worse than a PINN with the *same* parameter count, at
14× the training cost. The QAPINN is the most parameter-efficient model here and cannot
convert that into accuracy — parameter efficiency is real, accuracy efficiency is not.

## 6. The benefit that does exist is the basis, not the quantum layer

On Helmholtz — the high-frequency problem where an oscillatory basis should help — the
classical Fourier-feature PINN reaches 4.5e−3 to 9.8e−3 against 4.3e−2 for a standard PINN:
a 5–10× gain from having the right basis functions, at classical cost.

This is exactly why that control is essential. A QAPINN compared only against a plain MLP
would have looked like a quantum success on this problem; compared against a classical model
given *the circuit's own frequency set*, the quantum layer has nothing left to explain.

## 7. Entanglement, not observable locality, governs barren plateaus

Fitted $b$ in $\mathrm{Var}[\partial_\theta\langle O\rangle]\sim 2^{-bn}$ over $n=2\dots7$:

| observable | entangler | $b$ |
|---|---|---|
| local $Z_0$ | none | **0.33** |
| local $Z_0$ | all-to-all | 0.88 |
| local $Z_0$ | ring CNOT | 1.08 |
| global $Z^{\otimes n}$ | ring CNOT | 1.10 |
| global $Z^{\otimes n}$ | none | **1.71** |

The textbook guidance "use local observables to avoid barren plateaus" is incomplete. A local
observable is protected only while entanglement has not yet spread its light cone across the
register; a ring entangler at depth 4 saturates that for all $n\le 7$, after which local and
global observables concentrate at the same rate.

## 8. A methodological point for the field

Report the Fourier-feature control. A data re-uploading QAPINN *is* a truncated Fourier
series, so comparing it only against a plain MLP measures the value of an oscillatory basis,
not of quantum computation. It costs one extra baseline and changes the interpretation.

---

## What would change these conclusions

The binding constraint we identify is coefficient freedom, so the interventions worth trying
are the ones that widen the coefficient image rather than the frequency range: multiple
measurement bases, many small circuits in parallel instead of one large one, and trainable
encoding scales. See [`FUTURE_WORK.md`](FUTURE_WORK.md).
