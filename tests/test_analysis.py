"""Correctness tests for the analysis tooling.

Analysis bugs are the dangerous kind: they do not crash, they just produce a
plausible-looking figure that says the wrong thing.  Each function here is
checked against a case whose answer is known analytically.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from qapinn.analysis import fourier, landscape, ntk, xai
from qapinn.analysis.barren import fit_decay_rate, gradient_variance
from qapinn.circuits import CircuitConfig, frequency_set
from qapinn.metrics import relative_l2
from qapinn.models import PINN
from qapinn.pdes import Heat1D


# -- spectral ---------------------------------------------------------------


def test_sine_coefficients_recover_known_series():
    """A known sine series must be recovered with the right amplitudes."""
    n, k_max = 512, 12
    s = (np.arange(n) + 0.5) * np.pi / n
    values = 1.0 * np.sin(2 * s) - 0.5 * np.sin(7 * s)
    coeffs = fourier.sine_coefficients(values, k_max)
    expected = np.zeros(k_max)
    expected[1], expected[6] = 1.0, -0.5
    np.testing.assert_allclose(coeffs, expected, atol=1e-6)


def test_effective_bandwidth():
    spec = np.array([1.0, 0.5, 0.2, 1e-4, 1e-5])
    assert fourier.effective_bandwidth(spec, threshold=0.01) == 3
    assert fourier.effective_bandwidth(np.zeros(5)) == 0


def test_target_spectrum_matches_prescribed_heat_modes():
    """Heat1D is built from known modes, so its spectrum must peak exactly there."""
    pde = Heat1D(alpha=0.1, modes=(2, 5), amps=(1.0, 0.4))
    spec = fourier.target_spectrum(pde, dim=1, k_max=12, at={0: 0.0})  # at t=0
    peaks = np.argsort(spec)[-2:] + 1
    assert set(peaks.tolist()) == {2, 5}


@pytest.mark.parametrize(
    "cfg",
    [
        CircuitConfig(n_qubits=3, n_layers=2, encoding="reupload"),
        CircuitConfig(n_qubits=3, n_layers=2, encoding="linear"),
        CircuitConfig(n_qubits=3, n_layers=3, encoding="exp"),
        CircuitConfig(n_qubits=4, n_layers=1, encoding="exp"),
        CircuitConfig(n_qubits=4, n_layers=2, input_dim=2, encoding="linear"),
    ],
)
def test_frequency_set_matches_brute_force(cfg):
    """The occupancy-array construction must equal explicit enumeration."""
    lam = cfg.scales().astype(int)
    wires = cfg.wires_for_feature(0)
    L = cfg.n_encoding_blocks
    brute = {
        sum(m * lam[j] for m, j in zip(combo, wires))
        for combo in itertools.product(range(-L, L + 1), repeat=len(wires))
    }
    brute = sorted(f for f in brute if f >= 0)
    np.testing.assert_array_equal(frequency_set(cfg, 0).astype(int), np.array(brute))


def test_support_coverage_flags_unrepresentable_targets():
    pde = Heat1D(modes=(9,), amps=(1.0,))
    narrow = CircuitConfig(n_qubits=4, n_layers=2, input_dim=2)  # Omega_max = 4
    wide = CircuitConfig(n_qubits=6, n_layers=4, input_dim=2, encoding="exp")
    assert fourier.support_coverage(narrow, pde, "x")["fully_covered"] is False
    assert fourier.support_coverage(wide, pde, "x")["fully_covered"] is True


# -- XAI --------------------------------------------------------------------


def test_integrated_gradients_completeness():
    """IG attributions must sum to f(x) - f(baseline)."""
    pde = Heat1D()
    model = PINN(pde.bounds, pde.input_dim, pde.output_dim, width=16, depth=3)
    rng = np.random.default_rng(0)
    x = pde.sample_interior(8, rng)
    baseline = torch.zeros_like(x)
    attr = xai.integrated_gradients(model, x, baseline, steps=256)
    with torch.no_grad():
        delta = (model(x)[:, 0] - model(baseline)[:, 0]).numpy()
    np.testing.assert_allclose(attr.sum(axis=1), delta, rtol=1e-3, atol=1e-5)


def test_linear_cka_bounds():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(64, 8))
    assert xai.linear_cka(a, a) == pytest.approx(1.0, abs=1e-10)
    # Invariant to isotropic scaling and to rotation.
    q = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    assert xai.linear_cka(a, 3.7 * a @ q) == pytest.approx(1.0, abs=1e-8)
    b = rng.normal(size=(64, 5))
    assert 0.0 <= xai.linear_cka(a, b) <= 1.0


def test_unit_spectra_identify_pure_tones():
    """A unit that is a pure sin(k s) must report dominant frequency k."""
    n = 256
    s = (np.arange(n) + 0.5) * np.pi / n
    curves = np.stack([np.sin(3 * s), np.sin(7 * s)])
    np.testing.assert_array_equal(xai.dominant_frequency(curves, k_max=12), [3, 7])
    info = xai.frequency_specialisation(curves, k_max=12)
    # A single pure tone participates in ~1 mode.
    assert info["mean_participation"] < 1.2


def test_gradient_conflict_is_symmetric_and_bounded():
    pde = Heat1D()
    model = PINN(pde.bounds, pde.input_dim, pde.output_dim, width=16, depth=3)
    out = xai.gradient_conflict(model, pde, n_points=128)
    cosines = [v for k, v in out.items() if k.startswith("cos_")]
    assert cosines and all(-1.0 - 1e-9 <= c <= 1.0 + 1e-9 for c in cosines)


# -- NTK / landscape --------------------------------------------------------


def test_ntk_is_psd_and_symmetric():
    pde = Heat1D()
    model = PINN(pde.bounds, pde.input_dim, pde.output_dim, width=16, depth=3)
    data = ntk.compute_ntk(model, pde, n_samples=24)
    k = data["K_uu"]
    np.testing.assert_allclose(k, k.T, atol=1e-10)
    assert data["eig_uu"].min() > -1e-8  # Gram matrix: PSD up to round-off


def test_spectrum_stats_recovers_known_power_law():
    ev = np.arange(1, 201, dtype=float) ** -2.0
    stats = ntk.spectrum_stats(ev)
    assert stats["decay_exponent"] == pytest.approx(2.0, abs=0.05)


def test_kernel_target_alignment_is_maximal_for_eigenvector():
    v = np.zeros(6); v[0] = 1.0
    k = np.diag([5.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    aligned = ntk.kernel_target_alignment(k, v)
    other = ntk.kernel_target_alignment(k, np.ones(6) / np.sqrt(6))
    assert aligned > other


def test_hessian_spectrum_on_a_quadratic():
    """For loss = 0.5 * sum(c_i w_i^2) the Hessian eigenvalues are exactly c_i."""
    curvature = torch.tensor([9.0, 4.0, 1.0, 0.25])
    w = torch.nn.Parameter(torch.ones(4))
    model = torch.nn.Module()
    model.w = w
    out = landscape.hessian_spectrum(model, lambda: 0.5 * (curvature * model.w**2).sum(),
                                     k=4, n_iter=4)
    np.testing.assert_allclose(sorted(out["top_k"], reverse=True),
                               [9.0, 4.0, 1.0, 0.25], atol=1e-6)
    assert out["negative_fraction"] == 0.0


def test_loss_surface_restores_parameters():
    """The landscape scan must leave the model exactly as it found it."""
    pde = Heat1D()
    model = PINN(pde.bounds, pde.input_dim, pde.output_dim, width=8, depth=2)
    before = [p.detach().clone() for p in model.parameters()]
    landscape.loss_surface(model, lambda: model(pde.grid(5)[0]).pow(2).mean(), n_grid=3)
    for p, b in zip(model.parameters(), before):
        torch.testing.assert_close(p.detach(), b)


# -- barren plateaus --------------------------------------------------------


def _decay_rates(entangler: str, n_layers: int = 4, qubits=(2, 3, 4, 5, 6)) -> dict:
    rows = []
    for measurement in ("z0", "global_z"):
        for n in qubits:
            cfg = CircuitConfig(n_qubits=n, n_layers=n_layers, entangler=entangler,
                                measurement=measurement, encoding="reupload")
            rows.append({"n_qubits": n, "n_layers": n_layers, "measurement": measurement,
                         "var_mean": gradient_variance(cfg, n_repeats=40)["var_mean"]})
    return {m: fit_decay_rate(rows, m, n_layers) for m in ("z0", "global_z")}


def test_observable_locality_protects_only_without_entanglement():
    """Locality alone does not avoid the plateau -- the light cone decides.

    With a product ansatz, <Z_0> depends on one qubit and its gradient barely
    concentrates, while <Z^{ox n}> is a product of n factors and decays fast.
    Adding a ring entangler at depth 4 spreads the light cone over all n <= 6
    qubits, so the *local* observable concentrates just as fast as the global one.
    """
    unentangled = _decay_rates("none")
    entangled = _decay_rates("ring")

    assert unentangled["global_z"] > unentangled["z0"] + 0.5, (
        f"without entanglement a global observable must concentrate faster: {unentangled}")
    assert entangled["z0"] > unentangled["z0"] + 0.3, (
        f"entanglement must erode the locality protection: "
        f"{unentangled['z0']:.2f} -> {entangled['z0']:.2f}")
    # Once the light cone is saturated, locality no longer distinguishes them.
    assert abs(entangled["z0"] - entangled["global_z"]) < 0.4, entangled


# -- metrics ----------------------------------------------------------------


def test_relative_l2_gauge_removes_constant_offset():
    ref = torch.linspace(0, 1, 32).reshape(-1, 1)
    pred = ref + 5.0
    assert relative_l2(pred, ref) > 1.0
    assert relative_l2(pred, ref, gauge=True) < 1e-12
