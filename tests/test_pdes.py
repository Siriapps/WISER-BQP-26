"""Verify each PDE definition against its own reference solution.

A sign error or a missing coefficient in a residual is invisible during training
(the loss still goes down, it just converges to the wrong function), so these
checks run before any compute is spent on the sweep.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qapinn.pdes import Burgers1D, Heat1D, Helmholtz2D, Kovasznay2D, make_pde


@pytest.mark.parametrize(
    "pde",
    [
        Heat1D(alpha=0.1, modes=(1, 4), amps=(1.0, 0.5)),
        Heat1D(alpha=0.05, modes=(2,), amps=(1.0,)),
        Helmholtz2D(a1=1.0, a2=4.0),
        Helmholtz2D(a1=3.0, a2=3.0, k=2.0),
        Kovasznay2D(re=40.0),
    ],
    ids=lambda p: f"{p.name}",
)
def test_residual_vanishes_on_exact_solution(pde):
    """The analytic solution must drive the residual to ~machine precision."""
    rng = np.random.default_rng(0)
    x = pde.sample_interior(400, rng)
    res = pde.residual(pde.exact, x)
    assert res.shape == (400, pde.n_equations)
    assert res.abs().max().item() < 1e-8, f"max residual {res.abs().max().item():.3e}"


@pytest.mark.parametrize(
    "pde",
    [Heat1D(), Helmholtz2D(), Kovasznay2D(), Burgers1D()],
    ids=lambda p: p.name,
)
def test_constraints_are_consistent_with_exact(pde):
    """Every boundary/initial target must agree with the reference solution."""
    rng = np.random.default_rng(1)
    for name, (pts, target) in pde.constraints(200, rng).items():
        assert pts.shape[1] == pde.input_dim
        assert target.shape[0] == pts.shape[0]
        ref = pde.exact(pts)
        # Constraints on a single field (Dirichlet u=0) carry one column.
        ref = ref[:, : target.shape[1]]
        assert torch.allclose(target, ref, atol=1e-6), f"{pde.name}/{name} disagrees with exact()"


def test_kovasznay_is_divergence_free():
    pde = Kovasznay2D(re=40.0)
    rng = np.random.default_rng(2)
    x = pde.sample_interior(300, rng).requires_grad_(True)
    out = pde.exact(x)
    div = (
        torch.autograd.grad(out[:, 0:1], x, torch.ones_like(out[:, 0:1]), create_graph=True)[0][:, 0]
        + torch.autograd.grad(out[:, 1:2], x, torch.ones_like(out[:, 1:2]), create_graph=True)[0][:, 1]
    )
    assert div.abs().max().item() < 1e-9


# -- Burgers: the Cole-Hopf quadrature is validated independently -----------


def test_burgers_initial_condition():
    pde = Burgers1D()
    x = torch.stack([torch.zeros(50), torch.linspace(-0.98, 0.98, 50)], dim=1)
    u = pde.exact(x)
    np.testing.assert_allclose(u[:, 0].numpy(), -np.sin(np.pi * x[:, 1].numpy()), atol=1e-12)


def test_burgers_boundary_conditions():
    """Odd periodic initial data forces u(+-1, t) = 0 for all t."""
    pde = Burgers1D()
    t = torch.linspace(0.0, 1.0, 21)
    for xb in (-1.0, 1.0):
        pts = torch.stack([t, torch.full_like(t, xb)], dim=1)
        assert pde.exact(pts).abs().max().item() < 1e-8


def test_burgers_cole_hopf_satisfies_pde_by_finite_differences():
    """Independent check: finite-difference the produced field and test the PDE.

    This validates the quadrature itself, not just its endpoints.  Points very
    close to the internal layer at x=0 are excluded because centred differences
    there are dominated by truncation error, not by any error in the solution.
    """
    pde = Burgers1D()
    h, dt = 2e-3, 2e-3
    xs = np.concatenate([np.linspace(-0.9, -0.15, 12), np.linspace(0.15, 0.9, 12)])
    ts = np.array([0.25, 0.5, 0.9])
    tt, xx = np.meshgrid(ts, xs, indexing="ij")
    tt, xx = tt.ravel(), xx.ravel()

    def u_at(t, x):
        return pde._cole_hopf(np.asarray(t, dtype=float), np.asarray(x, dtype=float))

    u = u_at(tt, xx)
    u_t = (u_at(tt + dt, xx) - u_at(tt - dt, xx)) / (2 * dt)
    up, um = u_at(tt, xx + h), u_at(tt, xx - h)
    u_x = (up - um) / (2 * h)
    u_xx = (up - 2 * u + um) / h**2

    residual = u_t + u * u_x - pde.nu * u_xx
    scale = np.maximum(np.abs(u_t) + np.abs(u * u_x), 1.0)
    rel = np.abs(residual) / scale
    assert rel.max() < 5e-3, f"max relative Cole-Hopf residual {rel.max():.3e}"


def test_burgers_develops_steep_layer():
    """The internal layer must steepen past the inviscid catastrophe time.

    For u0 = -sin(pi x) the inviscid gradient blows up at t = 1/pi ~ 0.318.
    Viscosity arrests that, so |u_x(0,t)| rises steeply through t ~ 0.5 and then
    *decays* as the layer diffuses -- the peak is interior, not at t = 1.
    """
    pde = Burgers1D()
    h = 1e-4
    slope = lambda t: abs(np.diff(pde._cole_hopf(np.array([t, t]), np.array([-h, h])))[0] / (2 * h))  # noqa: E731

    assert slope(0.1) < slope(0.3) < slope(0.5), "layer must steepen before t=1/pi"
    assert slope(0.5) > 100.0, "viscous layer should be steep by t=0.5"
    assert slope(1.0) < slope(0.5), "layer should diffuse after the catastrophe time"


def test_burgers_matches_inviscid_characteristics_away_from_layer():
    """Independent cross-check of the quadrature against a different method.

    Away from the internal layer the viscous term is negligible, so the solution
    is given by the characteristic relation u = -sin(pi (x - u t)), solved here by
    fixed-point iteration.  Agreement there validates the Cole-Hopf implementation
    against a completely separate derivation.
    """
    pde = Burgers1D()
    t = 0.1
    xs = np.array([-0.6, -0.4, -0.2, -0.05, 0.05, 0.2, 0.4, 0.6])
    ref = np.zeros_like(xs)
    for _ in range(500):
        ref = -np.sin(np.pi * (xs - ref * t))
    got = pde._cole_hopf(np.full_like(xs, t), xs)
    np.testing.assert_allclose(got, ref, atol=6e-3)


def test_registry_round_trip():
    for name in ("heat1d", "helmholtz2d", "burgers1d", "kovasznay"):
        pde = make_pde(name)
        assert pde.name == name
        assert isinstance(pde.summary(), dict)
