"""Experiment grid definitions.

Ablations are **one-factor-at-a-time** around a default configuration rather than
a full cross product.  A full grid over {qubits, depth, encoding, entangler,
measurement, placement} is thousands of runs; the marginal effect of each factor
is what the design rules need, and OFAT gets that within a CPU budget while
leaving room for multiple seeds (error bars matter more here than interaction
terms nobody would have the statistics to resolve anyway).

Per-PDE training settings come from a baseline tuning pass (see the report's
reproducibility section): the constraint weight that a classical PINN needs
differs by problem, and using one global value would handicap some baselines.
"""

from __future__ import annotations

from copy import deepcopy

# Default quantum layer: 4 qubits, 4 re-uploading layers, ring CNOT, local Z.
DEFAULT_CIRCUIT = {
    "n_qubits": 4,
    "n_layers": 4,
    "encoding": "reupload",
    "entangler": "ring",
    "measurement": "local_z",
}

# Adam steps / L-BFGS iterations / constraint weight, per PDE.
PDE_TRAIN = {
    "heat1d": {"epochs_adam": 6000, "epochs_lbfgs": 120, "w_constraint": 20.0},
    "helmholtz2d": {"epochs_adam": 8000, "epochs_lbfgs": 150, "w_constraint": 100.0},
    "burgers1d": {"epochs_adam": 8000, "epochs_lbfgs": 150, "w_constraint": 20.0},
    "kovasznay": {"epochs_adam": 8000, "epochs_lbfgs": 150, "w_constraint": 20.0},
}
COMMON_TRAIN = {"n_collocation": 4000, "batch_size": 384, "n_constraint": 200,
                "eval_every": 500, "lbfgs_points": 1500}

HEADLINE_PDES = ["heat1d", "helmholtz2d", "burgers1d", "kovasznay"]
ABLATION_PDES = ["heat1d", "helmholtz2d"]


def _train_cfg(pde_name: str, scale: float = 1.0) -> dict:
    cfg = dict(COMMON_TRAIN)
    per = PDE_TRAIN[pde_name]
    cfg.update(per)
    if scale != 1.0:
        cfg["epochs_adam"] = int(cfg["epochs_adam"] * scale)
        cfg["epochs_lbfgs"] = int(cfg["epochs_lbfgs"] * scale)
    return cfg


def _cfg(name, pde_name, model, seeds, scale=1.0, pde_params=None, group="") -> list[dict]:
    return [
        {
            "name": name,
            "group": group,
            "seed": s,
            "pde": {"name": pde_name, "params": pde_params or {}},
            "model": deepcopy(model),
            "train": _train_cfg(pde_name, scale),
        }
        for s in seeds
    ]


def headline_configs(seeds=(0, 1, 2)) -> list[dict]:
    """Four models x four PDEs: the main comparison table."""
    out = []
    for pde in HEADLINE_PDES:
        qa = {"kind": "qapinn", "circuit": deepcopy(DEFAULT_CIRCUIT),
              "placement": "q_first", "width": 32, "depth": 2}
        out += _cfg(f"{pde}__qapinn_default", pde, qa, seeds, group="headline")
        out += _cfg(f"{pde}__pinn_standard", pde,
                    {"kind": "pinn", "width": 50, "depth": 4}, seeds, group="headline")
        # Same knob count as the QAPINN, so a win cannot be "more parameters".
        out += _cfg(f"{pde}__pinn_matched", pde,
                    {"kind": "pinn", "depth": 4,
                     "match_params_to": {"circuit": deepcopy(DEFAULT_CIRCUIT),
                                         "width": 32, "depth": 2}},
                    seeds, group="headline")
        # Same frequency set as the circuit, but classical: isolates whether any
        # advantage is quantum or merely Fourier.
        out += _cfg(f"{pde}__fourier_pinn", pde,
                    {"kind": "fourier_pinn", "circuit": deepcopy(DEFAULT_CIRCUIT),
                     "width": 32, "depth": 3}, seeds, group="headline")
    return out


def ablation_configs(seeds=(0, 1)) -> list[dict]:
    """One-factor-at-a-time sweeps around the default quantum layer."""
    out = []
    factors = {
        "n_qubits": [2, 3, 6],
        "n_layers": [1, 2, 6],
        "encoding": ["angle", "linear", "exp"],
        "entangler": ["none", "all2all", "brickwork"],
        "measurement": ["z0", "zz", "global_z"],
    }
    for pde in ABLATION_PDES:
        for factor, values in factors.items():
            for v in values:
                circuit = deepcopy(DEFAULT_CIRCUIT)
                circuit[factor] = v
                model = {"kind": "qapinn", "circuit": circuit,
                         "placement": "q_first", "width": 32, "depth": 2}
                out += _cfg(f"{pde}__abl_{factor}_{v}", pde, model, seeds,
                            scale=0.5, group=f"ablation_{factor}")
        for placement in ("q_head", "q_middle"):
            circuit = deepcopy(DEFAULT_CIRCUIT)
            circuit["input_dim"] = 2
            model = {"kind": "qapinn", "circuit": circuit,
                     "placement": placement, "width": 32, "depth": 2}
            out += _cfg(f"{pde}__abl_placement_{placement}", pde, model, seeds,
                        scale=0.5, group="ablation_placement")
    return out


def frequency_matching_configs(seeds=(0, 1)) -> list[dict]:
    """The controlled test of the frequency-matching design rule.

    Heat 1D with a *single* spatial mode k, run against circuits whose accessible
    support Omega_max is known in advance.  With 4 qubits and 2 input features
    there are 2 qubits per feature, so re-uploading gives Omega_max = 2L; the
    exponentially-scaled 6-qubit circuit (3 qubits/feature, lambda = 1,2,4)
    reaches Omega_max = 7L.

    The prediction is sharp and falsifiable: accuracy should collapse exactly when
    k > Omega_max, and not before.
    """
    circuits = {
        # name: (circuit overrides, Omega_max for the spatial feature)
        "omega4": ({"n_qubits": 4, "n_layers": 2, "encoding": "reupload"}, 4),
        "omega8": ({"n_qubits": 4, "n_layers": 4, "encoding": "reupload"}, 8),
        "omega28": ({"n_qubits": 6, "n_layers": 4, "encoding": "exp"}, 28),
    }
    out = []
    for k in (2, 5, 9):
        for cname, (overrides, _) in circuits.items():
            circuit = deepcopy(DEFAULT_CIRCUIT)
            circuit.update(overrides)
            model = {"kind": "qapinn", "circuit": circuit,
                     "placement": "q_first", "width": 32, "depth": 2}
            out += _cfg(f"freqmatch__k{k}__{cname}", "heat1d", model, seeds,
                        scale=0.5, pde_params={"modes": [k], "amps": [1.0]},
                        group="frequency_matching")
        # Classical reference at the same target frequency, so the difficulty of
        # each k is calibrated against a model with no frequency restriction.
        out += _cfg(f"freqmatch__k{k}__pinn", "heat1d",
                    {"kind": "pinn", "width": 50, "depth": 4}, seeds,
                    scale=0.5, pde_params={"modes": [k], "amps": [1.0]},
                    group="frequency_matching")
    return out


def frequency_matching_strict_configs(seeds=(0, 1)) -> list[dict]:
    """The *clean* test of the frequency-support prediction, with a linear read-out.

    ``q_first`` puts a tanh MLP after the circuit, and that head is not innocent:
    products of components at frequencies in Omega generate sums and differences,
    so the composite model can express frequencies the circuit alone cannot.  Using
    it to test a claim about Omega would let the classical head escape the very
    restriction under test.

    With ``q_linear`` the read-out is a linear combination of the measured
    observables, so the composite is exactly a trigonometric polynomial supported
    on Omega and the prediction becomes sharp: accuracy must collapse for k >
    Omega_max, and only there.
    """
    circuits = {
        "omega4": {"n_qubits": 4, "n_layers": 2, "encoding": "reupload"},
        "omega8": {"n_qubits": 4, "n_layers": 4, "encoding": "reupload"},
        "omega28": {"n_qubits": 6, "n_layers": 4, "encoding": "exp"},
    }
    out = []
    for k in (2, 5, 9):
        for cname, overrides in circuits.items():
            circuit = deepcopy(DEFAULT_CIRCUIT)
            circuit.update(overrides)
            model = {"kind": "qapinn", "circuit": circuit, "placement": "q_linear"}
            out += _cfg(f"freqstrict__k{k}__{cname}", "heat1d", model, seeds,
                        scale=0.5, pde_params={"modes": [k], "amps": [1.0]},
                        group="frequency_matching_strict")
    return out


def all_configs() -> list[dict]:
    # Frequency matching first: it is the study's decisive, falsifiable test, so it
    # should land early rather than after several hours of ablations. Headline
    # comparisons next, then the one-factor sweeps.
    return (frequency_matching_strict_configs() + frequency_matching_configs()
            + headline_configs() + ablation_configs())


SUITES = {
    "headline": headline_configs,
    "ablation": ablation_configs,
    "freqmatch": frequency_matching_configs,
    "freqstrict": frequency_matching_strict_configs,
    "all": all_configs,
    "smoke": lambda: [
        c for c in headline_configs(seeds=(0,))
        if c["name"].startswith("heat1d")
    ],
}
