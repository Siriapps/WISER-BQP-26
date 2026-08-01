"""QAPINN: Quantum-Assisted Physics-Informed Neural Networks.

Public entry points are :mod:`qapinn.circuits` (the variational layer),
:mod:`qapinn.models` (PINN / QAPINN), :mod:`qapinn.pdes` (benchmarks) and
:mod:`qapinn.analysis` (Fourier / NTK / landscape / barren-plateau / XAI).
"""

from __future__ import annotations

import torch

__version__ = "0.1.0"


def set_precision(double: bool = True) -> None:
    """Set the global torch dtype.

    PINNs are trained in float64 throughout this study: the residual involves
    second derivatives, and float32 round-off is a meaningful fraction of the
    residual once the loss drops below ~1e-6.  Call this from every entry point
    rather than mutating global state at import time.
    """
    torch.set_default_dtype(torch.float64 if double else torch.float32)
