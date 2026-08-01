"""PDE benchmarks used in the QAPINN study."""

from .base import PDEProblem, grad
from .burgers import Burgers1D
from .heat import Heat1D
from .helmholtz import Helmholtz2D
from .kovasznay import Kovasznay2D

#: name -> constructor, for building problems from config files
REGISTRY = {
    "heat1d": Heat1D,
    "helmholtz2d": Helmholtz2D,
    "burgers1d": Burgers1D,
    "kovasznay": Kovasznay2D,
}


def make_pde(name: str, **kwargs) -> PDEProblem:
    if name not in REGISTRY:
        raise KeyError(f"unknown pde {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)


__all__ = [
    "PDEProblem",
    "grad",
    "Heat1D",
    "Helmholtz2D",
    "Burgers1D",
    "Kovasznay2D",
    "REGISTRY",
    "make_pde",
]
