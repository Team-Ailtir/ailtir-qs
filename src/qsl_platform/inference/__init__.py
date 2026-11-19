"""Bayesian inversion with explicit scientific assumptions."""

from qsl_platform.inference.discrete import (
    DiscreteInversionResult,
    DiscreteTargetPrior,
    GaussianNuisancePrior,
    InversionAssumptions,
    PosteriorMarginal,
    invert_point_anomalous_mass,
)

__all__ = [
    "DiscreteInversionResult",
    "DiscreteTargetPrior",
    "GaussianNuisancePrior",
    "InversionAssumptions",
    "PosteriorMarginal",
    "invert_point_anomalous_mass",
]
