"""Analytic gravity reference models in a local east-north-down frame."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi, sqrt
from typing import Final

GRAVITATIONAL_CONSTANT_M3_KG_S2: Final = 6.67430e-11


@dataclass(frozen=True, slots=True)
class ObservationPoint:
    """Observation coordinates in metres in a local east-north-down frame."""

    east_m: float
    north_m: float
    down_m: float = 0.0

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.east_m, self.north_m, self.down_m)):
            raise ValueError("observation coordinates must be finite SI values")


@dataclass(frozen=True, slots=True)
class SphereDensityContrast:
    """Uniform spherical density contrast entirely below the reference surface."""

    center_east_m: float
    center_north_m: float
    center_down_m: float
    radius_m: float
    density_contrast_kg_m3: float

    def __post_init__(self) -> None:
        values = (
            self.center_east_m,
            self.center_north_m,
            self.center_down_m,
            self.radius_m,
            self.density_contrast_kg_m3,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("sphere parameters must be finite SI values")
        if self.radius_m <= 0.0:
            raise ValueError("sphere radius must be positive")
        if self.center_down_m <= self.radius_m:
            raise ValueError("the spherical target must lie entirely below the reference surface")
        if self.density_contrast_kg_m3 == 0.0:
            raise ValueError("density contrast must be non-zero")

    @property
    def anomalous_mass_kg(self) -> float:
        """Return target volume multiplied by its density contrast."""

        return (4.0 / 3.0) * pi * self.radius_m**3 * self.density_contrast_kg_m3


@dataclass(frozen=True, slots=True)
class PointAnomalousMass:
    """Subsurface point anomalous mass in a local east-north-down frame."""

    center_east_m: float
    center_north_m: float
    center_down_m: float
    anomalous_mass_kg: float

    def __post_init__(self) -> None:
        values = (
            self.center_east_m,
            self.center_north_m,
            self.center_down_m,
            self.anomalous_mass_kg,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("point-anomalous-mass parameters must be finite SI values")
        if self.center_down_m <= 0.0:
            raise ValueError("point anomalous mass must lie below the reference surface")
        if self.anomalous_mass_kg == 0.0:
            raise ValueError("point anomalous mass must be non-zero")


@dataclass(frozen=True, slots=True)
class HorizontalCylinderDensityContrast:
    """Uniform infinite horizontal cylinder entirely below the reference surface."""

    center_east_m: float
    center_north_m: float
    center_down_m: float
    radius_m: float
    axis_east: float
    axis_north: float
    density_contrast_kg_m3: float

    def __post_init__(self) -> None:
        values = (
            self.center_east_m,
            self.center_north_m,
            self.center_down_m,
            self.radius_m,
            self.axis_east,
            self.axis_north,
            self.density_contrast_kg_m3,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("horizontal-cylinder parameters must be finite SI values")
        if self.radius_m <= 0.0:
            raise ValueError("horizontal-cylinder radius must be positive")
        if self.center_down_m <= self.radius_m:
            raise ValueError("the cylindrical target must lie entirely below the reference surface")
        axis_norm = sqrt(self.axis_east**2 + self.axis_north**2)
        if not 1.0 - 1e-12 <= axis_norm <= 1.0 + 1e-12:
            raise ValueError("horizontal-cylinder axis must be a unit vector")
        if self.density_contrast_kg_m3 == 0.0:
            raise ValueError("density contrast must be non-zero")

    @property
    def anomalous_line_mass_kg_m(self) -> float:
        """Return cross-sectional area multiplied by density contrast."""

        return pi * self.radius_m**2 * self.density_contrast_kg_m3


@dataclass(frozen=True, slots=True)
class GravityVector:
    """Gravity anomaly components in m/s² in a local east-north-down frame."""

    east_m_s2: float
    north_m_s2: float
    down_m_s2: float

    @property
    def magnitude_m_s2(self) -> float:
        """Return Euclidean anomaly magnitude in m/s²."""

        return sqrt(self.east_m_s2**2 + self.north_m_s2**2 + self.down_m_s2**2)


@dataclass(frozen=True, slots=True)
class GravityGradientTensor:
    """Spatial derivatives ``∂g_i/∂x_j`` in s⁻² with ordered END axes."""

    east_east_per_s2: float
    east_north_per_s2: float
    east_down_per_s2: float
    north_east_per_s2: float
    north_north_per_s2: float
    north_down_per_s2: float
    down_east_per_s2: float
    down_north_per_s2: float
    down_down_per_s2: float

    @property
    def trace_per_s2(self) -> float:
        """Return ``T_ee + T_nn + T_dd`` in s⁻²."""

        return self.east_east_per_s2 + self.north_north_per_s2 + self.down_down_per_s2


def sphere_gravity_anomaly(
    target: SphereDensityContrast, observation: ObservationPoint
) -> GravityVector:
    """Return the exact exterior anomaly of a uniform spherical density contrast.

    Positive components point east, north, and down. A cavity has a negative density contrast and
    therefore produces an anomaly directed away from its centre relative to the host medium. The
    uniform sphere is equivalent to a point anomalous mass only outside the target, so observations
    on or inside it are refused.
    """

    east = target.center_east_m - observation.east_m
    north = target.center_north_m - observation.north_m
    down = target.center_down_m - observation.down_m
    distance_squared = east**2 + north**2 + down**2
    if distance_squared <= target.radius_m**2:
        raise ValueError("observation must lie outside the spherical target")
    inverse_distance_cubed = distance_squared ** (-1.5)
    scale = GRAVITATIONAL_CONSTANT_M3_KG_S2 * target.anomalous_mass_kg
    return GravityVector(
        east_m_s2=scale * east * inverse_distance_cubed,
        north_m_s2=scale * north * inverse_distance_cubed,
        down_m_s2=scale * down * inverse_distance_cubed,
    )


def point_mass_gravity_anomaly(
    target: PointAnomalousMass, observation: ObservationPoint
) -> GravityVector:
    """Return the Newtonian anomaly of a subsurface point anomalous mass."""

    east = target.center_east_m - observation.east_m
    north = target.center_north_m - observation.north_m
    down = target.center_down_m - observation.down_m
    distance_squared = east**2 + north**2 + down**2
    if distance_squared == 0.0:
        raise ValueError("observation cannot coincide with the point anomalous mass")
    inverse_distance_cubed = distance_squared ** (-1.5)
    scale = GRAVITATIONAL_CONSTANT_M3_KG_S2 * target.anomalous_mass_kg
    return GravityVector(
        east_m_s2=scale * east * inverse_distance_cubed,
        north_m_s2=scale * north * inverse_distance_cubed,
        down_m_s2=scale * down * inverse_distance_cubed,
    )


def point_mass_gravity_gradient(
    target: PointAnomalousMass, observation: ObservationPoint
) -> GravityGradientTensor:
    """Return ``T_ij = ∂g_i/∂x_j`` for a point anomalous mass in END coordinates."""

    displacement = (
        target.center_east_m - observation.east_m,
        target.center_north_m - observation.north_m,
        target.center_down_m - observation.down_m,
    )
    distance_squared = sum(value**2 for value in displacement)
    if distance_squared == 0.0:
        raise ValueError("observation cannot coincide with the point anomalous mass")
    inverse_distance_cubed = distance_squared ** (-1.5)
    inverse_distance_fifth = distance_squared ** (-2.5)
    scale = GRAVITATIONAL_CONSTANT_M3_KG_S2 * target.anomalous_mass_kg

    def component(first: int, second: int) -> float:
        identity = 1.0 if first == second else 0.0
        return float(
            scale
            * (
                3.0 * displacement[first] * displacement[second] * inverse_distance_fifth
                - identity * inverse_distance_cubed
            )
        )

    return GravityGradientTensor(
        east_east_per_s2=component(0, 0),
        east_north_per_s2=component(0, 1),
        east_down_per_s2=component(0, 2),
        north_east_per_s2=component(1, 0),
        north_north_per_s2=component(1, 1),
        north_down_per_s2=component(1, 2),
        down_east_per_s2=component(2, 0),
        down_north_per_s2=component(2, 1),
        down_down_per_s2=component(2, 2),
    )


def horizontal_cylinder_gravity_anomaly(
    target: HorizontalCylinderDensityContrast, observation: ObservationPoint
) -> GravityVector:
    """Return the exact anomaly of an infinite uniform horizontal cylinder.

    The model is translationally invariant along the declared horizontal unit axis. Positive
    components point east, north, and down. It is a reference model for a long straight tunnel only
    when end effects are negligible; it is not a finite-tunnel approximation near an endpoint.
    Observations on or inside the cylinder are refused.
    """

    displacement_east = target.center_east_m - observation.east_m
    displacement_north = target.center_north_m - observation.north_m
    displacement_down = target.center_down_m - observation.down_m
    along_axis = displacement_east * target.axis_east + displacement_north * target.axis_north
    radial_east = displacement_east - along_axis * target.axis_east
    radial_north = displacement_north - along_axis * target.axis_north
    radial_squared = radial_east**2 + radial_north**2 + displacement_down**2
    if radial_squared <= target.radius_m**2:
        raise ValueError("observation must lie outside the horizontal cylindrical target")
    scale = 2.0 * GRAVITATIONAL_CONSTANT_M3_KG_S2 * target.anomalous_line_mass_kg_m / radial_squared
    return GravityVector(
        east_m_s2=scale * radial_east,
        north_m_s2=scale * radial_north,
        down_m_s2=scale * displacement_down,
    )
