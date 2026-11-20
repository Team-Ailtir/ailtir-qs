"""Typed heterogeneous gravitational acquisition rows and spatial-family splitting."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ailtir_qs.physics import (
    ObservationPoint,
    PointAnomalousMass,
    point_mass_gravity_anomaly,
    point_mass_gravity_gradient,
)
from ailtir_qs.studies.observable_value import ScalarObservableSpec


@dataclass(frozen=True, slots=True)
class ObservableRequest:
    """One scalar acquisition request without an observed outcome."""

    horizontal_family_index: int
    point: ObservationPoint
    observable: ScalarObservableSpec
    deployment_index: int
    technical_repeat_index: int

    def __post_init__(self) -> None:
        identities = (
            self.horizontal_family_index,
            self.deployment_index,
            self.technical_repeat_index,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in identities
        ):
            raise ValueError("acquisition identities must be non-negative integers")
        if self.point.down_m != self.observable.observation_down_m:
            raise ValueError("observation point and observable plane must agree")


@dataclass(frozen=True, slots=True)
class SyntheticObservableOutcome:
    """One synthetic scalar outcome with generated contributions retained in SI units."""

    request: ObservableRequest
    observed_value_si: float
    noiseless_value_si: float
    channel_offset_si: float
    east_background_si: float
    north_background_si: float
    deployment_offset_si: float
    white_noise_si: float
    provenance: str = "synthetic_observable_outcome_not_measurement_evidence"

    def __post_init__(self) -> None:
        values = (
            self.observed_value_si,
            self.noiseless_value_si,
            self.channel_offset_si,
            self.east_background_si,
            self.north_background_si,
            self.deployment_offset_si,
            self.white_noise_si,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("synthetic observable values must be finite")


def spatial_family_key(request: ObservableRequest) -> tuple[float, float]:
    """Return the horizontal identity shared across channels, heights, and repeats."""

    return request.point.east_m, request.point.north_m


def split_maximum_north_spatial_families(
    outcomes: tuple[SyntheticObservableOutcome, ...],
) -> tuple[tuple[SyntheticObservableOutcome, ...], tuple[SyntheticObservableOutcome, ...]]:
    """Seal every acquisition at the maximum-north horizontal locations."""

    if not outcomes:
        raise ValueError("spatial-family splitting requires outcomes")
    maximum_north = max(row.request.point.north_m for row in outcomes)
    training = tuple(row for row in outcomes if row.request.point.north_m != maximum_north)
    held_out = tuple(row for row in outcomes if row.request.point.north_m == maximum_north)
    if not training or not held_out:
        raise ValueError("spatial-family splitting requires at least two north coordinates")
    training_families = {spatial_family_key(row.request) for row in training}
    held_out_families = {spatial_family_key(row.request) for row in held_out}
    if training_families & held_out_families:
        raise RuntimeError("a horizontal spatial family crossed the holdout boundary")
    return training, held_out


def observable_response(target: PointAnomalousMass | None, request: ObservableRequest) -> float:
    """Return one noiseless scalar response in its declared SI unit."""

    if target is None:
        return 0.0
    name = request.observable.name
    if name.startswith("g_"):
        gravity = point_mass_gravity_anomaly(target, request.point)
        return {
            "g_e": gravity.east_m_s2,
            "g_n": gravity.north_m_s2,
            "g_d": gravity.down_m_s2,
        }[name]
    gradient = point_mass_gravity_gradient(target, request.point)
    return {
        "t_ed": gradient.east_down_per_s2,
        "t_nd": gradient.north_down_per_s2,
        "t_dd": gradient.down_down_per_s2,
    }[name]
