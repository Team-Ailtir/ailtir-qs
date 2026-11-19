"""Deterministic synthetic survey construction with explicit acquisition nesting."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from random import Random

from qsl_platform.physics import ObservationPoint, SphereDensityContrast, sphere_gravity_anomaly


@dataclass(frozen=True, slots=True)
class GridSurveyDesign:
    """Registered square surface grid and acquisition nesting in SI units."""

    center_east_m: float
    center_north_m: float
    half_width_m: float
    spacing_m: float
    independent_deployments: int
    technical_repeats_per_location: int

    def __post_init__(self) -> None:
        numeric = (self.center_east_m, self.center_north_m, self.half_width_m, self.spacing_m)
        if not all(isfinite(value) for value in numeric):
            raise ValueError("survey coordinates and spacing must be finite SI values")
        if self.half_width_m <= 0.0 or self.spacing_m <= 0.0:
            raise ValueError("survey half-width and spacing must be positive")
        intervals = 2.0 * self.half_width_m / self.spacing_m
        if abs(intervals - round(intervals)) > 1e-12:
            raise ValueError("survey width must contain an integer number of spacing intervals")
        if self.independent_deployments <= 0 or self.technical_repeats_per_location <= 0:
            raise ValueError("survey deployment and technical-repeat counts must be positive")

    @property
    def points(self) -> tuple[ObservationPoint, ...]:
        """Return deterministic row-major surface observation locations."""

        interval_count = round(2.0 * self.half_width_m / self.spacing_m)
        start_east = self.center_east_m - self.half_width_m
        start_north = self.center_north_m - self.half_width_m
        return tuple(
            ObservationPoint(
                east_m=start_east + east_index * self.spacing_m,
                north_m=start_north + north_index * self.spacing_m,
            )
            for north_index in range(interval_count + 1)
            for east_index in range(interval_count + 1)
        )


@dataclass(frozen=True, slots=True)
class SyntheticNoiseModel:
    """Explicit optimistic Gaussian noise and deployment-offset assumptions."""

    white_standard_deviation_m_s2: float
    deployment_offset_standard_deviation_m_s2: float

    def __post_init__(self) -> None:
        values = (
            self.white_standard_deviation_m_s2,
            self.deployment_offset_standard_deviation_m_s2,
        )
        if not all(isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("synthetic noise scales must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class SyntheticObservation:
    """One synthetic downward-gravity observation with nested acquisition identity."""

    point_index: int
    point: ObservationPoint
    deployment_index: int
    technical_repeat_index: int
    gravity_down_m_s2: float
    noiseless_gravity_down_m_s2: float
    deployment_offset_m_s2: float
    white_noise_m_s2: float
    provenance: str = "synthetic_observation_not_measurement_evidence"


def noise_standard_deviation_for_peak_snr(
    target: SphereDensityContrast, signal_to_noise_ratio: float
) -> float:
    """Return a synthetic white-noise scale from theoretical centreline peak SNR."""

    if not isfinite(signal_to_noise_ratio) or signal_to_noise_ratio <= 0.0:
        raise ValueError("signal-to-noise ratio must be finite and positive")
    peak = abs(
        sphere_gravity_anomaly(
            target,
            ObservationPoint(target.center_east_m, target.center_north_m),
        ).down_m_s2
    )
    return peak / signal_to_noise_ratio


def generate_sphere_observations(
    *,
    target: SphereDensityContrast | None,
    design: GridSurveyDesign,
    noise: SyntheticNoiseModel,
    seed: int,
) -> tuple[SyntheticObservation, ...]:
    """Generate seeded M0 or M1 surface observations without implying field performance."""

    random = Random(seed)
    observations: list[SyntheticObservation] = []
    points = design.points
    for deployment_index in range(design.independent_deployments):
        deployment_offset = random.gauss(0.0, noise.deployment_offset_standard_deviation_m_s2)
        for point_index, point in enumerate(points):
            response = 0.0 if target is None else sphere_gravity_anomaly(target, point).down_m_s2
            for technical_repeat_index in range(design.technical_repeats_per_location):
                white_noise = random.gauss(0.0, noise.white_standard_deviation_m_s2)
                observations.append(
                    SyntheticObservation(
                        point_index=point_index,
                        point=point,
                        deployment_index=deployment_index,
                        technical_repeat_index=technical_repeat_index,
                        gravity_down_m_s2=response + deployment_offset + white_noise,
                        noiseless_gravity_down_m_s2=response,
                        deployment_offset_m_s2=deployment_offset,
                        white_noise_m_s2=white_noise,
                    )
                )
    return tuple(observations)
