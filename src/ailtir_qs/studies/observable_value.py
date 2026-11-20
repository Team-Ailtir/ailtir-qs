"""Frozen contract for conditional synthetic observable-value comparisons."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Literal

ObservableName = Literal["g_e", "g_n", "g_d", "t_ed", "t_nd", "t_dd"]
ObservableUnit = Literal["m/s^2", "1/s^2"]
InterventionClass = Literal["additional_component", "additional_height"]
PackageName = Literal[
    "horizontal_acceleration_pair",
    "vertical_gradient",
    "cross_gradient_pair",
    "second_plane_down_acceleration",
]

CLAIM_BOUNDARY = "synthetic_matched_observable_value_not_qsl_field_performance"
EXPECTED_SCIENTIFIC_PLAN_SHA256 = "71f1ebb2577c9e36670928cdfc37082c527d173bec43401387b2c044a01ea4fb"


@dataclass(frozen=True, slots=True)
class ScalarObservableSpec:
    """One scalar gravitational channel in a declared frame, unit, and plane."""

    name: ObservableName
    unit: ObservableUnit
    observation_down_m: float

    def __post_init__(self) -> None:
        if not isfinite(self.observation_down_m):
            raise ValueError("observable plane coordinate must be finite")
        expected_unit = "m/s^2" if self.name.startswith("g_") else "1/s^2"
        if self.unit != expected_unit:
            raise ValueError("observable unit does not match its physical quantity")


@dataclass(frozen=True, slots=True)
class AcquisitionPackageSpec:
    """A package of scalar channels acquired together for one comparison arm."""

    name: PackageName
    intervention_class: InterventionClass
    channels: tuple[ScalarObservableSpec, ...]

    def __post_init__(self) -> None:
        if not self.channels:
            raise ValueError("acquisition package requires at least one scalar channel")
        identities = {(channel.name, channel.observation_down_m) for channel in self.channels}
        if len(identities) != len(self.channels):
            raise ValueError("acquisition package channels must have unique identities")


def canonical_addition_packages() -> tuple[AcquisitionPackageSpec, ...]:
    """Return the frozen candidate acquisition packages in canonical order."""

    return (
        AcquisitionPackageSpec(
            "horizontal_acceleration_pair",
            "additional_component",
            (
                ScalarObservableSpec("g_e", "m/s^2", 0.0),
                ScalarObservableSpec("g_n", "m/s^2", 0.0),
            ),
        ),
        AcquisitionPackageSpec(
            "vertical_gradient",
            "additional_component",
            (ScalarObservableSpec("t_dd", "1/s^2", 0.0),),
        ),
        AcquisitionPackageSpec(
            "cross_gradient_pair",
            "additional_component",
            (
                ScalarObservableSpec("t_ed", "1/s^2", 0.0),
                ScalarObservableSpec("t_nd", "1/s^2", 0.0),
            ),
        ),
        AcquisitionPackageSpec(
            "second_plane_down_acceleration",
            "additional_height",
            (ScalarObservableSpec("g_d", "m/s^2", -1.0),),
        ),
    )


@dataclass(frozen=True, slots=True)
class ObservableValuePlan:
    """Immutable axes for the canonical matched-family observable-value study."""

    code_identity: str
    realizations_per_truth_family: int = 100
    reference_depth_m: float = 10.0
    reference_anomalous_mass_kg: float = -70_000.0
    grid_half_width_m: float = 20.0
    grid_spacing_m: float = 5.0
    independent_deployments: int = 1
    technical_repeats_per_location: int = 1
    baseline_peak_signal_to_noise_ratios: tuple[float, ...] = (2.0, 5.0)
    addition_peak_signal_to_noise_ratios: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0)
    prior_probability_m1: float = 0.5
    detection_posterior_probability_threshold: float = 0.95
    channel_offset_to_white_noise_ratio: float = 1.0
    channel_east_slope_across_depth_to_white_noise_ratio: float = 1.0
    channel_north_slope_across_depth_to_white_noise_ratio: float = 1.0
    channel_deployment_offset_to_white_noise_ratio: float = 1.0
    prior_horizontal_position_ratios: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)
    prior_depth_ratios: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0)
    prior_anomalous_mass_magnitude_ratios: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0)
    bootstrap_replicates: int = 1_000
    resolved_log_score_improvement_bits: float = 0.1
    resolved_predictive_rmse_relative_improvement: float = 0.05
    holdout_rule: str = "maximum_north_horizontal_family_across_all_channels_heights_and_repeats"
    tensor_convention: str = "T_ij=partial_g_i/partial_x_j_east_north_down"
    seed_derivation: str = "sha256_keyed_substreams_v1"
    claim_boundary: str = CLAIM_BOUNDARY
    additions: tuple[AcquisitionPackageSpec, ...] = canonical_addition_packages()

    def __post_init__(self) -> None:
        if not self.code_identity.strip():
            raise ValueError("observable-value plan requires an immutable code identity")
        numeric = (
            self.reference_depth_m,
            self.reference_anomalous_mass_kg,
            self.grid_half_width_m,
            self.grid_spacing_m,
            self.prior_probability_m1,
            self.detection_posterior_probability_threshold,
            self.channel_offset_to_white_noise_ratio,
            self.channel_east_slope_across_depth_to_white_noise_ratio,
            self.channel_north_slope_across_depth_to_white_noise_ratio,
            self.channel_deployment_offset_to_white_noise_ratio,
            self.resolved_log_score_improvement_bits,
            self.resolved_predictive_rmse_relative_improvement,
            *self.baseline_peak_signal_to_noise_ratios,
            *self.addition_peak_signal_to_noise_ratios,
            *self.prior_horizontal_position_ratios,
            *self.prior_depth_ratios,
            *self.prior_anomalous_mass_magnitude_ratios,
        )
        if not all(isfinite(value) for value in numeric):
            raise ValueError("all observable-value assumptions must be finite")
        if self.reference_depth_m <= 0.0 or self.reference_anomalous_mass_kg >= 0.0:
            raise ValueError("reference depth must be positive and anomalous mass negative")
        if self.grid_half_width_m <= 0.0 or self.grid_spacing_m <= 0.0:
            raise ValueError("grid dimensions must be positive")
        intervals = 2.0 * self.grid_half_width_m / self.grid_spacing_m
        if abs(intervals - round(intervals)) > 1e-12:
            raise ValueError("grid spacing must tile the full survey width")
        if self.realizations_per_truth_family <= 0 or self.bootstrap_replicates <= 0:
            raise ValueError("realization and bootstrap counts must be positive")
        if self.independent_deployments <= 0 or self.technical_repeats_per_location <= 0:
            raise ValueError("deployment and repeat counts must be positive")
        snr_axes = (
            self.baseline_peak_signal_to_noise_ratios,
            self.addition_peak_signal_to_noise_ratios,
        )
        if any(not axis or any(value <= 0.0 for value in axis) for axis in snr_axes):
            raise ValueError("peak-SNR axes must be non-empty and positive")
        if not 0.0 < self.prior_probability_m1 < 1.0:
            raise ValueError("M1 prior probability must lie strictly between zero and one")
        if not 0.0 < self.detection_posterior_probability_threshold < 1.0:
            raise ValueError("detection threshold must lie strictly between zero and one")
        nuisance = (
            self.channel_offset_to_white_noise_ratio,
            self.channel_east_slope_across_depth_to_white_noise_ratio,
            self.channel_north_slope_across_depth_to_white_noise_ratio,
            self.channel_deployment_offset_to_white_noise_ratio,
        )
        if any(value < 0.0 for value in nuisance):
            raise ValueError("nuisance ratios must be non-negative")
        if self.claim_boundary != CLAIM_BOUNDARY:
            raise ValueError("observable-value claim boundary is immutable")
        if self.additions != canonical_addition_packages():
            raise ValueError("observable-value package schema is immutable")


def scientific_plan_sha256(plan: ObservableValuePlan) -> str:
    """Hash every scientific assumption while excluding only the code revision."""

    payload = asdict(plan)
    del payload["code_identity"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def canonical_observable_value_plan(code_identity: str) -> ObservableValuePlan:
    """Return the canonical plan after checking its frozen scientific identity."""

    plan = ObservableValuePlan(code_identity=code_identity)
    identity = scientific_plan_sha256(plan)
    if identity != EXPECTED_SCIENTIFIC_PLAN_SHA256:
        raise RuntimeError("canonical observable-value scientific plan identity drifted")
    return plan
