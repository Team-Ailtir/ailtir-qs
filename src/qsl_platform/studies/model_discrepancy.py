"""Infinite-cylinder truth stress test for the point-mass inverse model."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from math import isfinite, pi, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev

from qsl_platform.inference import (
    GaussianNuisancePrior,
    InversionAssumptions,
    PredictiveScore,
    invert_point_anomalous_mass,
    predict_point_anomalous_mass,
    prediction_requests,
    score_posterior_predictive,
    split_maximum_north_line,
)
from qsl_platform.physics import (
    HorizontalCylinderDensityContrast,
    ObservationPoint,
    horizontal_cylinder_gravity_anomaly,
)
from qsl_platform.studies.bundles import write_content_addressed_payload
from qsl_platform.studies.design_sweep import (
    SyntheticSweepPlan,
    canonical_target_prior,
    wilson_interval_95,
)
from qsl_platform.studies.synthetic import GridSurveyDesign, SyntheticObservation

CLAIM_BOUNDARY = "synthetic_conditional_not_finite_tunnel_field_evidence"
DIAGONAL_COMPONENT = 1.0 / sqrt(2.0)


@dataclass(frozen=True, slots=True)
class CylinderStressPlan:
    """Hashed geometry-mismatch configurations and shared matched-lane assumptions."""

    matched_plan: SyntheticSweepPlan
    realizations_per_cell: int = 100
    designs: tuple[tuple[float, float, int], ...] = (
        (1.0, 0.25, 3),
        (2.0, 0.5, 3),
        (5.0, 1.0, 3),
    )
    axis_vectors: tuple[tuple[float, float], ...] = (
        (1.0, 0.0),
        (DIAGONAL_COMPONENT, DIAGONAL_COMPONENT),
    )
    target_position_ratios: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.5, -0.5))
    density_contrast_kg_m3: float = -2_000.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.realizations_per_cell, bool)
            or not isinstance(self.realizations_per_cell, int)
            or self.realizations_per_cell <= 0
        ):
            raise ValueError("stress realizations per cell must be positive")
        if not isfinite(self.density_contrast_kg_m3) or self.density_contrast_kg_m3 >= 0.0:
            raise ValueError("stress cylinder density contrast must be finite and negative")
        if not self.designs or any(len(design) != 3 for design in self.designs):
            raise ValueError("stress designs must be SNR, spacing, deployment triples")
        if any(
            not all(isfinite(value) for value in design)
            or design[0] <= 0.0
            or design[1] <= 0.0
            or isinstance(design[2], bool)
            or not float(design[2]).is_integer()
            or design[2] <= 0
            or abs(4.0 / design[1] - round(4.0 / design[1])) > 1e-12
            for design in self.designs
        ):
            raise ValueError("stress designs require positive SNR, spacing, and deployments")
        if not self.axis_vectors or any(
            len(axis) != 2
            or not all(isfinite(value) for value in axis)
            or abs(axis[0] ** 2 + axis[1] ** 2 - 1.0) > 1e-12
            for axis in self.axis_vectors
        ):
            raise ValueError("stress cylinder axes must be unit vectors")
        if not self.target_position_ratios or any(
            len(position) != 2 or not all(isfinite(value) for value in position)
            for position in self.target_position_ratios
        ):
            raise ValueError("stress target positions must be finite east/north pairs")

    @property
    def cylinder_radius_m(self) -> float:
        """Radius that matches the reference point-mass and cylinder centreline peaks."""

        return sqrt(
            abs(self.matched_plan.reference_anomalous_mass_kg)
            / (2.0 * self.matched_plan.reference_depth_m * pi * abs(self.density_contrast_kg_m3))
        )


@dataclass(frozen=True, slots=True)
class CylinderStressCell:
    """One geometry, position, and survey-design stress cell."""

    peak_signal_to_noise_ratio: float
    spacing_ratio: float
    independent_deployments: int
    axis_east: float
    axis_north: float
    target_east_ratio: float
    target_north_ratio: float


@dataclass(frozen=True, slots=True)
class CylinderStressRealization:
    """One cylinder-truth result without fictitious finite-mass parameter coverage."""

    cell: CylinderStressCell
    realization_index: int
    seed: int
    measurement_count: int
    cylinder_radius_m: float
    density_contrast_kg_m3: float
    anomalous_line_mass_kg_m: float
    posterior_probability_m1: float
    log_bayes_factor_m1_over_m0: float
    detected: bool
    boundary_probability: float
    effective_state_count: float
    axis_perpendicular_localization_error_m: float
    held_out_predictive_score: PredictiveScore
    residual_axis_parallel_correlation: float | None
    residual_axis_perpendicular_correlation: float | None
    study_lane: str = "synthetic_model_discrepancy_stress"
    geometry_scope: str = "infinite_axis_no_end_effects"
    truth_model_family: str = "newtonian_infinite_horizontal_cylinder_exterior"
    inversion_model_family: str = "newtonian_negative_point_anomalous_mass"
    claim_boundary: str = CLAIM_BOUNDARY


@dataclass(frozen=True, slots=True)
class CylinderStressAggregate:
    """Aggregate detection and predictive-failure metrics across independent realizations."""

    cell: CylinderStressCell
    realization_count: int
    detection_rate: float
    detection_rate_wilson_95_lower: float
    detection_rate_wilson_95_upper: float
    mean_axis_perpendicular_localization_error_m: float
    mean_predictive_rmse_m_s2: float
    standard_error_predictive_rmse_m_s2: float
    mean_standardized_residual_root_mean_square: float
    standard_error_standardized_residual_root_mean_square: float
    mean_predictive_coverage_fraction_50: float
    standard_error_predictive_coverage_fraction_50: float
    mean_predictive_coverage_fraction_90: float
    standard_error_predictive_coverage_fraction_90: float
    mean_predictive_coverage_fraction_95: float
    standard_error_predictive_coverage_fraction_95: float
    mean_residual_axis_parallel_correlation: float | None
    standard_error_residual_axis_parallel_correlation: float | None
    mean_absolute_residual_axis_parallel_correlation: float | None
    mean_residual_axis_perpendicular_correlation: float | None
    standard_error_residual_axis_perpendicular_correlation: float | None
    mean_absolute_residual_axis_perpendicular_correlation: float | None
    study_lane: str = "synthetic_model_discrepancy_stress"


@dataclass(frozen=True, slots=True)
class CylinderStressBundle:
    """Content-addressable geometry-mismatch plan and results."""

    plan: CylinderStressPlan
    realizations: tuple[CylinderStressRealization, ...]
    aggregates: tuple[CylinderStressAggregate, ...]
    claim_boundary: str = CLAIM_BOUNDARY
    point_parameter_coverage_status: str = "not_applicable_to_infinite_cylinder_truth"


def expand_cylinder_stress_cells(plan: CylinderStressPlan) -> tuple[CylinderStressCell, ...]:
    """Expand the three transition designs across two axes and two target positions."""

    return tuple(
        CylinderStressCell(snr, spacing, deployments, axis_east, axis_north, east, north)
        for snr, spacing, deployments in plan.designs
        for axis_east, axis_north in plan.axis_vectors
        for east, north in plan.target_position_ratios
    )


def stable_cylinder_stress_seed(
    plan: CylinderStressPlan, cell: CylinderStressCell, realization_index: int
) -> int:
    """Return a deterministic seed in a namespace disjoint from matched recovery."""

    payload = json.dumps(
        {
            "namespace": "cylinder_model_discrepancy_stress",
            "plan": asdict(plan),
            "cell": asdict(cell),
            "realization_index": realization_index,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8])


def _correlation(first: list[float], second: list[float]) -> float | None:
    first_mean = fmean(first)
    second_mean = fmean(second)
    first_deviation = [value - first_mean for value in first]
    second_deviation = [value - second_mean for value in second]
    denominator = sqrt(
        sum(value**2 for value in first_deviation) * sum(value**2 for value in second_deviation)
    )
    if denominator == 0.0:
        return None
    return (
        sum(left * right for left, right in zip(first_deviation, second_deviation, strict=True))
        / denominator
    )


def _mean_and_standard_error(values: list[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("stress summary requires at least one independent realization")
    return fmean(values), 0.0 if len(values) == 1 else stdev(values) / sqrt(len(values))


def _generate_cylinder_observations(
    target: HorizontalCylinderDensityContrast,
    design: GridSurveyDesign,
    white_noise: float,
    deployment_noise: float,
    common_offset: float,
    east_slope: float,
    north_slope: float,
    seed: int,
) -> tuple[SyntheticObservation, ...]:
    random = Random(seed)
    rows: list[SyntheticObservation] = []
    for deployment in range(design.independent_deployments):
        deployment_offset = random.gauss(0.0, deployment_noise)
        for point_index, point in enumerate(design.points):
            response = horizontal_cylinder_gravity_anomaly(target, point).down_m_s2
            for repeat in range(design.technical_repeats_per_location):
                white = random.gauss(0.0, white_noise)
                rows.append(
                    SyntheticObservation(
                        point_index,
                        point,
                        deployment,
                        repeat,
                        response
                        + common_offset
                        + east_slope * point.east_m
                        + north_slope * point.north_m
                        + deployment_offset
                        + white,
                        response,
                        deployment_offset,
                        white,
                    )
                )
    return tuple(rows)


def run_cylinder_stress(plan: CylinderStressPlan) -> CylinderStressBundle:
    """Run infinite-cylinder truth through the negative point-mass inverse model."""

    matched = plan.matched_plan
    prior = canonical_target_prior(matched)
    rows: list[CylinderStressRealization] = []
    for cell in expand_cylinder_stress_cells(plan):
        target = HorizontalCylinderDensityContrast(
            matched.reference_depth_m * cell.target_east_ratio,
            matched.reference_depth_m * cell.target_north_ratio,
            matched.reference_depth_m,
            plan.cylinder_radius_m,
            cell.axis_east,
            cell.axis_north,
            plan.density_contrast_kg_m3,
        )
        peak = abs(
            horizontal_cylinder_gravity_anomaly(
                target, ObservationPoint(target.center_east_m, target.center_north_m)
            ).down_m_s2
        )
        white_noise = peak / cell.peak_signal_to_noise_ratio
        deployment_noise = white_noise * matched.deployment_offset_to_white_noise_ratio
        assumptions = InversionAssumptions(
            white_noise,
            GaussianNuisancePrior(
                white_noise * matched.common_offset_to_white_noise_ratio,
                white_noise
                * matched.east_slope_across_reference_depth_to_white_noise_ratio
                / matched.reference_depth_m,
                white_noise
                * matched.north_slope_across_reference_depth_to_white_noise_ratio
                / matched.reference_depth_m,
                deployment_noise,
            ),
            matched.prior_probability_m1,
        )
        design = GridSurveyDesign(
            0.0,
            0.0,
            2.0 * matched.reference_depth_m,
            matched.reference_depth_m * cell.spacing_ratio,
            cell.independent_deployments,
            1,
        )
        for realization_index in range(plan.realizations_per_cell):
            seed = stable_cylinder_stress_seed(plan, cell, realization_index)
            nuisance_random = Random(seed ^ 0xD1B54A32D192ED03)
            common_offset = nuisance_random.gauss(
                0.0, white_noise * matched.common_offset_to_white_noise_ratio
            )
            east_slope = nuisance_random.gauss(
                0.0,
                white_noise
                * matched.east_slope_across_reference_depth_to_white_noise_ratio
                / matched.reference_depth_m,
            )
            north_slope = nuisance_random.gauss(
                0.0,
                white_noise
                * matched.north_slope_across_reference_depth_to_white_noise_ratio
                / matched.reference_depth_m,
            )
            observations = _generate_cylinder_observations(
                target,
                design,
                white_noise,
                deployment_noise,
                common_offset,
                east_slope,
                north_slope,
                seed,
            )
            inversion = invert_point_anomalous_mass(observations, prior, assumptions)
            training, held_out = split_maximum_north_line(observations)
            prediction = predict_point_anomalous_mass(
                training, prediction_requests(held_out), prior, assumptions
            )
            score = score_posterior_predictive(prediction, held_out)
            residuals = [
                observation.gravity_down_m_s2 - predicted.mean_m_s2
                for observation, predicted in zip(held_out, prediction.points, strict=True)
            ]
            along = [
                (row.point.east_m - target.center_east_m) * target.axis_east
                + (row.point.north_m - target.center_north_m) * target.axis_north
                for row in held_out
            ]
            perpendicular = [
                -(row.point.east_m - target.center_east_m) * target.axis_north
                + (row.point.north_m - target.center_north_m) * target.axis_east
                for row in held_out
            ]
            map_state = inversion.map_state_given_m1
            perpendicular_error = abs(
                -(map_state.center_east_m - target.center_east_m) * target.axis_north
                + (map_state.center_north_m - target.center_north_m) * target.axis_east
            )
            rows.append(
                CylinderStressRealization(
                    cell,
                    realization_index,
                    seed,
                    len(observations),
                    target.radius_m,
                    target.density_contrast_kg_m3,
                    target.anomalous_line_mass_kg_m,
                    inversion.posterior_probability_m1,
                    inversion.log_bayes_factor_m1_over_m0,
                    inversion.posterior_probability_m1
                    >= matched.detection_posterior_probability_threshold,
                    inversion.boundary_probability,
                    inversion.effective_state_count,
                    perpendicular_error,
                    score,
                    _correlation(along, residuals),
                    _correlation(perpendicular, residuals),
                )
            )
    aggregates: list[CylinderStressAggregate] = []
    for cell in expand_cylinder_stress_cells(plan):
        selected = [row for row in rows if row.cell == cell]
        detections = sum(row.detected for row in selected)
        lower, upper = wilson_interval_95(detections, len(selected))
        parallel = [
            row.residual_axis_parallel_correlation
            for row in selected
            if row.residual_axis_parallel_correlation is not None
        ]
        perpendicular = [
            row.residual_axis_perpendicular_correlation
            for row in selected
            if row.residual_axis_perpendicular_correlation is not None
        ]
        rmse_mean, rmse_standard_error = _mean_and_standard_error(
            [row.held_out_predictive_score.root_mean_squared_error_m_s2 for row in selected]
        )
        standardized_mean, standardized_standard_error = _mean_and_standard_error(
            [
                row.held_out_predictive_score.standardized_residual_root_mean_square
                for row in selected
            ]
        )
        coverage_50_mean, coverage_50_standard_error = _mean_and_standard_error(
            [row.held_out_predictive_score.coverage_fraction_50 for row in selected]
        )
        coverage_90_mean, coverage_90_standard_error = _mean_and_standard_error(
            [row.held_out_predictive_score.coverage_fraction_90 for row in selected]
        )
        coverage_95_mean, coverage_95_standard_error = _mean_and_standard_error(
            [row.held_out_predictive_score.coverage_fraction_95 for row in selected]
        )
        parallel_mean, parallel_standard_error = (
            _mean_and_standard_error(parallel) if parallel else (None, None)
        )
        perpendicular_mean, perpendicular_standard_error = (
            _mean_and_standard_error(perpendicular) if perpendicular else (None, None)
        )
        aggregates.append(
            CylinderStressAggregate(
                cell,
                len(selected),
                detections / len(selected),
                lower,
                upper,
                fmean(row.axis_perpendicular_localization_error_m for row in selected),
                rmse_mean,
                rmse_standard_error,
                standardized_mean,
                standardized_standard_error,
                coverage_50_mean,
                coverage_50_standard_error,
                coverage_90_mean,
                coverage_90_standard_error,
                coverage_95_mean,
                coverage_95_standard_error,
                parallel_mean,
                parallel_standard_error,
                fmean(abs(value) for value in parallel) if parallel else None,
                perpendicular_mean,
                perpendicular_standard_error,
                fmean(abs(value) for value in perpendicular) if perpendicular else None,
            )
        )
    return CylinderStressBundle(plan, tuple(rows), tuple(aggregates))


def write_cylinder_stress_bundle(bundle: CylinderStressBundle, output_root: Path) -> Path:
    """Write the cylinder stress result beneath its canonical payload hash."""

    return write_content_addressed_payload(asdict(bundle), output_root, CLAIM_BOUNDARY)
