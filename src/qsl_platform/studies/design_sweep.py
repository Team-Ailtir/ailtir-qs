"""Content-addressed synthetic survey-design sweep."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from math import isfinite, pi, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, stdev
from typing import Literal

from qsl_platform.inference import (
    DiscreteInversionResult,
    DiscreteTargetPrior,
    GaussianNuisancePrior,
    InversionAssumptions,
    PosteriorMarginal,
    PredictiveScore,
    invert_point_anomalous_mass,
    predict_point_anomalous_mass,
    prediction_requests,
    score_posterior_predictive,
    split_maximum_north_line,
)
from qsl_platform.physics import PointAnomalousMass, SphereDensityContrast
from qsl_platform.studies.bundles import write_content_addressed_payload
from qsl_platform.studies.synthetic import (
    GridSurveyDesign,
    SyntheticNoiseModel,
    generate_sphere_observations,
    noise_standard_deviation_for_peak_snr,
)

TruthFamily = Literal["m0_no_target", "m1_uniform_sphere"]
ParameterName = Literal["east_m", "north_m", "depth_m", "anomalous_mass_kg"]
CredibleLevel = Literal[50, 90, 95]
PARAMETER_NAMES: tuple[ParameterName, ...] = (
    "east_m",
    "north_m",
    "depth_m",
    "anomalous_mass_kg",
)
CREDIBLE_LEVELS: tuple[CredibleLevel, ...] = (50, 90, 95)
PROVENANCE = "synthetic_conditional_not_qsl_field_evidence"


@dataclass(frozen=True, slots=True)
class SyntheticSweepPlan:
    """Immutable axes for the canonical matched-model recovery study."""

    code_identity: str
    realizations_per_cell: int = 100
    reference_depth_m: float = 10.0
    reference_anomalous_mass_kg: float = -70_000.0
    target_radius_m: float = 2.0
    common_offset_to_white_noise_ratio: float = 1.0
    east_slope_across_reference_depth_to_white_noise_ratio: float = 1.0
    north_slope_across_reference_depth_to_white_noise_ratio: float = 1.0
    deployment_offset_to_white_noise_ratio: float = 1.0
    prior_probability_m1: float = 0.5
    detection_posterior_probability_threshold: float = 0.95
    spacing_ratios: tuple[float, ...] = (1.0, 0.5, 0.25)
    independent_deployments: tuple[int, ...] = (1, 3, 5)
    peak_signal_to_noise_ratios: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0)
    target_position_ratios: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.5, -0.5))
    prior_horizontal_position_ratios: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)
    prior_depth_ratios: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0)
    prior_anomalous_mass_magnitude_ratios: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0)

    def __post_init__(self) -> None:
        if not self.code_identity.strip():
            raise ValueError("study plan requires an immutable code identity")
        if self.realizations_per_cell <= 0:
            raise ValueError("realizations per cell must be positive")
        numeric = (
            self.reference_depth_m,
            self.reference_anomalous_mass_kg,
            self.target_radius_m,
            self.common_offset_to_white_noise_ratio,
            self.east_slope_across_reference_depth_to_white_noise_ratio,
            self.north_slope_across_reference_depth_to_white_noise_ratio,
            self.deployment_offset_to_white_noise_ratio,
            self.prior_probability_m1,
            self.detection_posterior_probability_threshold,
            *self.spacing_ratios,
            *self.peak_signal_to_noise_ratios,
            *(value for position in self.target_position_ratios for value in position),
            *self.prior_horizontal_position_ratios,
            *self.prior_depth_ratios,
            *self.prior_anomalous_mass_magnitude_ratios,
        )
        if not all(isfinite(value) for value in numeric):
            raise ValueError("all synthetic study assumptions must be finite")
        if self.reference_depth_m <= 0.0 or self.reference_anomalous_mass_kg >= 0.0:
            raise ValueError("reference depth must be positive and cavity anomalous mass negative")
        if self.target_radius_m <= 0.0 or self.target_radius_m >= self.reference_depth_m:
            raise ValueError("target radius must be positive and smaller than reference depth")
        nuisance_ratios = (
            self.common_offset_to_white_noise_ratio,
            self.east_slope_across_reference_depth_to_white_noise_ratio,
            self.north_slope_across_reference_depth_to_white_noise_ratio,
            self.deployment_offset_to_white_noise_ratio,
        )
        if any(value < 0.0 for value in nuisance_ratios):
            raise ValueError("nuisance-to-white-noise ratios must be non-negative")
        if not 0.0 < self.prior_probability_m1 < 1.0:
            raise ValueError("M1 prior probability must lie strictly between zero and one")
        if not 0.0 < self.detection_posterior_probability_threshold < 1.0:
            raise ValueError("detection threshold must lie strictly between zero and one")
        if not self.spacing_ratios or any(value <= 0.0 for value in self.spacing_ratios):
            raise ValueError("spacing ratios must be non-empty and positive")
        if any(abs(4.0 / value - round(4.0 / value)) > 1e-12 for value in self.spacing_ratios):
            raise ValueError("each spacing ratio must tile the four-depth survey width")
        if not self.peak_signal_to_noise_ratios or any(
            value <= 0.0 for value in self.peak_signal_to_noise_ratios
        ):
            raise ValueError("signal-to-noise ratios must be non-empty and positive")
        if not self.independent_deployments or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in self.independent_deployments
        ):
            raise ValueError("deployment counts must be non-empty positive integers")
        if not self.target_position_ratios or any(
            len(position) != 2 for position in self.target_position_ratios
        ):
            raise ValueError("target positions must be non-empty east/north pairs")
        prior_axes = (
            self.prior_horizontal_position_ratios,
            self.prior_depth_ratios,
            self.prior_anomalous_mass_magnitude_ratios,
        )
        if any(
            not axis or any(right <= left for left, right in pairwise(axis)) for axis in prior_axes
        ):
            raise ValueError("prior axes must be non-empty and strictly increasing")
        if any(value <= 0.0 for value in self.prior_depth_ratios):
            raise ValueError("prior depth ratios must be positive")
        if any(value <= 0.0 for value in self.prior_anomalous_mass_magnitude_ratios):
            raise ValueError("prior mass-magnitude ratios must be positive")


@dataclass(frozen=True, slots=True)
class SweepCell:
    """One M0 or M1 design cell."""

    truth_family: TruthFamily
    spacing_ratio: float
    independent_deployments: int
    peak_signal_to_noise_ratio: float
    target_east_ratio: float | None
    target_north_ratio: float | None


@dataclass(frozen=True, slots=True)
class SweepRealization:
    """Compact result for one seeded synthetic inversion."""

    cell: SweepCell
    realization_index: int
    seed: int
    measurement_count: int
    white_standard_deviation_m_s2: float
    generated_common_offset_m_s2: float
    generated_east_slope_s2: float
    generated_north_slope_s2: float
    posterior_probability_m1: float
    log_bayes_factor_m1_over_m0: float
    detected: bool
    horizontal_localization_error_m: float | None
    depth_error_m: float | None
    anomalous_mass_relative_error: float | None
    marginal_coverage: tuple[MarginalCoverage, ...]
    boundary_probability: float
    effective_state_count: float
    held_out_predictive_score: PredictiveScore
    provenance: str = PROVENANCE
    truth_model_family: str = ""
    inversion_model_family: str = "newtonian_negative_point_anomalous_mass"


@dataclass(frozen=True, slots=True)
class SweepAggregate:
    """Detection and recovery summary for one design cell."""

    cell: SweepCell
    realization_count: int
    positive_count: int
    positive_rate: float
    positive_rate_wilson_95_lower: float
    positive_rate_wilson_95_upper: float
    mean_horizontal_localization_error_m: float | None
    mean_absolute_depth_error_m: float | None
    mean_absolute_mass_relative_error: float | None
    marginal_coverage: tuple[CoverageAggregate, ...]
    held_out_predictive: PredictiveAggregate
    provenance: str = PROVENANCE


@dataclass(frozen=True, slots=True)
class MarginalCoverage:
    """Coverage of one conditional M1 marginal interval in one realization."""

    parameter: ParameterName
    credible_level: CredibleLevel
    covered: bool


@dataclass(frozen=True, slots=True)
class CoverageAggregate:
    """Binomial coverage summary for one parameter and credible level."""

    parameter: ParameterName
    credible_level: CredibleLevel
    covered_count: int
    coverage_rate: float
    wilson_95_lower: float
    wilson_95_upper: float


@dataclass(frozen=True, slots=True)
class PredictiveAggregate:
    """Mean held-out metrics and Monte Carlo uncertainty across independent realizations."""

    mean_root_mean_squared_error_m_s2: float
    standard_error_root_mean_squared_error_m_s2: float
    mean_standardized_residual_root_mean_square: float
    mean_coverage_fraction_50: float
    standard_error_coverage_fraction_50: float
    mean_coverage_fraction_90: float
    standard_error_coverage_fraction_90: float
    mean_coverage_fraction_95: float
    standard_error_coverage_fraction_95: float
    mean_interval_width_50_m_s2: float
    mean_interval_width_90_m_s2: float
    mean_interval_width_95_m_s2: float


@dataclass(frozen=True, slots=True)
class SyntheticSweepBundle:
    """Machine-readable plan, realization results, and aggregates."""

    plan: SyntheticSweepPlan
    realizations: tuple[SweepRealization, ...]
    aggregates: tuple[SweepAggregate, ...]
    claim_boundary: str = PROVENANCE
    radius_density_identifiability: str = "structurally_non_identifiable"
    withheld_prediction_status: str = "implemented_complete_maximum_north_line"


def expand_sweep_cells(plan: SyntheticSweepPlan) -> tuple[SweepCell, ...]:
    """Expand 45 unique M0 and 90 position-specific M1 design cells."""

    cells: list[SweepCell] = []
    for spacing in plan.spacing_ratios:
        for deployments in plan.independent_deployments:
            for snr in plan.peak_signal_to_noise_ratios:
                cells.append(SweepCell("m0_no_target", spacing, deployments, snr, None, None))
                cells.extend(
                    SweepCell("m1_uniform_sphere", spacing, deployments, snr, east, north)
                    for east, north in plan.target_position_ratios
                )
    return tuple(cells)


def _quadrature_weights(values: tuple[float, ...]) -> tuple[float, ...]:
    if len(values) == 1:
        return (1.0,)
    widths = tuple(
        (values[1] - values[0]) / 2.0
        if index == 0
        else (values[-1] - values[-2]) / 2.0
        if index == len(values) - 1
        else (values[index + 1] - values[index - 1]) / 2.0
        for index in range(len(values))
    )
    total = sum(widths)
    return tuple(width / total for width in widths)


def canonical_target_prior(plan: SyntheticSweepPlan) -> DiscreteTargetPrior:
    """Return a 625-state quadrature-weighted prior over target location, depth, and mass."""

    depth = plan.reference_depth_m
    mass = abs(plan.reference_anomalous_mass_kg)
    east_north = tuple(depth * ratio for ratio in plan.prior_horizontal_position_ratios)
    depths = tuple(depth * ratio for ratio in plan.prior_depth_ratios)
    masses = tuple(-mass * ratio for ratio in reversed(plan.prior_anomalous_mass_magnitude_ratios))
    axis_weights = (
        _quadrature_weights(east_north),
        _quadrature_weights(east_north),
        _quadrature_weights(depths),
        _quadrature_weights(masses),
    )
    states: list[PointAnomalousMass] = []
    weights: list[float] = []
    for east_index, east in enumerate(east_north):
        for north_index, north in enumerate(east_north):
            for depth_index, target_depth in enumerate(depths):
                for mass_index, target_mass in enumerate(masses):
                    states.append(PointAnomalousMass(east, north, target_depth, target_mass))
                    weights.append(
                        axis_weights[0][east_index]
                        * axis_weights[1][north_index]
                        * axis_weights[2][depth_index]
                        * axis_weights[3][mass_index]
                    )
    total = sum(weights)
    return DiscreteTargetPrior(tuple(states), tuple(weight / total for weight in weights))


def stable_realization_seed(plan: SyntheticSweepPlan, cell: SweepCell, index: int) -> int:
    """Derive a loop-order-independent seed from the immutable plan and cell identity."""

    payload = json.dumps(
        {"plan": asdict(plan), "cell": asdict(cell), "realization_index": index},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8])


def wilson_interval_95(successes: int, trials: int) -> tuple[float, float]:
    """Return a 95% Wilson binomial interval."""

    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Wilson interval requires 0 <= successes <= positive trials")
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1.0 + z**2 / trials
    centre = (proportion + z**2 / (2.0 * trials)) / denominator
    margin = z * sqrt(proportion * (1.0 - proportion) / trials + z**2 / (4.0 * trials**2))
    return centre - margin / denominator, centre + margin / denominator


def _covered(value: float, lower: float, upper: float) -> bool:
    return lower <= value <= upper


def _mean_and_standard_error(values: list[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("Monte Carlo summary requires at least one realization")
    return fmean(values), 0.0 if len(values) == 1 else stdev(values) / sqrt(len(values))


def _marginal_coverages(
    result: DiscreteInversionResult, target: SphereDensityContrast
) -> tuple[MarginalCoverage, ...]:
    values: tuple[tuple[ParameterName, float, PosteriorMarginal], ...] = (
        ("east_m", target.center_east_m, result.east_marginal_m),
        ("north_m", target.center_north_m, result.north_marginal_m),
        ("depth_m", target.center_down_m, result.depth_marginal_m),
        ("anomalous_mass_kg", target.anomalous_mass_kg, result.anomalous_mass_marginal_kg),
    )
    rows: list[MarginalCoverage] = []
    for parameter, truth, marginal in values:
        intervals: tuple[tuple[CredibleLevel, float, float], ...] = (
            (50, marginal.lower_25_percent, marginal.upper_75_percent),
            (90, marginal.lower_5_percent, marginal.upper_95_percent),
            (95, marginal.lower_2_5_percent, marginal.upper_97_5_percent),
        )
        rows.extend(
            MarginalCoverage(parameter, level, _covered(truth, lower, upper))
            for level, lower, upper in intervals
        )
    return tuple(rows)


def run_synthetic_sweep(plan: SyntheticSweepPlan) -> SyntheticSweepBundle:
    """Run the declared matched-model sweep without implying QSL field performance."""

    prior = canonical_target_prior(plan)
    density = plan.reference_anomalous_mass_kg / ((4.0 / 3.0) * pi * plan.target_radius_m**3)
    reference = SphereDensityContrast(
        0.0, 0.0, plan.reference_depth_m, plan.target_radius_m, density
    )
    rows: list[SweepRealization] = []
    for cell in expand_sweep_cells(plan):
        spacing = plan.reference_depth_m * cell.spacing_ratio
        white_noise = noise_standard_deviation_for_peak_snr(
            reference, cell.peak_signal_to_noise_ratio
        )
        design = GridSurveyDesign(
            0.0,
            0.0,
            2.0 * plan.reference_depth_m,
            spacing,
            cell.independent_deployments,
            1,
        )
        target = None
        if cell.truth_family == "m1_uniform_sphere":
            assert cell.target_east_ratio is not None and cell.target_north_ratio is not None
            target = SphereDensityContrast(
                plan.reference_depth_m * cell.target_east_ratio,
                plan.reference_depth_m * cell.target_north_ratio,
                plan.reference_depth_m,
                plan.target_radius_m,
                density,
            )
        assumptions = InversionAssumptions(
            white_noise,
            GaussianNuisancePrior(
                white_noise * plan.common_offset_to_white_noise_ratio,
                white_noise
                * plan.east_slope_across_reference_depth_to_white_noise_ratio
                / plan.reference_depth_m,
                white_noise
                * plan.north_slope_across_reference_depth_to_white_noise_ratio
                / plan.reference_depth_m,
                white_noise * plan.deployment_offset_to_white_noise_ratio,
            ),
            plan.prior_probability_m1,
        )
        for index in range(plan.realizations_per_cell):
            seed = stable_realization_seed(plan, cell, index)
            generated = generate_sphere_observations(
                target=target,
                design=design,
                noise=SyntheticNoiseModel(
                    white_noise,
                    white_noise * plan.deployment_offset_to_white_noise_ratio,
                ),
                seed=seed,
            )
            nuisance_random = Random(seed ^ 0xD1B54A32D192ED03)
            common_offset = nuisance_random.gauss(
                0.0, white_noise * plan.common_offset_to_white_noise_ratio
            )
            east_slope = nuisance_random.gauss(
                0.0,
                white_noise
                * plan.east_slope_across_reference_depth_to_white_noise_ratio
                / plan.reference_depth_m,
            )
            north_slope = nuisance_random.gauss(
                0.0,
                white_noise
                * plan.north_slope_across_reference_depth_to_white_noise_ratio
                / plan.reference_depth_m,
            )
            observations = tuple(
                replace(
                    row,
                    gravity_down_m_s2=(
                        row.gravity_down_m_s2
                        + common_offset
                        + east_slope * row.point.east_m
                        + north_slope * row.point.north_m
                    ),
                )
                for row in generated
            )
            result = invert_point_anomalous_mass(observations, prior, assumptions)
            training, held_out = split_maximum_north_line(observations)
            held_out_prediction = predict_point_anomalous_mass(
                training,
                prediction_requests(held_out),
                prior,
                assumptions,
            )
            held_out_score = score_posterior_predictive(held_out_prediction, held_out)
            horizontal_error = depth_error = mass_error = None
            coverage: tuple[MarginalCoverage, ...] = ()
            if target is not None:
                horizontal_error = sqrt(
                    (result.map_state_given_m1.center_east_m - target.center_east_m) ** 2
                    + (result.map_state_given_m1.center_north_m - target.center_north_m) ** 2
                )
                depth_error = result.map_state_given_m1.center_down_m - target.center_down_m
                mass_error = (
                    result.map_state_given_m1.anomalous_mass_kg - target.anomalous_mass_kg
                ) / abs(target.anomalous_mass_kg)
                coverage = _marginal_coverages(result, target)
            rows.append(
                SweepRealization(
                    cell,
                    index,
                    seed,
                    len(observations),
                    white_noise,
                    common_offset,
                    east_slope,
                    north_slope,
                    result.posterior_probability_m1,
                    result.log_bayes_factor_m1_over_m0,
                    result.posterior_probability_m1
                    >= plan.detection_posterior_probability_threshold,
                    horizontal_error,
                    depth_error,
                    mass_error,
                    coverage,
                    result.boundary_probability,
                    result.effective_state_count,
                    held_out_score,
                    truth_model_family=(
                        "no_target_background_and_noise"
                        if target is None
                        else "newtonian_uniform_sphere_exterior"
                    ),
                )
            )
    aggregates: list[SweepAggregate] = []
    for cell in expand_sweep_cells(plan):
        selected = [row for row in rows if row.cell == cell]
        positives = sum(row.detected for row in selected)
        lower, upper = wilson_interval_95(positives, len(selected))
        horizontal = [
            row.horizontal_localization_error_m
            for row in selected
            if row.horizontal_localization_error_m is not None
        ]
        depth_errors = [abs(row.depth_error_m) for row in selected if row.depth_error_m is not None]
        mass_errors = [
            abs(row.anomalous_mass_relative_error)
            for row in selected
            if row.anomalous_mass_relative_error is not None
        ]
        coverage_summaries: list[CoverageAggregate] = []
        if cell.truth_family == "m1_uniform_sphere":
            for parameter in PARAMETER_NAMES:
                for level in CREDIBLE_LEVELS:
                    indicators = [
                        item.covered
                        for row in selected
                        for item in row.marginal_coverage
                        if item.parameter == parameter and item.credible_level == level
                    ]
                    covered_count = sum(indicators)
                    coverage_lower, coverage_upper = wilson_interval_95(
                        covered_count, len(indicators)
                    )
                    coverage_summaries.append(
                        CoverageAggregate(
                            parameter,
                            level,
                            covered_count,
                            covered_count / len(indicators),
                            coverage_lower,
                            coverage_upper,
                        )
                    )
        predictive_scores = [row.held_out_predictive_score for row in selected]
        rmse_mean, rmse_standard_error = _mean_and_standard_error(
            [score.root_mean_squared_error_m_s2 for score in predictive_scores]
        )
        coverage_50_mean, coverage_50_standard_error = _mean_and_standard_error(
            [score.coverage_fraction_50 for score in predictive_scores]
        )
        coverage_90_mean, coverage_90_standard_error = _mean_and_standard_error(
            [score.coverage_fraction_90 for score in predictive_scores]
        )
        coverage_95_mean, coverage_95_standard_error = _mean_and_standard_error(
            [score.coverage_fraction_95 for score in predictive_scores]
        )
        predictive_aggregate = PredictiveAggregate(
            rmse_mean,
            rmse_standard_error,
            fmean(score.standardized_residual_root_mean_square for score in predictive_scores),
            coverage_50_mean,
            coverage_50_standard_error,
            coverage_90_mean,
            coverage_90_standard_error,
            coverage_95_mean,
            coverage_95_standard_error,
            fmean(score.mean_interval_width_50_m_s2 for score in predictive_scores),
            fmean(score.mean_interval_width_90_m_s2 for score in predictive_scores),
            fmean(score.mean_interval_width_95_m_s2 for score in predictive_scores),
        )
        aggregates.append(
            SweepAggregate(
                cell,
                len(selected),
                positives,
                positives / len(selected),
                lower,
                upper,
                fmean(horizontal) if horizontal else None,
                fmean(depth_errors) if depth_errors else None,
                fmean(mass_errors) if mass_errors else None,
                tuple(coverage_summaries),
                predictive_aggregate,
            )
        )
    return SyntheticSweepBundle(plan, tuple(rows), tuple(aggregates))


def write_content_addressed_bundle(bundle: SyntheticSweepBundle, output_root: Path) -> Path:
    """Write canonical JSON under its SHA-256 identity and return the bundle directory."""

    return write_content_addressed_payload(asdict(bundle), output_root, PROVENANCE)
