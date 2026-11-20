"""Paired synthetic study of incremental gravitational acquisition packages."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from math import fsum, log, sqrt
from pathlib import Path
from random import Random
from statistics import fmean
from typing import Literal

from ailtir_qs.inference import (
    ChannelNoiseModel,
    DiscreteTargetPrior,
    JointStatePosterior,
    infer_prepared_joint_states,
    predict_latent_responses,
    prepare_joint_model,
    score_latent_responses,
)
from ailtir_qs.physics import ObservationPoint, PointAnomalousMass
from ailtir_qs.studies.bundles import write_content_addressed_payload
from ailtir_qs.studies.observable_acquisition import (
    ObservableRequest,
    SyntheticObservableOutcome,
    observable_response,
)
from ailtir_qs.studies.observable_value import (
    CLAIM_BOUNDARY,
    AcquisitionPackageSpec,
    ObservableValuePlan,
    PackageName,
    ScalarObservableSpec,
    scientific_plan_sha256,
)

TruthFamily = Literal["m0_no_target", "m1_point_anomalous_mass"]
ResolutionStatus = Literal["resolved_improvement", "no_resolved_difference", "resolved_degradation"]


@dataclass(frozen=True, slots=True)
class ObservableNoiseRecord:
    """One scalar channel's reference peak and resulting SI noise scale."""

    observable: ScalarObservableSpec
    reference_peak_absolute_si: float
    peak_signal_to_noise_ratio: float
    white_standard_deviation_si: float


@dataclass(frozen=True, slots=True)
class ObservableComparisonCell:
    """One baseline-SNR, acquisition-package, and addition-SNR comparison."""

    baseline_peak_signal_to_noise_ratio: float
    package_name: PackageName
    addition_peak_signal_to_noise_ratio: float


@dataclass(frozen=True, slots=True)
class MetricSnapshot:
    """One posterior's predeclared metrics for one truth realization."""

    true_joint_state_log_score_bits: float
    detected: bool
    joint_entropy_bits: float
    horizontal_localization_error_m: float | None
    absolute_depth_error_m: float | None
    absolute_mass_relative_error: float | None
    boundary_probability_given_m1: float
    held_out_latent_down_rmse_m_s2: float
    held_out_latent_down_coverage_fraction_90: float


@dataclass(frozen=True, slots=True)
class ObservableComparisonRealization:
    """Paired baseline and augmented results sharing truth and baseline bytes."""

    cell: ObservableComparisonCell
    truth_family: TruthFamily
    realization_index: int
    truth_state_index: int | None
    baseline_measurement_count: int
    addition_measurement_count: int
    baseline: MetricSnapshot
    augmented: MetricSnapshot
    provenance: str = CLAIM_BOUNDARY


@dataclass(frozen=True, slots=True)
class PairedEstimate:
    """Mean paired difference and deterministic percentile-bootstrap interval."""

    mean: float
    lower_95: float
    upper_95: float


@dataclass(frozen=True, slots=True)
class ObservableComparisonAggregate:
    """Incremental value summary for one declared acquisition package cell."""

    cell: ObservableComparisonCell
    m0_realizations: int
    m1_realizations: int
    baseline_measurement_count: int
    addition_measurement_count: int
    component_count: int
    height_count: int
    channel_noise: tuple[ObservableNoiseRecord, ...]
    baseline_mean_log_score_bits: float
    augmented_mean_log_score_bits: float
    log_score_improvement_bits: PairedEstimate
    log_score_status: ResolutionStatus
    baseline_detection_rate: float
    augmented_detection_rate: float
    detection_rate_change: PairedEstimate
    baseline_false_positive_rate: float
    augmented_false_positive_rate: float
    false_positive_rate_reduction: PairedEstimate
    baseline_mean_horizontal_error_m: float
    augmented_mean_horizontal_error_m: float
    horizontal_error_reduction_m: PairedEstimate
    baseline_mean_absolute_depth_error_m: float
    augmented_mean_absolute_depth_error_m: float
    depth_error_reduction_m: PairedEstimate
    baseline_mean_absolute_mass_relative_error: float
    augmented_mean_absolute_mass_relative_error: float
    mass_error_reduction: PairedEstimate
    baseline_mean_joint_entropy_bits: float
    augmented_mean_joint_entropy_bits: float
    entropy_reduction_bits: PairedEstimate
    baseline_mean_held_out_rmse_m_s2: float
    augmented_mean_held_out_rmse_m_s2: float
    held_out_rmse_reduction_m_s2: PairedEstimate
    held_out_rmse_relative_improvement: float
    held_out_rmse_status: ResolutionStatus
    baseline_mean_held_out_coverage_90: float
    augmented_mean_held_out_coverage_90: float
    held_out_coverage_change: PairedEstimate
    provenance: str = CLAIM_BOUNDARY


@dataclass(frozen=True, slots=True)
class ObservableValueBundle:
    """Frozen plan, paired realizations, and acquisition-package aggregates."""

    plan: ObservableValuePlan
    scientific_plan_sha256: str
    realizations: tuple[ObservableComparisonRealization, ...]
    aggregates: tuple[ObservableComparisonAggregate, ...]
    claim_boundary: str = CLAIM_BOUNDARY
    comparison_scope: str = "declared_acquisition_packages_not_intrinsic_sensor_ranking"
    held_out_quantity: str = "latent_noiseless_surface_downward_acceleration"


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
    total = fsum(widths)
    return tuple(width / total for width in widths)


def observable_target_prior(plan: ObservableValuePlan) -> DiscreteTargetPrior:
    """Return the frozen 625-state quadrature prior."""

    horizontal = tuple(
        plan.reference_depth_m * value for value in plan.prior_horizontal_position_ratios
    )
    depths = tuple(plan.reference_depth_m * value for value in plan.prior_depth_ratios)
    mass = abs(plan.reference_anomalous_mass_kg)
    masses = tuple(-mass * value for value in reversed(plan.prior_anomalous_mass_magnitude_ratios))
    axes = (horizontal, horizontal, depths, masses)
    weights = tuple(_quadrature_weights(axis) for axis in axes)
    states: list[PointAnomalousMass] = []
    probabilities: list[float] = []
    for east_index, east in enumerate(horizontal):
        for north_index, north in enumerate(horizontal):
            for depth_index, depth in enumerate(depths):
                for mass_index, target_mass in enumerate(masses):
                    states.append(PointAnomalousMass(east, north, depth, target_mass))
                    probabilities.append(
                        weights[0][east_index]
                        * weights[1][north_index]
                        * weights[2][depth_index]
                        * weights[3][mass_index]
                    )
    total = fsum(probabilities)
    return DiscreteTargetPrior(tuple(states), tuple(value / total for value in probabilities))


def _grid_families(plan: ObservableValuePlan) -> tuple[tuple[int, float, float], ...]:
    intervals = round(2.0 * plan.grid_half_width_m / plan.grid_spacing_m)
    start = -plan.grid_half_width_m
    return tuple(
        (
            north_index * (intervals + 1) + east_index,
            start + east_index * plan.grid_spacing_m,
            start + north_index * plan.grid_spacing_m,
        )
        for north_index in range(intervals + 1)
        for east_index in range(intervals + 1)
    )


def _requests(
    plan: ObservableValuePlan, channels: tuple[ScalarObservableSpec, ...], *, held_out: bool
) -> tuple[ObservableRequest, ...]:
    families = _grid_families(plan)
    maximum_north = max(north for _, _, north in families)
    return tuple(
        ObservableRequest(
            family_index,
            ObservationPoint(east, north, channel.observation_down_m),
            channel,
            0,
            0,
        )
        for family_index, east, north in families
        if (north == maximum_north) == held_out
        for channel in channels
    )


def _reference_target(plan: ObservableValuePlan) -> PointAnomalousMass:
    return PointAnomalousMass(0.0, 0.0, plan.reference_depth_m, plan.reference_anomalous_mass_kg)


def _noise_models(
    plan: ObservableValuePlan,
    channels: tuple[ScalarObservableSpec, ...],
    peak_snr: float,
) -> tuple[tuple[ChannelNoiseModel, ...], tuple[ObservableNoiseRecord, ...]]:
    reference = _reference_target(plan)
    families = _grid_families(plan)
    models: list[ChannelNoiseModel] = []
    records: list[ObservableNoiseRecord] = []
    for channel in channels:
        peak = max(
            abs(
                observable_response(
                    reference,
                    ObservableRequest(
                        family_index,
                        ObservationPoint(east, north, channel.observation_down_m),
                        channel,
                        0,
                        0,
                    ),
                )
            )
            for family_index, east, north in families
        )
        if peak <= 0.0:
            raise RuntimeError("reference target produced a zero channel peak")
        white = peak / peak_snr
        models.append(
            ChannelNoiseModel(
                channel,
                white,
                white * plan.channel_offset_to_white_noise_ratio,
                white
                * plan.channel_east_slope_across_depth_to_white_noise_ratio
                / plan.reference_depth_m,
                white
                * plan.channel_north_slope_across_depth_to_white_noise_ratio
                / plan.reference_depth_m,
                white * plan.channel_deployment_offset_to_white_noise_ratio,
            )
        )
        records.append(ObservableNoiseRecord(channel, peak, peak_snr, white))
    return tuple(models), tuple(records)


def _seed(plan: ObservableValuePlan, *parts: object) -> int:
    canonical = json.dumps(
        {"scientific_plan": scientific_plan_sha256(plan), "parts": parts},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return int.from_bytes(hashlib.sha256(canonical).digest()[:8])


def _truth_state_index(
    plan: ObservableValuePlan, prior: DiscreteTargetPrior, realization_index: int
) -> int:
    random = Random(_seed(plan, "truth", realization_index))
    return random.choices(range(len(prior.states)), weights=prior.probabilities, k=1)[0]


def _generate_outcomes(
    plan: ObservableValuePlan,
    requests: tuple[ObservableRequest, ...],
    target: PointAnomalousMass | None,
    models: tuple[ChannelNoiseModel, ...],
    seed_scope: tuple[object, ...],
) -> tuple[SyntheticObservableOutcome, ...]:
    lookup = {
        (model.observable.name, model.observable.observation_down_m): model for model in models
    }
    nuisance: dict[tuple[str, float], tuple[float, float, float, float]] = {}
    for key, model in lookup.items():
        random = Random(_seed(plan, *seed_scope, "nuisance", *key))
        nuisance[key] = (
            random.gauss(0.0, model.offset_standard_deviation_si),
            random.gauss(0.0, model.east_slope_standard_deviation_si_per_m),
            random.gauss(0.0, model.north_slope_standard_deviation_si_per_m),
            random.gauss(0.0, model.deployment_offset_standard_deviation_si),
        )
    outcomes: list[SyntheticObservableOutcome] = []
    for request in requests:
        key = (request.observable.name, request.observable.observation_down_m)
        model = lookup[key]
        offset, east_slope, north_slope, deployment = nuisance[key]
        white_random = Random(
            _seed(
                plan,
                *seed_scope,
                "white",
                *key,
                request.horizontal_family_index,
                request.deployment_index,
                request.technical_repeat_index,
            )
        )
        white = white_random.gauss(0.0, model.white_standard_deviation_si)
        noiseless = observable_response(target, request)
        east_background = east_slope * request.point.east_m
        north_background = north_slope * request.point.north_m
        observed = noiseless + offset + east_background + north_background + deployment + white
        outcomes.append(
            SyntheticObservableOutcome(
                request,
                observed,
                noiseless,
                offset,
                east_background,
                north_background,
                deployment,
                white,
            )
        )
    return tuple(outcomes)


def _posterior_mean_error(
    posterior: JointStatePosterior,
    prior: DiscreteTargetPrior,
    truth: PointAnomalousMass,
) -> tuple[float, float, float]:
    weights = posterior.conditional_m1_state_probabilities
    east = fsum(
        weight * state.center_east_m for weight, state in zip(weights, prior.states, strict=True)
    )
    north = fsum(
        weight * state.center_north_m for weight, state in zip(weights, prior.states, strict=True)
    )
    depth = fsum(
        weight * state.center_down_m for weight, state in zip(weights, prior.states, strict=True)
    )
    mass = fsum(
        weight * state.anomalous_mass_kg
        for weight, state in zip(weights, prior.states, strict=True)
    )
    return (
        sqrt((east - truth.center_east_m) ** 2 + (north - truth.center_north_m) ** 2),
        abs(depth - truth.center_down_m),
        abs(mass - truth.anomalous_mass_kg) / abs(truth.anomalous_mass_kg),
    )


def _snapshot(
    plan: ObservableValuePlan,
    posterior: JointStatePosterior,
    prior: DiscreteTargetPrior,
    truth_state_index: int | None,
    held_out_requests: tuple[ObservableRequest, ...],
) -> MetricSnapshot:
    joint_index = 0 if truth_state_index is None else truth_state_index + 1
    log_score = -posterior.joint_log_probabilities[joint_index] / log(2.0)
    target = None if truth_state_index is None else prior.states[truth_state_index]
    horizontal = depth = mass = None
    if target is not None:
        horizontal, depth, mass = _posterior_mean_error(posterior, prior, target)
    predictions = predict_latent_responses(posterior, prior, held_out_requests)
    truths = tuple(observable_response(target, request) for request in held_out_requests)
    predictive = score_latent_responses(predictions, truths)
    return MetricSnapshot(
        log_score,
        posterior.posterior_probability_m1 >= plan.detection_posterior_probability_threshold,
        posterior.joint_entropy_bits,
        horizontal,
        depth,
        mass,
        posterior.boundary_probability_given_m1,
        predictive.root_mean_squared_error_si,
        predictive.coverage_fraction_90,
    )


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = min(round(probability * (len(ordered) - 1)), len(ordered) - 1)
    return ordered[index]


def _paired_estimate(values: list[float], bootstrap_replicates: int, seed: int) -> PairedEstimate:
    if not values:
        raise ValueError("paired estimate requires values")
    random = Random(seed)
    bootstrap = [fmean(random.choice(values) for _ in values) for _ in range(bootstrap_replicates)]
    return PairedEstimate(
        fmean(values), _percentile(bootstrap, 0.025), _percentile(bootstrap, 0.975)
    )


def _status(estimate: PairedEstimate, practical_threshold: float) -> ResolutionStatus:
    if estimate.lower_95 > 0.0 and estimate.mean >= practical_threshold:
        return "resolved_improvement"
    if estimate.upper_95 < 0.0 and estimate.mean <= -practical_threshold:
        return "resolved_degradation"
    return "no_resolved_difference"


def _mean_optional(rows: list[MetricSnapshot], attribute: str) -> float:
    values = [getattr(row, attribute) for row in rows]
    if any(value is None for value in values):
        raise RuntimeError("M1 metric unexpectedly missing")
    return fmean(float(value) for value in values)


def _aggregate_cell(
    plan: ObservableValuePlan,
    cell: ObservableComparisonCell,
    rows: list[ObservableComparisonRealization],
    noise: tuple[ObservableNoiseRecord, ...],
    package: AcquisitionPackageSpec,
) -> ObservableComparisonAggregate:
    m0 = [row for row in rows if row.truth_family == "m0_no_target"]
    m1 = [row for row in rows if row.truth_family == "m1_point_anomalous_mass"]
    all_baseline = [row.baseline for row in rows]
    all_augmented = [row.augmented for row in rows]
    baseline_m1 = [row.baseline for row in m1]
    augmented_m1 = [row.augmented for row in m1]
    baseline_m0 = [row.baseline for row in m0]
    augmented_m0 = [row.augmented for row in m0]

    def paired(
        selected: list[ObservableComparisonRealization],
        attribute: str,
        *,
        baseline_minus_augmented: bool,
    ) -> PairedEstimate:
        differences = []
        for row in selected:
            baseline_value = getattr(row.baseline, attribute)
            augmented_value = getattr(row.augmented, attribute)
            if baseline_value is None or augmented_value is None:
                raise RuntimeError("paired metric unexpectedly missing")
            difference = float(baseline_value) - float(augmented_value)
            differences.append(difference if baseline_minus_augmented else -difference)
        return _paired_estimate(
            differences,
            plan.bootstrap_replicates,
            _seed(plan, "bootstrap", asdict(cell), attribute, baseline_minus_augmented),
        )

    log_improvement = paired(rows, "true_joint_state_log_score_bits", baseline_minus_augmented=True)
    rmse_improvement = paired(m1, "held_out_latent_down_rmse_m_s2", baseline_minus_augmented=True)
    baseline_rmse = fmean(row.held_out_latent_down_rmse_m_s2 for row in baseline_m1)
    relative_rmse = rmse_improvement.mean / baseline_rmse if baseline_rmse > 0.0 else 0.0
    heights = {channel.observation_down_m for channel in package.channels}
    return ObservableComparisonAggregate(
        cell,
        len(m0),
        len(m1),
        rows[0].baseline_measurement_count,
        rows[0].addition_measurement_count,
        len(package.channels),
        len(heights),
        noise,
        fmean(row.true_joint_state_log_score_bits for row in all_baseline),
        fmean(row.true_joint_state_log_score_bits for row in all_augmented),
        log_improvement,
        _status(log_improvement, plan.resolved_log_score_improvement_bits),
        fmean(float(row.detected) for row in baseline_m1),
        fmean(float(row.detected) for row in augmented_m1),
        paired(m1, "detected", baseline_minus_augmented=False),
        fmean(float(row.detected) for row in baseline_m0),
        fmean(float(row.detected) for row in augmented_m0),
        paired(m0, "detected", baseline_minus_augmented=True),
        _mean_optional(baseline_m1, "horizontal_localization_error_m"),
        _mean_optional(augmented_m1, "horizontal_localization_error_m"),
        paired(m1, "horizontal_localization_error_m", baseline_minus_augmented=True),
        _mean_optional(baseline_m1, "absolute_depth_error_m"),
        _mean_optional(augmented_m1, "absolute_depth_error_m"),
        paired(m1, "absolute_depth_error_m", baseline_minus_augmented=True),
        _mean_optional(baseline_m1, "absolute_mass_relative_error"),
        _mean_optional(augmented_m1, "absolute_mass_relative_error"),
        paired(m1, "absolute_mass_relative_error", baseline_minus_augmented=True),
        fmean(row.joint_entropy_bits for row in all_baseline),
        fmean(row.joint_entropy_bits for row in all_augmented),
        paired(rows, "joint_entropy_bits", baseline_minus_augmented=True),
        baseline_rmse,
        fmean(row.held_out_latent_down_rmse_m_s2 for row in augmented_m1),
        rmse_improvement,
        relative_rmse,
        _status(
            PairedEstimate(
                relative_rmse,
                rmse_improvement.lower_95 / baseline_rmse if baseline_rmse > 0.0 else 0.0,
                rmse_improvement.upper_95 / baseline_rmse if baseline_rmse > 0.0 else 0.0,
            ),
            plan.resolved_predictive_rmse_relative_improvement,
        ),
        fmean(row.held_out_latent_down_coverage_fraction_90 for row in baseline_m1),
        fmean(row.held_out_latent_down_coverage_fraction_90 for row in augmented_m1),
        paired(m1, "held_out_latent_down_coverage_fraction_90", baseline_minus_augmented=False),
    )


def run_observable_value_study(plan: ObservableValuePlan) -> ObservableValueBundle:
    """Run paired baseline-versus-addition comparisons under the frozen contract."""

    prior = observable_target_prior(plan)
    baseline_channel = (ScalarObservableSpec("g_d", "m/s^2", 0.0),)
    baseline_requests = _requests(plan, baseline_channel, held_out=False)
    held_out_requests = _requests(plan, baseline_channel, held_out=True)
    rows: list[ObservableComparisonRealization] = []
    noise_by_cell: dict[ObservableComparisonCell, tuple[ObservableNoiseRecord, ...]] = {}
    truth_families: tuple[TruthFamily, ...] = (
        "m0_no_target",
        "m1_point_anomalous_mass",
    )

    for baseline_snr in plan.baseline_peak_signal_to_noise_ratios:
        baseline_models, _ = _noise_models(plan, baseline_channel, baseline_snr)
        baseline_prepared = prepare_joint_model(baseline_requests, prior, baseline_models)
        baseline_cache: dict[
            tuple[TruthFamily, int],
            tuple[
                PointAnomalousMass | None, tuple[SyntheticObservableOutcome, ...], MetricSnapshot
            ],
        ] = {}
        for truth_family in truth_families:
            for realization_index in range(plan.realizations_per_truth_family):
                truth_index = (
                    None
                    if truth_family == "m0_no_target"
                    else _truth_state_index(plan, prior, realization_index)
                )
                target = None if truth_index is None else prior.states[truth_index]
                baseline_outcomes = _generate_outcomes(
                    plan,
                    baseline_requests,
                    target,
                    baseline_models,
                    ("baseline", baseline_snr, truth_family, realization_index),
                )
                posterior = infer_prepared_joint_states(
                    baseline_outcomes, baseline_prepared, plan.prior_probability_m1
                )
                baseline_cache[(truth_family, realization_index)] = (
                    target,
                    baseline_outcomes,
                    _snapshot(plan, posterior, prior, truth_index, held_out_requests),
                )

        for package in plan.additions:
            addition_requests = _requests(plan, package.channels, held_out=False)
            for addition_snr in plan.addition_peak_signal_to_noise_ratios:
                cell = ObservableComparisonCell(baseline_snr, package.name, addition_snr)
                addition_models, noise_records = _noise_models(plan, package.channels, addition_snr)
                noise_by_cell[cell] = noise_records
                prepared = prepare_joint_model(
                    (*baseline_requests, *addition_requests),
                    prior,
                    (*baseline_models, *addition_models),
                )
                for truth_family in truth_families:
                    for realization_index in range(plan.realizations_per_truth_family):
                        target, baseline_outcomes, baseline_snapshot = baseline_cache[
                            (truth_family, realization_index)
                        ]
                        truth_index = (
                            None
                            if truth_family == "m0_no_target"
                            else _truth_state_index(plan, prior, realization_index)
                        )
                        addition_outcomes = _generate_outcomes(
                            plan,
                            addition_requests,
                            target,
                            addition_models,
                            (
                                "addition",
                                package.name,
                                addition_snr,
                                truth_family,
                                realization_index,
                            ),
                        )
                        augmented = infer_prepared_joint_states(
                            (*baseline_outcomes, *addition_outcomes),
                            prepared,
                            plan.prior_probability_m1,
                        )
                        rows.append(
                            ObservableComparisonRealization(
                                cell,
                                truth_family,
                                realization_index,
                                truth_index,
                                len(baseline_outcomes),
                                len(addition_outcomes),
                                baseline_snapshot,
                                _snapshot(plan, augmented, prior, truth_index, held_out_requests),
                            )
                        )

    aggregates = tuple(
        _aggregate_cell(
            plan,
            cell,
            [row for row in rows if row.cell == cell],
            noise_by_cell[cell],
            next(package for package in plan.additions if package.name == cell.package_name),
        )
        for cell in noise_by_cell
    )
    return ObservableValueBundle(plan, scientific_plan_sha256(plan), tuple(rows), aggregates)


def write_observable_value_bundle(bundle: ObservableValueBundle, output_root: Path) -> Path:
    """Write a content-addressed observable-value bundle."""

    return write_content_addressed_payload(asdict(bundle), output_root, CLAIM_BOUNDARY)


def verify_observable_value_bundle(directory: Path, expected_plan_sha256: str) -> dict[str, object]:
    """Verify payload bytes, manifest members, claim boundary, and scientific plan identity."""

    bundle_bytes = (directory / "bundle.json").read_bytes()
    if not bundle_bytes.endswith(b"\n"):
        raise ValueError("observable-value bundle must end with one newline")
    canonical = bundle_bytes[:-1]
    bundle_hash = hashlib.sha256(canonical).hexdigest()
    if directory.name != bundle_hash:
        raise ValueError("observable-value directory does not match canonical payload hash")
    manifest_value: object = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest_value, dict):
        raise ValueError("observable-value manifest must be an object")
    members = manifest_value.get("members")
    if not isinstance(members, dict):
        raise ValueError("observable-value manifest members must be an object")
    if (
        manifest_value.get("bundle_sha256") != bundle_hash
        or members.get("bundle.json") != hashlib.sha256(bundle_bytes).hexdigest()
    ):
        raise ValueError("observable-value manifest does not authenticate payload bytes")
    if manifest_value.get("claim_boundary") != CLAIM_BOUNDARY:
        raise ValueError("observable-value manifest claim boundary mismatch")
    payload_value: object = json.loads(canonical)
    if not isinstance(payload_value, dict):
        raise ValueError("observable-value payload must be an object")
    if payload_value.get("claim_boundary") != CLAIM_BOUNDARY:
        raise ValueError("observable-value claim boundary mismatch")
    plan_value = payload_value.get("plan")
    if not isinstance(plan_value, dict):
        raise ValueError("observable-value plan must be an object")
    plan_without_code = dict(plan_value)
    plan_without_code.pop("code_identity", None)
    calculated_plan = hashlib.sha256(
        json.dumps(plan_without_code, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        calculated_plan != expected_plan_sha256
        or payload_value.get("scientific_plan_sha256") != expected_plan_sha256
    ):
        raise ValueError("observable-value scientific plan identity mismatch")
    return payload_value
