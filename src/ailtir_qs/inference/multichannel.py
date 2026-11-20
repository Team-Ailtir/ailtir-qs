"""Dimensionally whitened inference for heterogeneous gravitational channels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, log, log2, pi, sqrt

import numpy as np
import numpy.typing as npt

from ailtir_qs.inference.discrete import DiscreteTargetPrior
from ailtir_qs.physics import PointAnomalousMass
from ailtir_qs.studies.observable_acquisition import (
    ObservableRequest,
    SyntheticObservableOutcome,
    observable_response,
)
from ailtir_qs.studies.observable_value import ObservableName, ScalarObservableSpec

FloatArray = npt.NDArray[np.float64]
ChannelKey = tuple[ObservableName, float]


def channel_key(spec: ScalarObservableSpec) -> ChannelKey:
    """Return a scalar channel identity including its observation plane."""

    return spec.name, spec.observation_down_m


@dataclass(frozen=True, slots=True)
class ChannelNoiseModel:
    """Gaussian white noise and independent nuisance scales for one scalar channel."""

    observable: ScalarObservableSpec
    white_standard_deviation_si: float
    offset_standard_deviation_si: float
    east_slope_standard_deviation_si_per_m: float
    north_slope_standard_deviation_si_per_m: float
    deployment_offset_standard_deviation_si: float

    def __post_init__(self) -> None:
        values = (
            self.white_standard_deviation_si,
            self.offset_standard_deviation_si,
            self.east_slope_standard_deviation_si_per_m,
            self.north_slope_standard_deviation_si_per_m,
            self.deployment_offset_standard_deviation_si,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("channel noise and nuisance scales must be finite")
        if self.white_standard_deviation_si <= 0.0:
            raise ValueError("channel white-noise scale must be positive")
        if any(value < 0.0 for value in values[1:]):
            raise ValueError("channel nuisance scales must be non-negative")


@dataclass(frozen=True, slots=True)
class NuisanceDesign:
    """Raw dimensional nuisance coefficients and their channel ownership."""

    matrix: FloatArray
    column_channels: tuple[ChannelKey, ...]


@dataclass(frozen=True, slots=True)
class PreparedJointModel:
    """Responses and covariance terms fixed across paired synthetic realizations."""

    requests: tuple[ObservableRequest, ...]
    target_prior: DiscreteTargetPrior
    channel_noise_models: tuple[ChannelNoiseModel, ...]
    predictions_si: FloatArray
    white_standard_deviations_si: FloatArray
    nuisance_design_si: NuisanceDesign


@dataclass(frozen=True, slots=True)
class JointStatePosterior:
    """Posterior over M0 and every discrete M1 state."""

    joint_probabilities: tuple[float, ...]
    joint_log_probabilities: tuple[float, ...]
    conditional_m1_state_probabilities: tuple[float, ...]
    posterior_probability_m1: float
    log_evidence_m0: float
    log_evidence_m1: float
    map_state_given_m1: PointAnomalousMass
    joint_entropy_bits: float
    boundary_probability_given_m1: float


@dataclass(frozen=True, slots=True)
class LatentPredictivePoint:
    """Posterior summary for one noiseless gravitational response."""

    request: ObservableRequest
    mean_si: float
    lower_5_percent_si: float
    median_si: float
    upper_95_percent_si: float


@dataclass(frozen=True, slots=True)
class LatentPredictiveScore:
    """Held-out score for latent noiseless responses."""

    point_count: int
    root_mean_squared_error_si: float
    coverage_fraction_90: float


def _noise_lookup(models: Sequence[ChannelNoiseModel]) -> dict[ChannelKey, ChannelNoiseModel]:
    lookup = {channel_key(model.observable): model for model in models}
    if len(lookup) != len(models):
        raise ValueError("channel noise models must have unique channel identities")
    return lookup


def build_nuisance_design(
    requests: Sequence[ObservableRequest], models: Sequence[ChannelNoiseModel]
) -> NuisanceDesign:
    """Build channel-isolated dimensional nuisance columns for declared requests."""

    if not requests:
        raise ValueError("nuisance design requires requests")
    lookup = _noise_lookup(models)
    columns: list[FloatArray] = []
    owners: list[ChannelKey] = []
    for key in sorted({channel_key(request.observable) for request in requests}):
        if key not in lookup:
            raise ValueError("every requested channel requires a noise model")
        model = lookup[key]
        selected = np.asarray(
            [float(channel_key(request.observable) == key) for request in requests],
            dtype=np.float64,
        )
        selected_indices = tuple(int(index) for index in np.flatnonzero(selected))
        east_origin = float(np.mean([requests[index].point.east_m for index in selected_indices]))
        north_origin = float(np.mean([requests[index].point.north_m for index in selected_indices]))

        def add(values: FloatArray, scale: float, owner: ChannelKey = key) -> None:
            if scale > 0.0:
                columns.append(values * scale)
                owners.append(owner)

        add(selected, model.offset_standard_deviation_si)
        add(
            np.asarray(
                [
                    selected[index] * (request.point.east_m - east_origin)
                    for index, request in enumerate(requests)
                ],
                dtype=np.float64,
            ),
            model.east_slope_standard_deviation_si_per_m,
        )
        add(
            np.asarray(
                [
                    selected[index] * (request.point.north_m - north_origin)
                    for index, request in enumerate(requests)
                ],
                dtype=np.float64,
            ),
            model.north_slope_standard_deviation_si_per_m,
        )
        for deployment in sorted(
            {
                request.deployment_index
                for request in requests
                if channel_key(request.observable) == key
            }
        ):
            add(
                np.asarray(
                    [
                        float(
                            channel_key(request.observable) == key
                            and request.deployment_index == deployment
                        )
                        for request in requests
                    ],
                    dtype=np.float64,
                ),
                model.deployment_offset_standard_deviation_si,
            )
    matrix = np.column_stack(columns) if columns else np.empty((len(requests), 0), dtype=np.float64)
    return NuisanceDesign(matrix, tuple(owners))


def marginal_gaussian_log_likelihoods(
    observed_si: FloatArray,
    predictions_si: FloatArray,
    white_standard_deviations_si: FloatArray,
    nuisance_design_si: FloatArray,
) -> FloatArray:
    """Return Gaussian log likelihoods after dimensional whitening and nuisance marginalization."""

    if observed_si.ndim != 1 or predictions_si.ndim != 2:
        raise ValueError("observations must be a vector and predictions a matrix")
    if predictions_si.shape[0] != len(observed_si):
        raise ValueError("observation and prediction row counts must match")
    if white_standard_deviations_si.shape != observed_si.shape or np.any(
        ~np.isfinite(white_standard_deviations_si)
    ):
        raise ValueError("white-noise scales must be a finite vector matching observations")
    if np.any(white_standard_deviations_si <= 0.0):
        raise ValueError("white-noise scales must be positive")
    if nuisance_design_si.ndim != 2 or nuisance_design_si.shape[0] != len(observed_si):
        raise ValueError("nuisance design rows must match observations")
    if (
        np.any(~np.isfinite(observed_si))
        or np.any(~np.isfinite(predictions_si))
        or np.any(~np.isfinite(nuisance_design_si))
    ):
        raise ValueError("observations, predictions, and nuisance design must be finite")
    inverse_white = 1.0 / white_standard_deviations_si
    residuals = (observed_si[:, np.newaxis] - predictions_si) * inverse_white[:, np.newaxis]
    standardized_nuisance = nuisance_design_si * inverse_white[:, np.newaxis]
    quadratic = np.sum(residuals * residuals, axis=0)
    log_determinant = 0.0
    if standardized_nuisance.shape[1] > 0:
        precision_update = np.eye(standardized_nuisance.shape[1], dtype=np.float64)
        precision_update += standardized_nuisance.T @ standardized_nuisance
        cholesky = np.linalg.cholesky(precision_update)
        projected = standardized_nuisance.T @ residuals
        solved = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, projected))
        quadratic -= np.sum(projected * solved, axis=0)
        log_determinant = 2.0 * float(np.sum(np.log(np.diag(cholesky))))
    log_determinant += 2.0 * float(np.sum(np.log(white_standard_deviations_si)))
    normalizer = len(observed_si) * log(2.0 * pi) + log_determinant
    return np.asarray(-0.5 * (quadratic + normalizer), dtype=np.float64)


def prepare_joint_model(
    requests: Sequence[ObservableRequest],
    target_prior: DiscreteTargetPrior,
    channel_noise_models: Sequence[ChannelNoiseModel],
) -> PreparedJointModel:
    """Prepare fixed response and covariance arrays for repeated paired inference."""

    request_tuple = tuple(requests)
    if not request_tuple:
        raise ValueError("joint model requires requests")
    model_tuple = tuple(channel_noise_models)
    lookup = _noise_lookup(model_tuple)
    requested_keys = {channel_key(request.observable) for request in request_tuple}
    if not requested_keys <= lookup.keys():
        raise ValueError("every requested channel requires a noise model")
    predictions = np.zeros((len(request_tuple), len(target_prior.states) + 1), dtype=np.float64)
    for row_index, request in enumerate(request_tuple):
        predictions[row_index, 1:] = np.asarray(
            [observable_response(state, request) for state in target_prior.states],
            dtype=np.float64,
        )
    white = np.asarray(
        [
            lookup[channel_key(request.observable)].white_standard_deviation_si
            for request in request_tuple
        ],
        dtype=np.float64,
    )
    nuisance = build_nuisance_design(request_tuple, model_tuple)
    return PreparedJointModel(
        request_tuple, target_prior, model_tuple, predictions, white, nuisance
    )


def _logsumexp(values: FloatArray) -> float:
    maximum = float(np.max(values))
    return maximum + log(float(np.sum(np.exp(values - maximum))))


def _boundary_mask(prior: DiscreteTargetPrior) -> npt.NDArray[np.bool_]:
    axes = (
        np.asarray([state.center_east_m for state in prior.states]),
        np.asarray([state.center_north_m for state in prior.states]),
        np.asarray([state.center_down_m for state in prior.states]),
        np.asarray([state.anomalous_mass_kg for state in prior.states]),
    )
    boundary = np.zeros(len(prior.states), dtype=np.bool_)
    for values in axes:
        if len(np.unique(values)) > 1:
            boundary |= (values == np.min(values)) | (values == np.max(values))
    return boundary


def infer_prepared_joint_states(
    outcomes: Sequence[SyntheticObservableOutcome],
    prepared: PreparedJointModel,
    prior_probability_m1: float,
) -> JointStatePosterior:
    """Infer the joint M0/M1-state posterior for outcomes matching a prepared model."""

    if not 0.0 < prior_probability_m1 < 1.0:
        raise ValueError("M1 prior probability must lie strictly between zero and one")
    outcome_tuple = tuple(outcomes)
    if tuple(row.request for row in outcome_tuple) != prepared.requests:
        raise ValueError("outcome requests must exactly match the prepared model")
    observed = np.asarray([row.observed_value_si for row in outcome_tuple], dtype=np.float64)
    log_likelihoods = marginal_gaussian_log_likelihoods(
        observed,
        prepared.predictions_si,
        prepared.white_standard_deviations_si,
        prepared.nuisance_design_si.matrix,
    )
    state_prior = np.asarray(prepared.target_prior.probabilities, dtype=np.float64)
    log_joint_prior = np.concatenate(
        (
            np.asarray([log(1.0 - prior_probability_m1)]),
            log(prior_probability_m1) + np.log(state_prior),
        )
    )
    log_joint = log_likelihoods + log_joint_prior
    log_evidence = _logsumexp(log_joint)
    log_posterior = log_joint - log_evidence
    joint = np.exp(log_posterior)
    posterior_m1 = float(np.sum(joint[1:]))
    state_log_joint = log_likelihoods[1:] + np.log(state_prior)
    log_evidence_m1 = _logsumexp(state_log_joint)
    conditional = np.exp(state_log_joint - log_evidence_m1)
    entropy = -sum(
        float(probability) * log2(float(probability)) for probability in joint if probability > 0.0
    )
    boundary = _boundary_mask(prepared.target_prior)
    return JointStatePosterior(
        tuple(float(value) for value in joint),
        tuple(float(value) for value in log_posterior),
        tuple(float(value) for value in conditional),
        posterior_m1,
        float(log_likelihoods[0]),
        log_evidence_m1,
        prepared.target_prior.states[int(np.argmax(conditional))],
        entropy,
        float(np.sum(conditional[boundary])),
    )


def _weighted_quantile(values: FloatArray, weights: FloatArray, probability: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    index = min(int(np.searchsorted(cumulative, probability, side="left")), len(values) - 1)
    return float(values[order[index]])


def predict_latent_responses(
    posterior: JointStatePosterior,
    target_prior: DiscreteTargetPrior,
    requests: Sequence[ObservableRequest],
) -> tuple[LatentPredictivePoint, ...]:
    """Predict noiseless responses without accepting held-out outcomes."""

    weights = np.asarray(posterior.joint_probabilities, dtype=np.float64)
    rows: list[LatentPredictivePoint] = []
    for request in requests:
        values = np.asarray(
            [0.0, *(observable_response(state, request) for state in target_prior.states)],
            dtype=np.float64,
        )
        rows.append(
            LatentPredictivePoint(
                request,
                float(np.dot(values, weights)),
                _weighted_quantile(values, weights, 0.05),
                _weighted_quantile(values, weights, 0.5),
                _weighted_quantile(values, weights, 0.95),
            )
        )
    return tuple(rows)


def score_latent_responses(
    predictions: Sequence[LatentPredictivePoint], true_values_si: Sequence[float]
) -> LatentPredictiveScore:
    """Score fixed latent predictions against matching noiseless truth values."""

    if not predictions or len(predictions) != len(true_values_si):
        raise ValueError("latent predictions and truths must have equal non-zero length")
    squared_errors = [
        (prediction.mean_si - truth) ** 2
        for prediction, truth in zip(predictions, true_values_si, strict=True)
    ]
    covered = [
        prediction.lower_5_percent_si <= truth <= prediction.upper_95_percent_si
        for prediction, truth in zip(predictions, true_values_si, strict=True)
    ]
    return LatentPredictiveScore(
        len(predictions),
        sqrt(sum(squared_errors) / len(squared_errors)),
        sum(covered) / len(covered),
    )
