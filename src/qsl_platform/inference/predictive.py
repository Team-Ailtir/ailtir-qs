"""Exact pointwise posterior prediction for the discrete anomalous-mass model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import erf, isfinite, sqrt
from typing import Literal

import numpy as np
import numpy.typing as npt

from qsl_platform.inference.discrete import (
    DiscreteInversionResult,
    DiscreteTargetPrior,
    GaussianNuisancePrior,
    InversionAssumptions,
    invert_point_anomalous_mass,
)
from qsl_platform.physics import ObservationPoint, point_mass_gravity_anomaly
from qsl_platform.studies.synthetic import SyntheticObservation

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PredictionRequest:
    """One future noisy gravity observation requested without its outcome."""

    point_index: int
    point: ObservationPoint
    deployment_index: int
    technical_repeat_index: int

    def __post_init__(self) -> None:
        if min(self.point_index, self.deployment_index, self.technical_repeat_index) < 0:
            raise ValueError("prediction acquisition identities must be non-negative")


@dataclass(frozen=True, slots=True)
class PosteriorPredictivePoint:
    """Exact pointwise moments and quantiles of a discrete Gaussian mixture."""

    request: PredictionRequest
    mean_m_s2: float
    standard_deviation_m_s2: float
    lower_2_5_percent_m_s2: float
    lower_5_percent_m_s2: float
    lower_25_percent_m_s2: float
    median_m_s2: float
    upper_75_percent_m_s2: float
    upper_95_percent_m_s2: float
    upper_97_5_percent_m_s2: float


@dataclass(frozen=True, slots=True)
class PosteriorPredictiveResult:
    """Prediction result including model, target, nuisance, and white-noise uncertainty."""

    inversion: DiscreteInversionResult
    points: tuple[PosteriorPredictivePoint, ...]
    predictive_quantity: Literal["future_noisy_downward_gravity_observation"]
    includes_model_uncertainty: bool
    includes_nuisance_uncertainty: bool


@dataclass(frozen=True, slots=True)
class PredictiveScore:
    """Held-out score across one correlated acquisition family."""

    observation_count: int
    root_mean_squared_error_m_s2: float
    standardized_residual_root_mean_square: float
    coverage_fraction_50: float
    coverage_fraction_90: float
    coverage_fraction_95: float
    mean_interval_width_50_m_s2: float
    mean_interval_width_90_m_s2: float
    mean_interval_width_95_m_s2: float


def split_maximum_north_line(
    observations: Sequence[SyntheticObservation],
) -> tuple[tuple[SyntheticObservation, ...], tuple[SyntheticObservation, ...]]:
    """Withhold every acquisition from the maximum-north spatial line."""

    if not observations:
        raise ValueError("line splitting requires observations")
    maximum_north = max(row.point.north_m for row in observations)
    training = tuple(row for row in observations if row.point.north_m != maximum_north)
    held_out = tuple(row for row in observations if row.point.north_m == maximum_north)
    if not training or not held_out:
        raise ValueError("line splitting requires at least two distinct north coordinates")
    training_points = {row.point_index for row in training}
    held_out_points = {row.point_index for row in held_out}
    if training_points & held_out_points:
        raise RuntimeError("a spatial acquisition family crossed the holdout boundary")
    return training, held_out


def prediction_requests(
    observations: Sequence[SyntheticObservation],
) -> tuple[PredictionRequest, ...]:
    """Remove outcomes from held-out observations without changing acquisition identity."""

    return tuple(
        PredictionRequest(
            row.point_index,
            row.point,
            row.deployment_index,
            row.technical_repeat_index,
        )
        for row in observations
    )


def _nuisance_matrices(
    training: Sequence[SyntheticObservation],
    requests: Sequence[PredictionRequest],
    prior: GaussianNuisancePrior,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    training_east = np.asarray([row.point.east_m for row in training], dtype=np.float64)
    training_north = np.asarray([row.point.north_m for row in training], dtype=np.float64)
    east_origin = float(np.mean(training_east))
    north_origin = float(np.mean(training_north))
    train_columns: list[FloatArray] = []
    request_columns: list[FloatArray] = []
    variances: list[float] = []

    def add(train: FloatArray, future: FloatArray, standard_deviation: float) -> None:
        if standard_deviation > 0.0:
            train_columns.append(train)
            request_columns.append(future)
            variances.append(standard_deviation**2)

    add(
        np.ones(len(training), dtype=np.float64),
        np.ones(len(requests), dtype=np.float64),
        prior.common_offset_standard_deviation_m_s2,
    )
    add(
        training_east - east_origin,
        np.asarray([row.point.east_m - east_origin for row in requests], dtype=np.float64),
        prior.east_slope_standard_deviation_s2,
    )
    add(
        training_north - north_origin,
        np.asarray([row.point.north_m - north_origin for row in requests], dtype=np.float64),
        prior.north_slope_standard_deviation_s2,
    )
    deployments = sorted(
        {row.deployment_index for row in training} | {row.deployment_index for row in requests}
    )
    for deployment in deployments:
        add(
            np.asarray(
                [float(row.deployment_index == deployment) for row in training], dtype=np.float64
            ),
            np.asarray(
                [float(row.deployment_index == deployment) for row in requests], dtype=np.float64
            ),
            prior.deployment_offset_standard_deviation_m_s2,
        )
    if not train_columns:
        return (
            np.empty((len(training), 0), dtype=np.float64),
            np.empty((len(requests), 0), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.column_stack(train_columns),
        np.column_stack(request_columns),
        np.asarray(variances, dtype=np.float64),
    )


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _mixture_quantile(
    probability: float, means: FloatArray, weights: FloatArray, standard_deviation: float
) -> float:
    lower = float(np.min(means)) - 12.0 * standard_deviation
    upper = float(np.max(means)) + 12.0 * standard_deviation
    for _ in range(80):
        midpoint = (lower + upper) / 2.0
        cdf = sum(
            float(weight) * _normal_cdf((midpoint - float(mean)) / standard_deviation)
            for mean, weight in zip(means, weights, strict=True)
        )
        if cdf < probability:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2.0


def predict_point_anomalous_mass(
    training_observations: Sequence[SyntheticObservation],
    requests: Sequence[PredictionRequest],
    target_prior: DiscreteTargetPrior,
    assumptions: InversionAssumptions,
) -> PosteriorPredictiveResult:
    """Predict future observations from the full M0/M1 and nuisance posterior mixture."""

    if not requests:
        raise ValueError("posterior prediction requires at least one request")
    if any(
        state.center_down_m <= request.point.down_m
        for state in target_prior.states
        for request in requests
    ):
        raise ValueError("every target state must lie below every prediction point")
    inversion = invert_point_anomalous_mass(training_observations, target_prior, assumptions)
    observed = np.asarray(
        [row.gravity_down_m_s2 for row in training_observations], dtype=np.float64
    )
    train_target = np.asarray(
        [
            [
                point_mass_gravity_anomaly(state, row.point).down_m_s2
                for state in target_prior.states
            ]
            for row in training_observations
        ],
        dtype=np.float64,
    )
    future_target = np.asarray(
        [
            [
                point_mass_gravity_anomaly(state, request.point).down_m_s2
                for state in target_prior.states
            ]
            for request in requests
        ],
        dtype=np.float64,
    )
    train_target = np.column_stack((np.zeros(len(training_observations)), train_target))
    future_target = np.column_stack((np.zeros(len(requests)), future_target))
    train_design, future_design, variances = _nuisance_matrices(
        training_observations, requests, assumptions.nuisance_prior
    )
    residuals = observed[:, np.newaxis] - train_target
    white_variance = assumptions.white_standard_deviation_m_s2**2
    if train_design.shape[1] == 0:
        nuisance_means = np.empty((0, train_target.shape[1]), dtype=np.float64)
        nuisance_covariance = np.empty((0, 0), dtype=np.float64)
    else:
        precision = np.diag(1.0 / variances) + train_design.T @ train_design / white_variance
        cholesky = np.linalg.cholesky(precision)
        identity = np.eye(precision.shape[0], dtype=np.float64)
        nuisance_covariance = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, identity))
        nuisance_means = nuisance_covariance @ train_design.T @ residuals / white_variance
    component_means = future_target + future_design @ nuisance_means
    within_variances = white_variance + np.einsum(
        "ij,jk,ik->i", future_design, nuisance_covariance, future_design
    )
    model_probability = inversion.posterior_probability_m1
    weights = np.asarray(
        [
            1.0 - model_probability,
            *(
                model_probability * probability
                for probability in inversion.state_posterior_probabilities_given_m1
            ),
        ],
        dtype=np.float64,
    )
    weights /= np.sum(weights)
    points: list[PosteriorPredictivePoint] = []
    for index, request in enumerate(requests):
        means = component_means[index]
        within_standard_deviation = sqrt(float(within_variances[index]))
        mean = float(np.dot(weights, means))
        variance = float(within_variances[index]) + float(np.dot(weights, (means - mean) ** 2))
        quantiles = tuple(
            _mixture_quantile(probability, means, weights, within_standard_deviation)
            for probability in (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)
        )
        points.append(
            PosteriorPredictivePoint(
                request,
                mean,
                sqrt(max(variance, 0.0)),
                *quantiles,
            )
        )
    return PosteriorPredictiveResult(
        inversion,
        tuple(points),
        "future_noisy_downward_gravity_observation",
        True,
        True,
    )


def score_posterior_predictive(
    prediction: PosteriorPredictiveResult,
    held_out_observations: Sequence[SyntheticObservation],
) -> PredictiveScore:
    """Score predictions after they are fixed against matching held-out outcomes."""

    if len(prediction.points) != len(held_out_observations) or not held_out_observations:
        raise ValueError("prediction and held-out observation counts must match and be non-zero")
    if not all(isfinite(row.gravity_down_m_s2) for row in held_out_observations):
        raise ValueError("held-out gravity outcomes must be finite")
    squared_errors: list[float] = []
    standardized_squared_errors: list[float] = []
    coverage_50: list[bool] = []
    coverage_90: list[bool] = []
    coverage_95: list[bool] = []
    widths_50: list[float] = []
    widths_90: list[float] = []
    widths_95: list[float] = []
    for point, observation in zip(prediction.points, held_out_observations, strict=True):
        expected_request = prediction_requests((observation,))[0]
        if point.request != expected_request:
            raise ValueError("prediction and held-out acquisition identities must match")
        outcome = observation.gravity_down_m_s2
        error = outcome - point.mean_m_s2
        squared_errors.append(error**2)
        standardized_squared_errors.append((error / point.standard_deviation_m_s2) ** 2)
        coverage_50.append(point.lower_25_percent_m_s2 <= outcome <= point.upper_75_percent_m_s2)
        coverage_90.append(point.lower_5_percent_m_s2 <= outcome <= point.upper_95_percent_m_s2)
        coverage_95.append(point.lower_2_5_percent_m_s2 <= outcome <= point.upper_97_5_percent_m_s2)
        widths_50.append(point.upper_75_percent_m_s2 - point.lower_25_percent_m_s2)
        widths_90.append(point.upper_95_percent_m_s2 - point.lower_5_percent_m_s2)
        widths_95.append(point.upper_97_5_percent_m_s2 - point.lower_2_5_percent_m_s2)
    count = len(held_out_observations)
    return PredictiveScore(
        count,
        sqrt(sum(squared_errors) / count),
        sqrt(sum(standardized_squared_errors) / count),
        sum(coverage_50) / count,
        sum(coverage_90) / count,
        sum(coverage_95) / count,
        sum(widths_50) / count,
        sum(widths_90) / count,
        sum(widths_95) / count,
    )
