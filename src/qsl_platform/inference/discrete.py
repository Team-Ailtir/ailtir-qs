"""Deterministic Bayesian inversion for one negative point anomalous mass."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, isfinite, log, pi, sqrt
from typing import Literal

import numpy as np
import numpy.typing as npt

from qsl_platform.physics import PointAnomalousMass, point_mass_gravity_anomaly
from qsl_platform.studies.synthetic import SyntheticObservation

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DiscreteTargetPrior:
    """Explicit normalized prior over negative point anomalous-mass states."""

    states: tuple[PointAnomalousMass, ...]
    probabilities: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.states or len(self.states) != len(self.probabilities):
            raise ValueError(
                "target-prior states and probabilities must have equal non-zero length"
            )
        if any(state.anomalous_mass_kg >= 0.0 for state in self.states):
            raise ValueError("cavity target-prior states must have negative anomalous mass")
        if not all(isfinite(value) and value > 0.0 for value in self.probabilities):
            raise ValueError("target-prior probabilities must be finite and positive")
        if not abs(sum(self.probabilities) - 1.0) <= 1e-12:
            raise ValueError("target-prior probabilities must sum to one")


@dataclass(frozen=True, slots=True)
class GaussianNuisancePrior:
    """Zero-centred Gaussian scales for declared background and deployment terms."""

    common_offset_standard_deviation_m_s2: float
    east_slope_standard_deviation_s2: float
    north_slope_standard_deviation_s2: float
    deployment_offset_standard_deviation_m_s2: float

    def __post_init__(self) -> None:
        values = (
            self.common_offset_standard_deviation_m_s2,
            self.east_slope_standard_deviation_s2,
            self.north_slope_standard_deviation_s2,
            self.deployment_offset_standard_deviation_m_s2,
        )
        if not all(isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("nuisance-prior scales must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class InversionAssumptions:
    """Fixed noise, nuisance, and model-prior assumptions for one inversion."""

    white_standard_deviation_m_s2: float
    nuisance_prior: GaussianNuisancePrior
    prior_probability_m1: float

    def __post_init__(self) -> None:
        if not isfinite(self.white_standard_deviation_m_s2):
            raise ValueError("white-noise scale must be finite")
        if self.white_standard_deviation_m_s2 <= 0.0:
            raise ValueError("white-noise scale must be positive")
        if not isfinite(self.prior_probability_m1) or not 0.0 < self.prior_probability_m1 < 1.0:
            raise ValueError("M1 prior probability must lie strictly between zero and one")


@dataclass(frozen=True, slots=True)
class PosteriorMarginal:
    """Weighted marginal summary in the parameter's declared SI unit."""

    mean: float
    standard_deviation: float
    lower_2_5_percent: float
    lower_5_percent: float
    lower_25_percent: float
    median: float
    upper_75_percent: float
    upper_95_percent: float
    upper_97_5_percent: float
    central_90_width_to_prior_span: float | None


@dataclass(frozen=True, slots=True)
class DiscreteInversionResult:
    """Conditional state posterior, model evidence, and ambiguity diagnostics."""

    state_posterior_probabilities_given_m1: tuple[float, ...]
    log_evidence_m0: float
    log_evidence_m1: float
    log_bayes_factor_m1_over_m0: float
    posterior_probability_m1: float
    map_state_given_m1: PointAnomalousMass
    east_marginal_m: PosteriorMarginal
    north_marginal_m: PosteriorMarginal
    depth_marginal_m: PosteriorMarginal
    anomalous_mass_marginal_kg: PosteriorMarginal
    boundary_probability: float
    depth_mass_correlation: float | None
    effective_state_count: float
    radius_density_identifiability: Literal["structurally_non_identifiable"]


def _logsumexp(values: FloatArray) -> float:
    maximum = float(np.max(values))
    return maximum + log(float(np.sum(np.exp(values - maximum))))


def _weighted_quantile(values: FloatArray, probabilities: FloatArray, quantile: float) -> float:
    order = np.argsort(values)
    ordered_values = values[order]
    cumulative = np.cumsum(probabilities[order])
    index = min(int(np.searchsorted(cumulative, quantile, side="left")), len(values) - 1)
    return float(ordered_values[index])


def _summarize(values: FloatArray, posterior: FloatArray) -> PosteriorMarginal:
    mean = float(np.dot(values, posterior))
    variance = float(np.dot((values - mean) ** 2, posterior))
    lower = _weighted_quantile(values, posterior, 0.05)
    median = _weighted_quantile(values, posterior, 0.5)
    upper = _weighted_quantile(values, posterior, 0.95)
    prior_span = float(np.max(values) - np.min(values))
    width_ratio = None if prior_span == 0.0 else (upper - lower) / prior_span
    return PosteriorMarginal(
        mean,
        sqrt(max(variance, 0.0)),
        _weighted_quantile(values, posterior, 0.025),
        lower,
        _weighted_quantile(values, posterior, 0.25),
        median,
        _weighted_quantile(values, posterior, 0.75),
        upper,
        _weighted_quantile(values, posterior, 0.975),
        width_ratio,
    )


def _boundary_mask(*parameters: FloatArray) -> npt.NDArray[np.bool_]:
    boundary = np.zeros(len(parameters[0]), dtype=np.bool_)
    for values in parameters:
        if len(np.unique(values)) > 1:
            boundary |= (values == np.min(values)) | (values == np.max(values))
    return boundary


def _nuisance_design(
    observations: Sequence[SyntheticObservation], prior: GaussianNuisancePrior
) -> tuple[FloatArray, FloatArray]:
    east = np.asarray([row.point.east_m for row in observations], dtype=np.float64)
    north = np.asarray([row.point.north_m for row in observations], dtype=np.float64)
    columns: list[FloatArray] = []
    variances: list[float] = []

    def add(column: FloatArray, standard_deviation: float) -> None:
        if standard_deviation > 0.0:
            columns.append(column)
            variances.append(standard_deviation**2)

    add(np.ones(len(observations), dtype=np.float64), prior.common_offset_standard_deviation_m_s2)
    add(east - float(np.mean(east)), prior.east_slope_standard_deviation_s2)
    add(north - float(np.mean(north)), prior.north_slope_standard_deviation_s2)
    if prior.deployment_offset_standard_deviation_m_s2 > 0.0:
        for deployment in sorted({row.deployment_index for row in observations}):
            indicator = np.asarray(
                [float(row.deployment_index == deployment) for row in observations],
                dtype=np.float64,
            )
            add(indicator, prior.deployment_offset_standard_deviation_m_s2)
    if not columns:
        return np.empty((len(observations), 0), dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.column_stack(columns), np.asarray(variances, dtype=np.float64)


def _log_likelihoods(
    residuals: FloatArray,
    white_standard_deviation: float,
    nuisance_design: FloatArray,
    nuisance_variances: FloatArray,
) -> FloatArray:
    """Return nuisance-marginal log likelihoods for residual columns using Woodbury."""

    if residuals.ndim == 1:
        residuals = residuals[:, np.newaxis]
    sample_count = residuals.shape[0]
    white_variance = white_standard_deviation**2
    quadratic = np.sum(residuals * residuals, axis=0) / white_variance
    log_determinant = sample_count * log(white_variance)
    if nuisance_design.shape[1] > 0:
        precision_update = np.diag(1.0 / nuisance_variances)
        precision_update += nuisance_design.T @ nuisance_design / white_variance
        cholesky = np.linalg.cholesky(precision_update)
        projected = nuisance_design.T @ residuals
        solved = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, projected))
        quadratic -= np.sum(projected * solved, axis=0) / white_variance**2
        log_determinant += float(np.sum(np.log(nuisance_variances)))
        log_determinant += 2.0 * float(np.sum(np.log(np.diag(cholesky))))
    normalizer = sample_count * log(2.0 * pi) + log_determinant
    return np.asarray(-0.5 * (quadratic + normalizer), dtype=np.float64)


def _model_probability(log_odds: float) -> float:
    if log_odds >= 0.0:
        return 1.0 / (1.0 + exp(-log_odds))
    odds = exp(log_odds)
    return odds / (1.0 + odds)


def invert_point_anomalous_mass(
    observations: Sequence[SyntheticObservation],
    target_prior: DiscreteTargetPrior,
    assumptions: InversionAssumptions,
) -> DiscreteInversionResult:
    """Infer M0 versus one negative point anomalous mass on an explicit discrete prior."""

    if not observations:
        raise ValueError("inversion requires at least one observation")
    if not all(isfinite(row.gravity_down_m_s2) for row in observations):
        raise ValueError("observed gravity values must be finite")
    highest_observation_down = max(row.point.down_m for row in observations)
    if any(state.center_down_m <= highest_observation_down for state in target_prior.states):
        raise ValueError("every target state must lie below every observation")

    observed = np.asarray([row.gravity_down_m_s2 for row in observations], dtype=np.float64)
    predictions = np.asarray(
        [
            [
                point_mass_gravity_anomaly(state, row.point).down_m_s2
                for state in target_prior.states
            ]
            for row in observations
        ],
        dtype=np.float64,
    )
    nuisance_design, nuisance_variances = _nuisance_design(observations, assumptions.nuisance_prior)
    state_log_likelihoods = _log_likelihoods(
        observed[:, np.newaxis] - predictions,
        assumptions.white_standard_deviation_m_s2,
        nuisance_design,
        nuisance_variances,
    )
    log_evidence_m0 = float(
        _log_likelihoods(
            observed,
            assumptions.white_standard_deviation_m_s2,
            nuisance_design,
            nuisance_variances,
        )[0]
    )
    prior = np.asarray(target_prior.probabilities, dtype=np.float64)
    joint = state_log_likelihoods + np.log(prior)
    log_evidence_m1 = _logsumexp(joint)
    posterior = np.exp(joint - log_evidence_m1)
    log_bayes_factor = log_evidence_m1 - log_evidence_m0
    prior_log_odds = log(assumptions.prior_probability_m1) - log(
        1.0 - assumptions.prior_probability_m1
    )

    east = np.asarray([state.center_east_m for state in target_prior.states], dtype=np.float64)
    north = np.asarray([state.center_north_m for state in target_prior.states], dtype=np.float64)
    depth = np.asarray([state.center_down_m for state in target_prior.states], dtype=np.float64)
    mass = np.asarray([state.anomalous_mass_kg for state in target_prior.states], dtype=np.float64)
    boundary = _boundary_mask(east, north, depth, mass)
    depth_mean = float(np.dot(depth, posterior))
    mass_mean = float(np.dot(mass, posterior))
    depth_variance = float(np.dot((depth - depth_mean) ** 2, posterior))
    mass_variance = float(np.dot((mass - mass_mean) ** 2, posterior))
    correlation = None
    if depth_variance > 0.0 and mass_variance > 0.0:
        covariance = float(np.dot((depth - depth_mean) * (mass - mass_mean), posterior))
        correlation = covariance / sqrt(depth_variance * mass_variance)

    return DiscreteInversionResult(
        state_posterior_probabilities_given_m1=tuple(float(value) for value in posterior),
        log_evidence_m0=log_evidence_m0,
        log_evidence_m1=log_evidence_m1,
        log_bayes_factor_m1_over_m0=log_bayes_factor,
        posterior_probability_m1=_model_probability(prior_log_odds + log_bayes_factor),
        map_state_given_m1=target_prior.states[int(np.argmax(posterior))],
        east_marginal_m=_summarize(east, posterior),
        north_marginal_m=_summarize(north, posterior),
        depth_marginal_m=_summarize(depth, posterior),
        anomalous_mass_marginal_kg=_summarize(mass, posterior),
        boundary_probability=float(np.sum(posterior[boundary])),
        depth_mass_correlation=correlation,
        effective_state_count=1.0 / float(np.sum(posterior**2)),
        radius_density_identifiability="structurally_non_identifiable",
    )
