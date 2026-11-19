from __future__ import annotations

from dataclasses import replace
from math import erf, sqrt

import numpy as np
import pytest

from qsl_platform.inference import (
    DiscreteTargetPrior,
    GaussianNuisancePrior,
    InversionAssumptions,
    PredictionRequest,
    predict_point_anomalous_mass,
    prediction_requests,
    score_posterior_predictive,
    split_maximum_north_line,
)
from qsl_platform.physics import (
    PointAnomalousMass,
    SphereDensityContrast,
    point_mass_gravity_anomaly,
)
from qsl_platform.studies import (
    GridSurveyDesign,
    SyntheticNoiseModel,
    SyntheticObservation,
    generate_sphere_observations,
)


def _predictive_fixture() -> tuple[
    tuple[SyntheticObservation, ...],
    tuple[SyntheticObservation, ...],
    DiscreteTargetPrior,
    InversionAssumptions,
]:
    target = SphereDensityContrast(0.0, 0.0, 10.0, 2.0, -2_088.9086280811266)
    observations = generate_sphere_observations(
        target=target,
        design=GridSurveyDesign(0.0, 0.0, 10.0, 10.0, 2, 2),
        noise=SyntheticNoiseModel(2e-10, 5e-10),
        seed=17,
    )
    training, held_out = split_maximum_north_line(observations)
    prior = DiscreteTargetPrior(
        (
            PointAnomalousMass(0.0, 0.0, 10.0, -70_000.0),
            PointAnomalousMass(5.0, 0.0, 12.0, -100_000.0),
        ),
        (0.7, 0.3),
    )
    assumptions = InversionAssumptions(
        2e-10,
        GaussianNuisancePrior(5e-10, 1e-11, 1e-11, 5e-10),
        0.5,
    )
    return training, held_out, prior, assumptions


def test_complete_line_split_preserves_spatial_acquisition_families() -> None:
    training, held_out, _, _ = _predictive_fixture()

    assert {row.point_index for row in training}.isdisjoint({row.point_index for row in held_out})
    assert {row.deployment_index for row in held_out} == {0, 1}
    assert {row.technical_repeat_index for row in held_out} == {0, 1}


def test_prediction_returns_ordered_exact_mixture_intervals_and_scores() -> None:
    training, held_out, prior, assumptions = _predictive_fixture()

    prediction = predict_point_anomalous_mass(
        training, prediction_requests(held_out), prior, assumptions
    )
    score = score_posterior_predictive(prediction, held_out)

    assert len(prediction.points) == len(held_out)
    assert score.observation_count == len(held_out)
    assert score.root_mean_squared_error_m_s2 >= 0.0
    for point in prediction.points:
        assert (
            point.lower_2_5_percent_m_s2
            <= point.lower_5_percent_m_s2
            <= point.lower_25_percent_m_s2
            <= point.median_m_s2
            <= point.upper_75_percent_m_s2
            <= point.upper_95_percent_m_s2
            <= point.upper_97_5_percent_m_s2
        )


def test_prediction_requests_do_not_expose_or_depend_on_held_out_outcomes() -> None:
    training, held_out, prior, assumptions = _predictive_fixture()
    changed_outcomes = tuple(
        replace(row, gravity_down_m_s2=row.gravity_down_m_s2 + 1.0) for row in held_out
    )

    original = predict_point_anomalous_mass(
        training, prediction_requests(held_out), prior, assumptions
    )
    changed = predict_point_anomalous_mass(
        training, prediction_requests(changed_outcomes), prior, assumptions
    )

    assert changed == original


def test_unseen_deployment_retains_more_offset_uncertainty() -> None:
    training, held_out, prior, assumptions = _predictive_fixture()
    existing = prediction_requests((held_out[0],))[0]
    unseen = PredictionRequest(
        existing.point_index,
        existing.point,
        99,
        existing.technical_repeat_index,
    )

    prediction = predict_point_anomalous_mass(training, (existing, unseen), prior, assumptions)

    assert (
        prediction.points[1].standard_deviation_m_s2 > prediction.points[0].standard_deviation_m_s2
    )


def test_predictive_moments_and_quantiles_match_dense_gaussian_conditioning() -> None:
    training, held_out, prior, assumptions = _predictive_fixture()
    request = prediction_requests((held_out[0],))[0]
    prediction = predict_point_anomalous_mass(training, (request,), prior, assumptions)
    point = prediction.points[0]

    east = np.asarray([row.point.east_m for row in training])
    north = np.asarray([row.point.north_m for row in training])
    deployments = sorted({row.deployment_index for row in training} | {request.deployment_index})
    train_design = np.column_stack(
        [
            np.ones(len(training)),
            east - np.mean(east),
            north - np.mean(north),
            *[
                np.asarray([row.deployment_index == value for row in training], dtype=float)
                for value in deployments
            ],
        ]
    )
    future_design = np.asarray(
        [
            1.0,
            request.point.east_m - np.mean(east),
            request.point.north_m - np.mean(north),
            *[float(request.deployment_index == value) for value in deployments],
        ]
    )
    nuisance = assumptions.nuisance_prior
    variances = np.asarray(
        [
            nuisance.common_offset_standard_deviation_m_s2**2,
            nuisance.east_slope_standard_deviation_s2**2,
            nuisance.north_slope_standard_deviation_s2**2,
            *[nuisance.deployment_offset_standard_deviation_m_s2**2 for _ in deployments],
        ]
    )
    nuisance_covariance = np.diag(variances)
    white_variance = assumptions.white_standard_deviation_m_s2**2
    observed = np.asarray([row.gravity_down_m_s2 for row in training])
    observation_covariance = (
        train_design @ nuisance_covariance @ train_design.T + white_variance * np.eye(len(training))
    )
    cross_covariance = future_design @ nuisance_covariance @ train_design.T
    conditional_variance = float(
        white_variance
        + future_design @ nuisance_covariance @ future_design
        - cross_covariance @ np.linalg.solve(observation_covariance, cross_covariance)
    )
    component_means: list[float] = []
    for state in (None, *prior.states):
        training_target = np.asarray(
            [
                0.0 if state is None else point_mass_gravity_anomaly(state, row.point).down_m_s2
                for row in training
            ]
        )
        future_target = (
            0.0 if state is None else point_mass_gravity_anomaly(state, request.point).down_m_s2
        )
        component_means.append(
            float(
                future_target
                + cross_covariance
                @ np.linalg.solve(observation_covariance, observed - training_target)
            )
        )
    weights = np.asarray(
        [
            1.0 - prediction.inversion.posterior_probability_m1,
            *(
                prediction.inversion.posterior_probability_m1 * probability
                for probability in prediction.inversion.state_posterior_probabilities_given_m1
            ),
        ]
    )
    means = np.asarray(component_means)
    expected_mean = float(weights @ means)
    expected_variance = conditional_variance + float(weights @ (means - expected_mean) ** 2)

    assert point.mean_m_s2 == pytest.approx(expected_mean)
    assert point.standard_deviation_m_s2 == pytest.approx(sqrt(expected_variance))

    within_standard_deviation = sqrt(conditional_variance)
    quantiles = (
        (0.025, point.lower_2_5_percent_m_s2),
        (0.05, point.lower_5_percent_m_s2),
        (0.25, point.lower_25_percent_m_s2),
        (0.5, point.median_m_s2),
        (0.75, point.upper_75_percent_m_s2),
        (0.95, point.upper_95_percent_m_s2),
        (0.975, point.upper_97_5_percent_m_s2),
    )
    for probability, quantile in quantiles:
        cdf = sum(
            weight * 0.5 * (1.0 + erf((quantile - mean) / (within_standard_deviation * sqrt(2.0))))
            for mean, weight in zip(means, weights, strict=True)
        )
        assert cdf == pytest.approx(probability, abs=1e-12)


def test_predictive_contract_refuses_empty_or_mismatched_inputs() -> None:
    training, held_out, prior, assumptions = _predictive_fixture()
    with pytest.raises(ValueError, match="at least one request"):
        predict_point_anomalous_mass(training, (), prior, assumptions)
    prediction = predict_point_anomalous_mass(
        training, prediction_requests(held_out), prior, assumptions
    )
    with pytest.raises(ValueError, match="counts must match"):
        score_posterior_predictive(prediction, held_out[:-1])
    non_finite = (replace(held_out[0], gravity_down_m_s2=float("nan")), *held_out[1:])
    with pytest.raises(ValueError, match="must be finite"):
        score_posterior_predictive(prediction, non_finite)
