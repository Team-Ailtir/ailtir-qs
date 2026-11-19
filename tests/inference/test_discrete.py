from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from qsl_platform.inference import (
    DiscreteTargetPrior,
    GaussianNuisancePrior,
    InversionAssumptions,
    invert_point_anomalous_mass,
)
from qsl_platform.physics import (
    PointAnomalousMass,
    SphereDensityContrast,
    point_mass_gravity_anomaly,
)
from qsl_platform.studies import (
    GridSurveyDesign,
    SyntheticNoiseModel,
    generate_sphere_observations,
)


def _prior() -> DiscreteTargetPrior:
    states = tuple(
        PointAnomalousMass(east, 0.0, depth, mass)
        for east in (-5.0, 0.0, 5.0)
        for depth in (8.0, 10.0, 12.0)
        for mass in (-100_000.0, -70_000.0, -40_000.0)
    )
    probability = 1.0 / len(states)
    return DiscreteTargetPrior(states, (probability,) * len(states))


def _assumptions() -> InversionAssumptions:
    return InversionAssumptions(
        white_standard_deviation_m_s2=1e-9,
        nuisance_prior=GaussianNuisancePrior(1e-10, 0.0, 0.0, 2e-10),
        prior_probability_m1=0.5,
    )


def test_high_signal_grid_truth_is_recovered_with_normalized_posterior() -> None:
    target = SphereDensityContrast(0.0, 0.0, 10.0, 2.0, -2_088.9086280811266)
    observations = generate_sphere_observations(
        target=target,
        design=GridSurveyDesign(0.0, 0.0, 20.0, 10.0, 2, 1),
        noise=SyntheticNoiseModel(0.0, 0.0),
        seed=1,
    )

    result = invert_point_anomalous_mass(observations, _prior(), _assumptions())

    assert sum(result.state_posterior_probabilities_given_m1) == pytest.approx(1.0)
    assert result.map_state_given_m1 == PointAnomalousMass(0.0, 0.0, 10.0, -70_000.0)
    assert result.posterior_probability_m1 > 0.99
    assert result.boundary_probability < 0.01
    assert result.radius_density_identifiability == "structurally_non_identifiable"


def test_zero_anomaly_data_favor_no_target() -> None:
    observations = generate_sphere_observations(
        target=None,
        design=GridSurveyDesign(0.0, 0.0, 20.0, 10.0, 2, 1),
        noise=SyntheticNoiseModel(0.0, 0.0),
        seed=2,
    )

    result = invert_point_anomalous_mass(observations, _prior(), _assumptions())

    assert result.log_bayes_factor_m1_over_m0 < 0.0
    assert result.posterior_probability_m1 < 0.01


def test_inversion_is_invariant_to_observation_order_and_deployment_labels() -> None:
    observations = generate_sphere_observations(
        target=SphereDensityContrast(0.0, 0.0, 10.0, 2.0, -2_000.0),
        design=GridSurveyDesign(0.0, 0.0, 10.0, 10.0, 2, 1),
        noise=SyntheticNoiseModel(1e-10, 2e-10),
        seed=3,
    )
    relabelled = tuple(
        replace(row, deployment_index=10 - row.deployment_index) for row in reversed(observations)
    )

    original = invert_point_anomalous_mass(observations, _prior(), _assumptions())
    changed = invert_point_anomalous_mass(relabelled, _prior(), _assumptions())

    assert changed.log_evidence_m1 == pytest.approx(original.log_evidence_m1)
    assert changed.state_posterior_probabilities_given_m1 == pytest.approx(
        original.state_posterior_probabilities_given_m1
    )


def test_deployment_identity_changes_shared_offset_covariance() -> None:
    observations = generate_sphere_observations(
        target=None,
        design=GridSurveyDesign(0.0, 0.0, 10.0, 10.0, 1, 2),
        noise=SyntheticNoiseModel(0.0, 0.0),
        seed=4,
    )
    shifted = tuple(replace(row, gravity_down_m_s2=1e-8) for row in observations[:2])
    split = (shifted[0], replace(shifted[1], deployment_index=1))

    shared_result = invert_point_anomalous_mass(shifted, _prior(), _assumptions())
    split_result = invert_point_anomalous_mass(split, _prior(), _assumptions())

    assert shared_result.log_evidence_m0 != pytest.approx(split_result.log_evidence_m0)


def test_marginal_evidence_matches_dense_covariance_calculation() -> None:
    state = PointAnomalousMass(0.0, 0.0, 10.0, -70_000.0)
    prior = DiscreteTargetPrior((state,), (1.0,))
    observations = generate_sphere_observations(
        target=SphereDensityContrast(0.0, 0.0, 10.0, 2.0, -2_000.0),
        design=GridSurveyDesign(0.0, 0.0, 10.0, 10.0, 2, 1),
        noise=SyntheticNoiseModel(1e-10, 2e-10),
        seed=6,
    )
    nuisance = GaussianNuisancePrior(3e-10, 2e-11, 1e-11, 4e-10)
    assumptions = InversionAssumptions(5e-10, nuisance, 0.5)

    result = invert_point_anomalous_mass(observations, prior, assumptions)

    east = np.asarray([row.point.east_m for row in observations])
    north = np.asarray([row.point.north_m for row in observations])
    deployments = sorted({row.deployment_index for row in observations})
    design = np.column_stack(
        [
            np.ones(len(observations)),
            east - np.mean(east),
            north - np.mean(north),
            *[
                np.asarray([row.deployment_index == index for row in observations], dtype=float)
                for index in deployments
            ],
        ]
    )
    variances = np.asarray(
        [
            nuisance.common_offset_standard_deviation_m_s2**2,
            nuisance.east_slope_standard_deviation_s2**2,
            nuisance.north_slope_standard_deviation_s2**2,
            *[nuisance.deployment_offset_standard_deviation_m_s2**2 for _ in deployments],
        ]
    )
    covariance = assumptions.white_standard_deviation_m_s2**2 * np.eye(len(observations))
    covariance += design @ np.diag(variances) @ design.T
    residual = np.asarray(
        [
            row.gravity_down_m_s2 - point_mass_gravity_anomaly(state, row.point).down_m_s2
            for row in observations
        ]
    )
    sign, log_determinant = np.linalg.slogdet(covariance)
    expected = -0.5 * (
        residual @ np.linalg.solve(covariance, residual)
        + log_determinant
        + len(observations) * np.log(2.0 * np.pi)
    )

    assert sign == 1.0
    assert result.log_evidence_m1 == pytest.approx(expected)


def test_inversion_contract_refuses_invalid_priors_and_geometry() -> None:
    with pytest.raises(ValueError, match="negative anomalous mass"):
        DiscreteTargetPrior((PointAnomalousMass(0.0, 0.0, 10.0, 1.0),), (1.0,))
    with pytest.raises(ValueError, match="sum to one"):
        DiscreteTargetPrior((PointAnomalousMass(0.0, 0.0, 10.0, -1.0),), (0.5,))

    observations = generate_sphere_observations(
        target=None,
        design=GridSurveyDesign(0.0, 0.0, 10.0, 10.0, 1, 1),
        noise=SyntheticNoiseModel(0.0, 0.0),
        seed=5,
    )
    shallow = DiscreteTargetPrior((PointAnomalousMass(0.0, 0.0, 1.0, -1.0),), (1.0,))
    lowered_observations = tuple(
        replace(row, point=replace(row.point, down_m=2.0)) for row in observations
    )
    with pytest.raises(ValueError, match="below every observation"):
        invert_point_anomalous_mass(lowered_observations, shallow, _assumptions())
