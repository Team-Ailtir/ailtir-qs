from __future__ import annotations

import numpy as np
import pytest

from ailtir_qs.inference import (
    ChannelNoiseModel,
    DiscreteTargetPrior,
    build_nuisance_design,
    channel_key,
    infer_prepared_joint_states,
    marginal_gaussian_log_likelihoods,
    predict_latent_responses,
    prepare_joint_model,
    score_latent_responses,
)
from ailtir_qs.physics import ObservationPoint, PointAnomalousMass
from ailtir_qs.studies.observable_acquisition import (
    ObservableRequest,
    SyntheticObservableOutcome,
    observable_response,
)
from ailtir_qs.studies.observable_value import ScalarObservableSpec


def _noise(
    spec: ScalarObservableSpec, white: float, nuisance_ratio: float = 0.0
) -> ChannelNoiseModel:
    return ChannelNoiseModel(
        spec,
        white,
        white * nuisance_ratio,
        white * nuisance_ratio / 10.0,
        white * nuisance_ratio / 10.0,
        white * nuisance_ratio,
    )


def _outcome(
    request: ObservableRequest, target: PointAnomalousMass | None
) -> SyntheticObservableOutcome:
    value = observable_response(target, request)
    return SyntheticObservableOutcome(request, value, value, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_dimensional_rescaling_changes_only_common_log_density_constant() -> None:
    observed = np.asarray([2.0, -3e-9], dtype=np.float64)
    predictions = np.asarray([[1.0, 2.1], [-2e-9, -4e-9]], dtype=np.float64)
    white = np.asarray([0.5, 0.4e-9], dtype=np.float64)
    nuisance = np.asarray([[0.2, 0.0], [0.0, 0.3e-9]], dtype=np.float64)
    original = marginal_gaussian_log_likelihoods(observed, predictions, white, nuisance)

    factor = 1e9
    scaled_observed = observed.copy()
    scaled_predictions = predictions.copy()
    scaled_white = white.copy()
    scaled_nuisance = nuisance.copy()
    scaled_observed[1] *= factor
    scaled_predictions[1] *= factor
    scaled_white[1] *= factor
    scaled_nuisance[1] *= factor
    scaled = marginal_gaussian_log_likelihoods(
        scaled_observed, scaled_predictions, scaled_white, scaled_nuisance
    )

    assert scaled - scaled[0] == pytest.approx(original - original[0])


def test_nuisance_columns_never_cross_channel_or_unit_boundaries() -> None:
    gravity = ScalarObservableSpec("g_d", "m/s^2", 0.0)
    gradient = ScalarObservableSpec("t_dd", "1/s^2", 0.0)
    requests = tuple(
        ObservableRequest(index, ObservationPoint(float(index), 0.0), spec, 0, 0)
        for index, spec in enumerate((gravity, gradient, gravity, gradient))
    )
    models = (_noise(gravity, 1e-8, 1.0), _noise(gradient, 1e-9, 1.0))

    design = build_nuisance_design(requests, models)

    assert set(design.column_channels) == {channel_key(gravity), channel_key(gradient)}
    for column_index, owner in enumerate(design.column_channels):
        for row_index, request in enumerate(requests):
            if channel_key(request.observable) != owner:
                assert design.matrix[row_index, column_index] == 0.0


def test_joint_inference_recovers_state_and_scores_latent_holdout() -> None:
    true_target = PointAnomalousMass(0.0, 0.0, 10.0, -70_000.0)
    alternative = PointAnomalousMass(10.0, 0.0, 15.0, -35_000.0)
    prior = DiscreteTargetPrior((true_target, alternative), (0.5, 0.5))
    spec = ScalarObservableSpec("g_d", "m/s^2", 0.0)
    requests = tuple(
        ObservableRequest(index, ObservationPoint(east, north), spec, 0, 0)
        for index, (east, north) in enumerate(((-5.0, 0.0), (0.0, 0.0), (5.0, 0.0)))
    )
    noise = _noise(spec, 1e-12)
    prepared = prepare_joint_model(requests, prior, (noise,))
    outcomes = tuple(_outcome(request, true_target) for request in requests)

    posterior = infer_prepared_joint_states(outcomes, prepared, 0.5)

    assert posterior.posterior_probability_m1 > 0.999
    assert posterior.conditional_m1_state_probabilities[0] > 0.999
    assert posterior.map_state_given_m1 == true_target
    assert len(posterior.joint_log_probabilities) == 3

    held_out = ObservableRequest(99, ObservationPoint(0.0, 5.0), spec, 0, 0)
    prediction = predict_latent_responses(posterior, prior, (held_out,))
    truth = observable_response(true_target, held_out)
    score = score_latent_responses(prediction, (truth,))
    assert score.root_mean_squared_error_si < 1e-12
    assert score.coverage_fraction_90 == 1.0


def test_multichannel_contract_refuses_missing_models_and_outcome_mismatch() -> None:
    target = PointAnomalousMass(0.0, 0.0, 10.0, -70_000.0)
    prior = DiscreteTargetPrior((target,), (1.0,))
    gravity = ScalarObservableSpec("g_d", "m/s^2", 0.0)
    gradient = ScalarObservableSpec("t_dd", "1/s^2", 0.0)
    gravity_request = ObservableRequest(0, ObservationPoint(0.0, 0.0), gravity, 0, 0)
    gradient_request = ObservableRequest(0, ObservationPoint(0.0, 0.0), gradient, 0, 0)

    with pytest.raises(ValueError, match="noise model"):
        prepare_joint_model((gravity_request, gradient_request), prior, (_noise(gravity, 1e-8),))

    prepared = prepare_joint_model((gravity_request,), prior, (_noise(gravity, 1e-8),))
    with pytest.raises(ValueError, match="exactly match"):
        infer_prepared_joint_states((_outcome(gradient_request, target),), prepared, 0.5)
    with pytest.raises(ValueError, match="equal non-zero"):
        score_latent_responses((), ())
