from __future__ import annotations

import pytest

from qsl_platform.physics import SphereDensityContrast
from qsl_platform.studies import (
    GridSurveyDesign,
    SyntheticNoiseModel,
    generate_sphere_observations,
    noise_standard_deviation_for_peak_snr,
)


def test_grid_has_registered_extent_and_row_major_points() -> None:
    design = GridSurveyDesign(0.0, 0.0, 20.0, 10.0, 1, 1)

    points = design.points

    assert len(points) == 25
    assert (points[0].east_m, points[0].north_m) == (-20.0, -20.0)
    assert (points[-1].east_m, points[-1].north_m) == (20.0, 20.0)


def test_generator_preserves_deployment_and_repeat_nesting() -> None:
    target = SphereDensityContrast(0.0, 0.0, 10.0, 2.0, -2_000.0)
    design = GridSurveyDesign(0.0, 0.0, 10.0, 10.0, 3, 2)
    noise = SyntheticNoiseModel(0.0, 1e-9)

    observations = generate_sphere_observations(target=target, design=design, noise=noise, seed=42)

    assert len(observations) == 3 * 9 * 2
    first_deployment_offsets = {
        row.deployment_offset_m_s2 for row in observations if row.deployment_index == 0
    }
    assert len(first_deployment_offsets) == 1
    same_point = [row for row in observations if row.deployment_index == 0 and row.point_index == 0]
    assert len(same_point) == 2
    assert same_point[0].gravity_down_m_s2 == same_point[1].gravity_down_m_s2
    assert all(
        row.provenance == "synthetic_observation_not_measurement_evidence" for row in observations
    )


def test_technical_repeats_receive_independent_white_noise_draws() -> None:
    design = GridSurveyDesign(0.0, 0.0, 10.0, 10.0, 1, 2)
    noise = SyntheticNoiseModel(1e-9, 0.0)

    observations = generate_sphere_observations(target=None, design=design, noise=noise, seed=42)
    same_point = [row for row in observations if row.point_index == 0]

    assert len(same_point) == 2
    assert same_point[0].white_noise_m_s2 != same_point[1].white_noise_m_s2
    assert same_point[0].deployment_offset_m_s2 == same_point[1].deployment_offset_m_s2


def test_generator_is_seeded_and_supports_no_target_hypothesis() -> None:
    design = GridSurveyDesign(0.0, 0.0, 10.0, 10.0, 1, 1)
    noise = SyntheticNoiseModel(1e-9, 1e-10)

    first = generate_sphere_observations(target=None, design=design, noise=noise, seed=7)
    second = generate_sphere_observations(target=None, design=design, noise=noise, seed=7)

    assert first == second
    assert all(row.noiseless_gravity_down_m_s2 == 0.0 for row in first)


def test_peak_snr_conversion_uses_explicit_synthetic_target() -> None:
    target = SphereDensityContrast(0.0, 0.0, 10.0, 2.0, -2_000.0)

    noise = noise_standard_deviation_for_peak_snr(target, 2.0)

    assert noise > 0.0
    with pytest.raises(ValueError, match="finite and positive"):
        noise_standard_deviation_for_peak_snr(target, 0.0)


def test_synthetic_contracts_refuse_invalid_designs() -> None:
    with pytest.raises(ValueError, match="integer number"):
        GridSurveyDesign(0.0, 0.0, 10.0, 3.0, 1, 1)
    with pytest.raises(ValueError, match="counts must be positive"):
        GridSurveyDesign(0.0, 0.0, 10.0, 10.0, 0, 1)
    with pytest.raises(ValueError, match="non-negative"):
        SyntheticNoiseModel(-1.0, 0.0)
