from __future__ import annotations

from math import pi

import pytest

from qsl_platform.physics.gravity import (
    GRAVITATIONAL_CONSTANT_M3_KG_S2,
    ObservationPoint,
    SphereDensityContrast,
    sphere_gravity_anomaly,
)


def test_sphere_centreline_matches_exterior_point_mass_solution() -> None:
    target = SphereDensityContrast(0.0, 0.0, 10.0, 2.0, 1_000.0)

    anomaly = sphere_gravity_anomaly(target, ObservationPoint(0.0, 0.0))

    mass = (4.0 / 3.0) * pi * 2.0**3 * 1_000.0
    expected_down = GRAVITATIONAL_CONSTANT_M3_KG_S2 * mass / 10.0**2
    assert anomaly.east_m_s2 == pytest.approx(0.0)
    assert anomaly.north_m_s2 == pytest.approx(0.0)
    assert anomaly.down_m_s2 == pytest.approx(expected_down)
    assert anomaly.magnitude_m_s2 == pytest.approx(expected_down)


def test_cavity_has_negative_centreline_anomaly_and_inverse_square_decay() -> None:
    target = SphereDensityContrast(0.0, 0.0, 10.0, 2.0, -2_000.0)

    near = sphere_gravity_anomaly(target, ObservationPoint(0.0, 0.0))
    far = sphere_gravity_anomaly(target, ObservationPoint(0.0, 0.0, -10.0))

    assert near.down_m_s2 < 0.0
    assert far.down_m_s2 == pytest.approx(near.down_m_s2 / 4.0)


def test_model_refuses_invalid_target_or_interior_observation() -> None:
    with pytest.raises(ValueError, match="entirely below"):
        SphereDensityContrast(0.0, 0.0, 2.0, 2.0, -2_000.0)
    with pytest.raises(ValueError, match="non-zero"):
        SphereDensityContrast(0.0, 0.0, 10.0, 2.0, 0.0)
    target = SphereDensityContrast(0.0, 0.0, 10.0, 2.0, -2_000.0)
    with pytest.raises(ValueError, match="outside"):
        sphere_gravity_anomaly(target, ObservationPoint(0.0, 0.0, 10.0))
