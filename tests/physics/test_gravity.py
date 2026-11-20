from __future__ import annotations

from math import pi

import pytest

from ailtir_qs.physics.gravity import (
    GRAVITATIONAL_CONSTANT_M3_KG_S2,
    HorizontalCylinderDensityContrast,
    ObservationPoint,
    PointAnomalousMass,
    SphereDensityContrast,
    horizontal_cylinder_gravity_anomaly,
    point_mass_gravity_anomaly,
    point_mass_gravity_gradient,
    sphere_gravity_anomaly,
)


def _finite_difference_gradient(
    target: PointAnomalousMass, point: ObservationPoint, axis: str, step_m: float = 1e-4
) -> tuple[float, float, float]:
    offsets = {
        "east": (step_m, 0.0, 0.0),
        "north": (0.0, step_m, 0.0),
        "down": (0.0, 0.0, step_m),
    }
    east, north, down = offsets[axis]
    plus = point_mass_gravity_anomaly(
        target,
        ObservationPoint(point.east_m + east, point.north_m + north, point.down_m + down),
    )
    minus = point_mass_gravity_anomaly(
        target,
        ObservationPoint(point.east_m - east, point.north_m - north, point.down_m - down),
    )
    scale = 1.0 / (2.0 * step_m)
    return (
        (plus.east_m_s2 - minus.east_m_s2) * scale,
        (plus.north_m_s2 - minus.north_m_s2) * scale,
        (plus.down_m_s2 - minus.down_m_s2) * scale,
    )


def test_point_mass_gradient_axis_sign_trace_and_inverse_cube_scaling() -> None:
    positive = PointAnomalousMass(0.0, 0.0, 10.0, 70_000.0)
    negative = PointAnomalousMass(0.0, 0.0, 10.0, -70_000.0)
    point = ObservationPoint(0.0, 0.0)

    positive_tensor = point_mass_gravity_gradient(positive, point)
    negative_tensor = point_mass_gravity_gradient(negative, point)
    deeper_tensor = point_mass_gravity_gradient(PointAnomalousMass(0.0, 0.0, 20.0, 70_000.0), point)

    assert positive_tensor.down_down_per_s2 > 0.0
    assert positive_tensor.east_east_per_s2 < 0.0
    assert positive_tensor.north_north_per_s2 < 0.0
    assert negative_tensor.down_down_per_s2 == pytest.approx(-positive_tensor.down_down_per_s2)
    assert positive_tensor.trace_per_s2 == pytest.approx(0.0, abs=1e-24)
    assert deeper_tensor.down_down_per_s2 == pytest.approx(positive_tensor.down_down_per_s2 / 8.0)


def test_point_mass_gradient_matches_finite_differences_and_tensor_symmetry() -> None:
    target = PointAnomalousMass(3.0, -4.0, 11.0, -70_000.0)
    point = ObservationPoint(-2.0, 1.0, -0.5)
    tensor = point_mass_gravity_gradient(target, point)

    derivative_east = _finite_difference_gradient(target, point, "east")
    derivative_north = _finite_difference_gradient(target, point, "north")
    derivative_down = _finite_difference_gradient(target, point, "down")
    expected = (
        tensor.east_east_per_s2,
        tensor.north_east_per_s2,
        tensor.down_east_per_s2,
        tensor.east_north_per_s2,
        tensor.north_north_per_s2,
        tensor.down_north_per_s2,
        tensor.east_down_per_s2,
        tensor.north_down_per_s2,
        tensor.down_down_per_s2,
    )
    assert (*derivative_east, *derivative_north, *derivative_down) == pytest.approx(
        expected, rel=1e-9, abs=1e-20
    )
    assert tensor.east_north_per_s2 == pytest.approx(tensor.north_east_per_s2)
    assert tensor.east_down_per_s2 == pytest.approx(tensor.down_east_per_s2)
    assert tensor.north_down_per_s2 == pytest.approx(tensor.down_north_per_s2)


def test_point_mass_gradient_preserves_translation_and_east_north_permutation() -> None:
    target = PointAnomalousMass(4.0, -2.0, 12.0, -70_000.0)
    point = ObservationPoint(-3.0, 5.0, -1.0)
    original = point_mass_gravity_gradient(target, point)
    translated = point_mass_gravity_gradient(
        PointAnomalousMass(14.0, -22.0, 15.0, -70_000.0),
        ObservationPoint(7.0, -15.0, 2.0),
    )
    swapped = point_mass_gravity_gradient(
        PointAnomalousMass(-2.0, 4.0, 12.0, -70_000.0),
        ObservationPoint(5.0, -3.0, -1.0),
    )

    assert translated == original
    assert swapped.east_east_per_s2 == pytest.approx(original.north_north_per_s2)
    assert swapped.north_north_per_s2 == pytest.approx(original.east_east_per_s2)
    assert swapped.east_down_per_s2 == pytest.approx(original.north_down_per_s2)
    assert swapped.north_down_per_s2 == pytest.approx(original.east_down_per_s2)


def test_point_mass_gradient_refuses_source_coincidence() -> None:
    target = PointAnomalousMass(1.0, 2.0, 3.0, -1.0)
    with pytest.raises(ValueError, match="coincide"):
        point_mass_gravity_gradient(target, ObservationPoint(1.0, 2.0, 3.0))


def test_point_mass_matches_sphere_exterior_response() -> None:
    sphere = SphereDensityContrast(2.0, -1.0, 10.0, 2.0, -2_000.0)
    point_mass = PointAnomalousMass(2.0, -1.0, 10.0, sphere.anomalous_mass_kg)
    observation = ObservationPoint(-3.0, 4.0)

    expected = sphere_gravity_anomaly(sphere, observation)
    actual = point_mass_gravity_anomaly(point_mass, observation)

    assert actual.east_m_s2 == pytest.approx(expected.east_m_s2)
    assert actual.north_m_s2 == pytest.approx(expected.north_m_s2)
    assert actual.down_m_s2 == pytest.approx(expected.down_m_s2)


def test_point_mass_refuses_invalid_reference_geometry() -> None:
    with pytest.raises(ValueError, match="below the reference surface"):
        PointAnomalousMass(0.0, 0.0, 0.0, -1.0)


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
    with pytest.raises(ValueError, match="finite"):
        ObservationPoint(float("nan"), 0.0)
    with pytest.raises(ValueError, match="radius"):
        SphereDensityContrast(0.0, 0.0, 10.0, 0.0, -2_000.0)
    with pytest.raises(ValueError, match="entirely below"):
        SphereDensityContrast(0.0, 0.0, 2.0, 2.0, -2_000.0)
    with pytest.raises(ValueError, match="non-zero"):
        SphereDensityContrast(0.0, 0.0, 10.0, 2.0, 0.0)
    target = SphereDensityContrast(0.0, 0.0, 10.0, 2.0, -2_000.0)
    with pytest.raises(ValueError, match="outside"):
        sphere_gravity_anomaly(target, ObservationPoint(0.0, 0.0, 10.0))


def test_infinite_horizontal_cylinder_has_expected_peak_and_half_width() -> None:
    target = HorizontalCylinderDensityContrast(0.0, 0.0, 10.0, 2.0, 1.0, 0.0, -2_000.0)

    centre = horizontal_cylinder_gravity_anomaly(target, ObservationPoint(0.0, 0.0))
    half_width = horizontal_cylinder_gravity_anomaly(target, ObservationPoint(0.0, 10.0))

    expected_peak = (
        2.0
        * pi
        * GRAVITATIONAL_CONSTANT_M3_KG_S2
        * target.density_contrast_kg_m3
        * target.radius_m**2
        / target.center_down_m
    )
    assert centre.down_m_s2 == pytest.approx(expected_peak)
    assert half_width.down_m_s2 == pytest.approx(expected_peak / 2.0)


def test_infinite_horizontal_cylinder_is_invariant_along_axis() -> None:
    target = HorizontalCylinderDensityContrast(0.0, 0.0, 10.0, 2.0, 1.0, 0.0, 1_000.0)

    origin = horizontal_cylinder_gravity_anomaly(target, ObservationPoint(0.0, 3.0))
    along_axis = horizontal_cylinder_gravity_anomaly(target, ObservationPoint(100.0, 3.0))

    assert along_axis == pytest.approx(origin)


def test_horizontal_cylinder_vector_rotates_with_axis() -> None:
    east_axis = HorizontalCylinderDensityContrast(0.0, 0.0, 10.0, 2.0, 1.0, 0.0, 1_000.0)
    north_axis = HorizontalCylinderDensityContrast(0.0, 0.0, 10.0, 2.0, 0.0, 1.0, 1_000.0)

    east_axis_result = horizontal_cylinder_gravity_anomaly(east_axis, ObservationPoint(0.0, -3.0))
    north_axis_result = horizontal_cylinder_gravity_anomaly(north_axis, ObservationPoint(-3.0, 0.0))

    assert east_axis_result.north_m_s2 == pytest.approx(north_axis_result.east_m_s2)
    assert east_axis_result.down_m_s2 == pytest.approx(north_axis_result.down_m_s2)
    assert east_axis_result.east_m_s2 == pytest.approx(0.0)
    assert north_axis_result.north_m_s2 == pytest.approx(0.0)


def test_horizontal_cylinder_refuses_non_unit_axis_and_interior_observation() -> None:
    with pytest.raises(ValueError, match="finite"):
        HorizontalCylinderDensityContrast(0.0, 0.0, 10.0, 2.0, float("nan"), 0.0, -2_000.0)
    with pytest.raises(ValueError, match="radius"):
        HorizontalCylinderDensityContrast(0.0, 0.0, 10.0, 0.0, 1.0, 0.0, -2_000.0)
    with pytest.raises(ValueError, match="entirely below"):
        HorizontalCylinderDensityContrast(0.0, 0.0, 2.0, 2.0, 1.0, 0.0, -2_000.0)
    with pytest.raises(ValueError, match="unit vector"):
        HorizontalCylinderDensityContrast(0.0, 0.0, 10.0, 2.0, 2.0, 0.0, -2_000.0)
    with pytest.raises(ValueError, match="non-zero"):
        HorizontalCylinderDensityContrast(0.0, 0.0, 10.0, 2.0, 1.0, 0.0, 0.0)
    target = HorizontalCylinderDensityContrast(0.0, 0.0, 10.0, 2.0, 1.0, 0.0, -2_000.0)
    with pytest.raises(ValueError, match="outside"):
        horizontal_cylinder_gravity_anomaly(target, ObservationPoint(0.0, 0.0, 10.0))
