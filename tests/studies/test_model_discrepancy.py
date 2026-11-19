from __future__ import annotations

import json
from math import pi
from pathlib import Path

import pytest

from qsl_platform.physics import (
    HorizontalCylinderDensityContrast,
    ObservationPoint,
    horizontal_cylinder_gravity_anomaly,
)
from qsl_platform.physics.gravity import GRAVITATIONAL_CONSTANT_M3_KG_S2
from qsl_platform.studies.design_sweep import (
    SyntheticSweepPlan,
    expand_sweep_cells,
    stable_realization_seed,
)
from qsl_platform.studies.model_discrepancy import (
    CylinderStressPlan,
    expand_cylinder_stress_cells,
    run_cylinder_stress,
    stable_cylinder_stress_seed,
    write_cylinder_stress_bundle,
)


def _base_plan() -> SyntheticSweepPlan:
    return SyntheticSweepPlan("test-code", realizations_per_cell=1)


def test_cylinder_radius_matches_reference_point_mass_peak() -> None:
    plan = CylinderStressPlan(_base_plan(), realizations_per_cell=1)
    base = plan.matched_plan
    target = HorizontalCylinderDensityContrast(
        0.0,
        0.0,
        base.reference_depth_m,
        plan.cylinder_radius_m,
        1.0,
        0.0,
        plan.density_contrast_kg_m3,
    )

    cylinder_peak = abs(
        horizontal_cylinder_gravity_anomaly(target, ObservationPoint(0.0, 0.0)).down_m_s2
    )
    point_peak = (
        GRAVITATIONAL_CONSTANT_M3_KG_S2
        * abs(base.reference_anomalous_mass_kg)
        / base.reference_depth_m**2
    )

    assert cylinder_peak == pytest.approx(point_peak)
    assert target.anomalous_line_mass_kg_m == pytest.approx(
        pi * plan.cylinder_radius_m**2 * plan.density_contrast_kg_m3
    )


def test_canonical_stress_plan_has_twelve_disjoint_cells_and_seed_namespace() -> None:
    base = _base_plan()
    plan = CylinderStressPlan(base, realizations_per_cell=1)
    stress_cells = expand_cylinder_stress_cells(plan)

    assert len(stress_cells) == 12
    assert stable_cylinder_stress_seed(plan, stress_cells[0], 0) != stable_realization_seed(
        base, expand_sweep_cells(base)[0], 0
    )


def test_cylinder_stress_smoke_is_labeled_without_point_parameter_coverage(
    tmp_path: Path,
) -> None:
    plan = CylinderStressPlan(
        _base_plan(),
        realizations_per_cell=1,
        designs=((5.0, 1.0, 1),),
        axis_vectors=((1.0, 0.0),),
        target_position_ratios=((0.0, 0.0),),
    )

    bundle = run_cylinder_stress(plan)
    destination = write_cylinder_stress_bundle(bundle, tmp_path)
    manifest = json.loads((destination / "manifest.json").read_text())

    assert len(bundle.realizations) == 1
    result = bundle.realizations[0]
    assert result.truth_model_family == "newtonian_infinite_horizontal_cylinder_exterior"
    assert result.study_lane == "synthetic_model_discrepancy_stress"
    assert not hasattr(result, "anomalous_mass_coverage")
    assert bundle.point_parameter_coverage_status == "not_applicable_to_infinite_cylinder_truth"
    assert bundle.aggregates[0].standard_error_predictive_coverage_fraction_90 == 0.0
    assert destination.name == manifest["bundle_sha256"]


def test_stress_plan_refuses_non_unit_axis() -> None:
    with pytest.raises(ValueError, match="unit vectors"):
        CylinderStressPlan(_base_plan(), axis_vectors=((2.0, 0.0),))
    with pytest.raises(ValueError, match="triples"):
        CylinderStressPlan(_base_plan(), designs=((1.0, 0.5),))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite east/north pairs"):
        CylinderStressPlan(_base_plan(), target_position_ratios=((float("nan"), 0.0),))
