from __future__ import annotations

from dataclasses import replace

import pytest

from ailtir_qs.studies.observable_value import (
    CLAIM_BOUNDARY,
    EXPECTED_SCIENTIFIC_PLAN_SHA256,
    ObservableValuePlan,
    ScalarObservableSpec,
    canonical_addition_packages,
    canonical_observable_value_plan,
    scientific_plan_sha256,
)


def test_canonical_observable_plan_is_frozen_and_code_identity_independent() -> None:
    first = ObservableValuePlan("revision-a")
    second = ObservableValuePlan("revision-b")

    assert scientific_plan_sha256(first) == scientific_plan_sha256(second)
    assert scientific_plan_sha256(first) == EXPECTED_SCIENTIFIC_PLAN_SHA256
    assert canonical_observable_value_plan("revision-a") == first
    assert first.claim_boundary == CLAIM_BOUNDARY
    assert len(first.additions) == 4


def test_observable_plan_refuses_schema_and_unit_drift() -> None:
    with pytest.raises(ValueError, match="physical quantity"):
        ScalarObservableSpec("t_dd", "m/s^2", 0.0)

    plan = ObservableValuePlan("revision")
    with pytest.raises(ValueError, match="package schema"):
        replace(plan, additions=canonical_addition_packages()[:-1])
    with pytest.raises(ValueError, match="grid spacing"):
        replace(plan, grid_spacing_m=6.0)
