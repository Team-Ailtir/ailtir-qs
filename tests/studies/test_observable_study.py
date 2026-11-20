from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ailtir_qs.studies.observable_study import (
    observable_target_prior,
    run_observable_value_study,
    verify_observable_value_bundle,
    write_observable_value_bundle,
)
from ailtir_qs.studies.observable_value import ObservableValuePlan, scientific_plan_sha256


def _smoke_plan() -> ObservableValuePlan:
    return replace(
        ObservableValuePlan("test-revision"),
        realizations_per_truth_family=1,
        baseline_peak_signal_to_noise_ratios=(2.0,),
        addition_peak_signal_to_noise_ratios=(2.0,),
        bootstrap_replicates=10,
    )


def test_observable_prior_is_normalized_and_contains_reference_state() -> None:
    prior = observable_target_prior(ObservableValuePlan("test-revision"))

    assert len(prior.states) == 625
    assert sum(prior.probabilities) == pytest.approx(1.0)
    assert any(
        state.center_east_m == 0.0
        and state.center_north_m == 0.0
        and state.center_down_m == 10.0
        and state.anomalous_mass_kg == -70_000.0
        for state in prior.states
    )


def test_smoke_study_is_paired_and_accounts_for_each_acquisition_package() -> None:
    bundle = run_observable_value_study(_smoke_plan())

    assert len(bundle.realizations) == 8
    assert len(bundle.aggregates) == 4
    assert {row.baseline_measurement_count for row in bundle.realizations} == {72}
    counts = {row.cell.package_name: row.addition_measurement_count for row in bundle.realizations}
    assert counts == {
        "horizontal_acceleration_pair": 144,
        "vertical_gradient": 72,
        "cross_gradient_pair": 144,
        "second_plane_down_acceleration": 72,
    }
    m1_rows = [row for row in bundle.realizations if row.truth_state_index is not None]
    assert len({row.truth_state_index for row in m1_rows}) == 1
    assert len({row.baseline for row in m1_rows}) == 1
    assert all(row.provenance == bundle.claim_boundary for row in bundle.realizations)
    assert all(
        aggregate.m0_realizations == aggregate.m1_realizations == 1
        for aggregate in bundle.aggregates
    )
    assert all(aggregate.channel_noise for aggregate in bundle.aggregates)


def test_observable_bundle_is_content_addressed_and_plan_verified(tmp_path: Path) -> None:
    plan = _smoke_plan()
    bundle = run_observable_value_study(plan)
    destination = write_observable_value_bundle(bundle, tmp_path)

    payload = verify_observable_value_bundle(destination, scientific_plan_sha256(plan))
    manifest = json.loads((destination / "manifest.json").read_text())

    assert destination.name == manifest["bundle_sha256"]
    assert payload["scientific_plan_sha256"] == scientific_plan_sha256(plan)

    (destination / "bundle.json").write_text("{}\n")
    with pytest.raises(ValueError, match="directory"):
        verify_observable_value_bundle(destination, scientific_plan_sha256(plan))
