from __future__ import annotations

import json
from pathlib import Path

import pytest

from qsl_platform.studies.design_sweep import (
    SyntheticSweepPlan,
    canonical_target_prior,
    expand_sweep_cells,
    run_synthetic_sweep,
    stable_realization_seed,
    wilson_interval_95,
    write_content_addressed_bundle,
)


def test_canonical_plan_expands_without_duplicate_m0_positions() -> None:
    cells = expand_sweep_cells(SyntheticSweepPlan("test-code"))
    m0 = [cell for cell in cells if cell.truth_family == "m0_no_target"]
    m1 = [cell for cell in cells if cell.truth_family == "m1_uniform_sphere"]

    assert len(m0) == 45
    assert len(m1) == 90
    assert all(cell.target_east_ratio is None and cell.target_north_ratio is None for cell in m0)


def test_prior_is_explicit_normalized_and_contains_reference_truths() -> None:
    prior = canonical_target_prior(SyntheticSweepPlan("test-code"))

    assert len(prior.states) == 625
    assert sum(prior.probabilities) == pytest.approx(1.0)
    assert all(probability > 0.0 for probability in prior.probabilities)
    assert any(
        state.center_east_m == 5.0
        and state.center_north_m == -5.0
        and state.center_down_m == 10.0
        and state.anomalous_mass_kg == -70_000.0
        for state in prior.states
    )


def test_seeds_are_stable_and_separate_truth_families() -> None:
    plan = SyntheticSweepPlan("test-code")
    cells = expand_sweep_cells(plan)

    first = stable_realization_seed(plan, cells[0], 0)

    assert first == stable_realization_seed(plan, cells[0], 0)
    assert first != stable_realization_seed(plan, cells[1], 0)
    assert first != stable_realization_seed(plan, cells[0], 1)


def test_wilson_interval_matches_known_zero_success_case() -> None:
    lower, upper = wilson_interval_95(0, 10)

    assert lower == pytest.approx(0.0)
    assert upper == pytest.approx(0.2775328, rel=1e-6)
    with pytest.raises(ValueError, match="positive trials"):
        wilson_interval_95(0, 0)


def test_smoke_sweep_is_labeled_and_content_addressed(tmp_path: Path) -> None:
    plan = SyntheticSweepPlan(
        "test-code",
        realizations_per_cell=1,
        spacing_ratios=(1.0,),
        independent_deployments=(1,),
        peak_signal_to_noise_ratios=(2.0,),
        target_position_ratios=((0.0, 0.0),),
    )

    bundle = run_synthetic_sweep(plan)
    destination = write_content_addressed_bundle(bundle, tmp_path)
    manifest = json.loads((destination / "manifest.json").read_text())

    assert len(bundle.realizations) == 2
    assert {row.measurement_count for row in bundle.realizations} == {25}
    assert all(
        row.provenance == "synthetic_conditional_not_qsl_field_evidence"
        for row in bundle.realizations
    )
    assert destination.name == manifest["bundle_sha256"]
    assert (destination / "bundle.json").is_file()
    m0 = next(row for row in bundle.realizations if row.cell.truth_family == "m0_no_target")
    m1_aggregate = next(
        row for row in bundle.aggregates if row.cell.truth_family == "m1_uniform_sphere"
    )
    assert m0.truth_model_family == "no_target_background_and_noise"
    assert len(m1_aggregate.marginal_coverage) == 12


def test_plan_refuses_invalid_or_empty_axes() -> None:
    with pytest.raises(ValueError, match="spacing ratios"):
        SyntheticSweepPlan("test-code", spacing_ratios=())
    with pytest.raises(ValueError, match="signal-to-noise"):
        SyntheticSweepPlan("test-code", peak_signal_to_noise_ratios=(0.0,))
    with pytest.raises(ValueError, match="deployment counts"):
        SyntheticSweepPlan("test-code", independent_deployments=(0,))
    with pytest.raises(ValueError, match="target positions"):
        SyntheticSweepPlan("test-code", target_position_ratios=())
