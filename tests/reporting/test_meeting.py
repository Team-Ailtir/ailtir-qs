from __future__ import annotations

import json
from pathlib import Path

import pytest

from ailtir_qs.reporting import build_meeting_package
from ailtir_qs.reporting.meeting import MATCHED_CLAIM, STRESS_CLAIM, authenticate_bundle
from ailtir_qs.studies.bundles import write_content_addressed_payload


def _matched_aggregate(
    snr: float,
    truth_family: str,
    east: float | None,
    north: float | None,
    positive_rate: float,
) -> dict[str, object]:
    return {
        "cell": {
            "truth_family": truth_family,
            "peak_signal_to_noise_ratio": snr,
            "spacing_ratio": 1.0,
            "independent_deployments": 1,
            "target_east_ratio": east,
            "target_north_ratio": north,
        },
        "positive_rate": positive_rate,
        "held_out_predictive": {"mean_coverage_fraction_90": 0.9},
    }


def _source_bundles(tmp_path: Path) -> tuple[Path, Path]:
    matched_aggregates: list[dict[str, object]] = []
    for snr in (0.5, 1.0, 2.0, 5.0, 10.0):
        matched_aggregates.extend(
            (
                _matched_aggregate(snr, "m0_no_target", None, None, 0.0),
                _matched_aggregate(
                    snr,
                    "m1_uniform_sphere",
                    0.0,
                    0.0,
                    0.5 if snr == 0.5 else 1.0,
                ),
                _matched_aggregate(
                    snr,
                    "m1_uniform_sphere",
                    0.5,
                    -0.5,
                    0.5 if snr == 0.5 else 1.0,
                ),
            )
        )
    matched = write_content_addressed_payload(
        {"claim_boundary": MATCHED_CLAIM, "aggregates": matched_aggregates},
        tmp_path / "matched",
        MATCHED_CLAIM,
    )
    stress = write_content_addressed_payload(
        {
            "claim_boundary": STRESS_CLAIM,
            "aggregates": [
                {
                    "cell": {
                        "peak_signal_to_noise_ratio": 5.0,
                        "spacing_ratio": 1.0,
                        "independent_deployments": 1,
                        "axis_east": 1.0,
                        "axis_north": 0.0,
                        "target_east_ratio": 0.0,
                        "target_north_ratio": 0.0,
                    },
                    "detection_rate": 1.0,
                    "mean_predictive_coverage_fraction_90": 0.4,
                    "standard_error_predictive_coverage_fraction_90": 0.02,
                    "mean_standardized_residual_root_mean_square": 2.0,
                    "mean_absolute_residual_axis_parallel_correlation": 0.5,
                    "mean_absolute_residual_axis_perpendicular_correlation": None,
                }
            ],
        },
        tmp_path / "stress",
        STRESS_CLAIM,
    )
    return matched, stress


def test_meeting_package_authenticates_sources_and_writes_complete_members(tmp_path: Path) -> None:
    matched, stress = _source_bundles(tmp_path)

    destination = build_meeting_package(matched, stress, tmp_path / "meeting", "test-code")
    manifest = json.loads((destination / "manifest.json").read_text())

    assert destination.name == manifest["package_sha256"]
    assert (destination / "executive-brief.md").is_file()
    assert (destination / "figures/survey-requirements.svg").is_file()
    assert (destination / "figures/model-discrepancy.svg").is_file()
    assert (destination / "machine-readable/summary.json").is_file()
    brief = (destination / "executive-brief.md").read_text()
    assert "synthetic and conditional" in brief
    assert "No tested design succeeded" in brief
    assert "40.0%" in brief


def test_bundle_authentication_rejects_tampered_member(tmp_path: Path) -> None:
    matched, _ = _source_bundles(tmp_path)
    (matched / "bundle.json").write_text("{}\n")

    with pytest.raises(ValueError, match="directory name"):
        authenticate_bundle(matched, MATCHED_CLAIM)
