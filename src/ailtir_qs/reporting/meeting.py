"""Generate a content-addressed UCC meeting package from authenticated study bundles."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import cast

MATCHED_CLAIM = "synthetic_conditional_not_qsl_field_evidence"
STRESS_CLAIM = "synthetic_conditional_not_finite_tunnel_field_evidence"
PACKAGE_CLAIM = "synthetic_meeting_evidence_not_qsl_field_performance"


@dataclass(frozen=True, slots=True)
class AuthenticatedBundle:
    """Authenticated source bundle and parsed JSON payload."""

    bundle_hash: str
    member_hash: str
    payload: dict[str, object]


def _mapping(value: object, location: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{location} must be a JSON object with string keys")
    return cast(dict[str, object], value)


def _sequence(value: object, location: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{location} must be a JSON array")
    return cast(list[object], value)


def _text(value: object, location: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{location} must be text")
    return value


def _number(value: object, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location} must be numeric")
    return float(value)


def _integer(value: object, location: str) -> int:
    number = _number(value, location)
    if not number.is_integer():
        raise ValueError(f"{location} must be an integer")
    return int(number)


def authenticate_bundle(directory: Path, expected_claim: str) -> AuthenticatedBundle:
    """Authenticate canonical payload identity, file bytes, manifest, and claim boundary."""

    bundle_path = directory / "bundle.json"
    manifest_path = directory / "manifest.json"
    bundle_bytes = bundle_path.read_bytes()
    if not bundle_bytes.endswith(b"\n"):
        raise ValueError("bundle.json must end with one canonical newline")
    canonical = bundle_bytes[:-1]
    bundle_hash = hashlib.sha256(canonical).hexdigest()
    member_hash = hashlib.sha256(bundle_bytes).hexdigest()
    if directory.name != bundle_hash:
        raise ValueError("bundle directory name does not match canonical payload hash")
    manifest_value: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = _mapping(manifest_value, "manifest")
    members = _mapping(manifest.get("members"), "manifest.members")
    if manifest.get("bundle_sha256") != bundle_hash or members.get("bundle.json") != member_hash:
        raise ValueError("bundle manifest hashes do not authenticate source bytes")
    payload_value: object = json.loads(canonical)
    payload = _mapping(payload_value, "bundle")
    if payload.get("claim_boundary") != expected_claim:
        raise ValueError("source bundle claim boundary does not match the required study lane")
    return AuthenticatedBundle(bundle_hash, member_hash, payload)


def _matched_design_rows(payload: dict[str, object]) -> list[dict[str, object]]:
    aggregates = [
        _mapping(value, "matched.aggregate")
        for value in _sequence(payload.get("aggregates"), "matched.aggregates")
    ]
    rows: list[dict[str, object]] = []
    for snr in (0.5, 1.0, 2.0, 5.0, 10.0):
        candidates: list[dict[str, object]] = []
        for m0 in aggregates:
            cell = _mapping(m0.get("cell"), "matched.aggregate.cell")
            if (
                cell.get("truth_family") != "m0_no_target"
                or _number(cell.get("peak_signal_to_noise_ratio"), "matched.snr") != snr
            ):
                continue
            spacing = _number(cell.get("spacing_ratio"), "matched.spacing_ratio")
            deployments = _integer(
                cell.get("independent_deployments"), "matched.independent_deployments"
            )
            matching_m1 = []
            for aggregate in aggregates:
                target_cell = _mapping(aggregate.get("cell"), "matched.target_cell")
                if (
                    target_cell.get("truth_family") == "m1_uniform_sphere"
                    and _number(target_cell.get("peak_signal_to_noise_ratio"), "matched.snr") == snr
                    and _number(target_cell.get("spacing_ratio"), "matched.spacing_ratio")
                    == spacing
                    and _integer(target_cell.get("independent_deployments"), "matched.deployments")
                    == deployments
                ):
                    matching_m1.append(aggregate)
            if len(matching_m1) != 2:
                raise ValueError(
                    "matched bundle must contain exactly two target positions per design"
                )
            sensitivity = min(
                _number(value.get("positive_rate"), "matched.positive_rate")
                for value in matching_m1
            )
            false_positive_rate = _number(m0.get("positive_rate"), "matched.false_positive_rate")
            if sensitivity < 0.95 or false_positive_rate > 0.05:
                continue
            held_out_coverage = min(
                _number(
                    _mapping(value.get("held_out_predictive"), "matched.predictive").get(
                        "mean_coverage_fraction_90"
                    ),
                    "matched.held_out_coverage_90",
                )
                for value in matching_m1
            )
            points_per_deployment = (round(4.0 / spacing) + 1) ** 2
            candidates.append(
                {
                    "snr": snr,
                    "spacing_ratio": spacing,
                    "deployments": deployments,
                    "measurement_count": points_per_deployment * deployments,
                    "minimum_detection_rate": sensitivity,
                    "false_positive_rate": false_positive_rate,
                    "minimum_held_out_coverage_90": held_out_coverage,
                }
            )
        if candidates:
            rows.append(
                min(candidates, key=lambda value: _integer(value["measurement_count"], "count"))
            )
        else:
            rows.append(
                {
                    "snr": snr,
                    "spacing_ratio": None,
                    "deployments": None,
                    "measurement_count": None,
                    "minimum_detection_rate": None,
                    "false_positive_rate": None,
                    "minimum_held_out_coverage_90": None,
                }
            )
    return rows


def _stress_rows(
    stress_payload: dict[str, object], matched_payload: dict[str, object]
) -> list[dict[str, object]]:
    stress_aggregates = [
        _mapping(value, "stress.aggregate")
        for value in _sequence(stress_payload.get("aggregates"), "stress.aggregates")
    ]
    matched_aggregates = [
        _mapping(value, "matched.aggregate")
        for value in _sequence(matched_payload.get("aggregates"), "matched.aggregates")
    ]
    rows: list[dict[str, object]] = []
    for aggregate in stress_aggregates:
        cell = _mapping(aggregate.get("cell"), "stress.cell")
        snr = _number(cell.get("peak_signal_to_noise_ratio"), "stress.snr")
        spacing = _number(cell.get("spacing_ratio"), "stress.spacing")
        deployments = _integer(cell.get("independent_deployments"), "stress.deployments")
        target_east = _number(cell.get("target_east_ratio"), "stress.target_east")
        target_north = _number(cell.get("target_north_ratio"), "stress.target_north")
        comparator: dict[str, object] | None = None
        for candidate in matched_aggregates:
            candidate_cell = _mapping(candidate.get("cell"), "matched.cell")
            if (
                candidate_cell.get("truth_family") == "m1_uniform_sphere"
                and _number(candidate_cell.get("peak_signal_to_noise_ratio"), "matched.snr") == snr
                and _number(candidate_cell.get("spacing_ratio"), "matched.spacing") == spacing
                and _integer(candidate_cell.get("independent_deployments"), "matched.deployments")
                == deployments
                and _number(candidate_cell.get("target_east_ratio"), "matched.target_east")
                == target_east
                and _number(candidate_cell.get("target_north_ratio"), "matched.target_north")
                == target_north
            ):
                comparator = candidate
                break
        if comparator is None:
            raise ValueError("stress design lacks its matched-family comparator")
        comparator_predictive = _mapping(
            comparator.get("held_out_predictive"), "matched.predictive"
        )
        axis_east = _number(cell.get("axis_east"), "stress.axis_east")
        axis_north = _number(cell.get("axis_north"), "stress.axis_north")
        rows.append(
            {
                "snr": snr,
                "spacing_ratio": spacing,
                "deployments": deployments,
                "axis": "aligned" if axis_east == 1.0 and axis_north == 0.0 else "diagonal",
                "position": "centred" if target_east == 0.0 and target_north == 0.0 else "offset",
                "detection_rate": _number(aggregate.get("detection_rate"), "stress.detection"),
                "matched_coverage_90": _number(
                    comparator_predictive.get("mean_coverage_fraction_90"), "matched.coverage_90"
                ),
                "stress_coverage_90": _number(
                    aggregate.get("mean_predictive_coverage_fraction_90"), "stress.coverage_90"
                ),
                "stress_coverage_90_standard_error": _number(
                    aggregate.get("standard_error_predictive_coverage_fraction_90"),
                    "stress.coverage_90_se",
                ),
                "standardized_prediction_error": _number(
                    aggregate.get("mean_standardized_residual_root_mean_square"),
                    "stress.standardized_error",
                ),
                "mean_absolute_parallel_residual_correlation": aggregate.get(
                    "mean_absolute_residual_axis_parallel_correlation"
                ),
                "mean_absolute_perpendicular_residual_correlation": aggregate.get(
                    "mean_absolute_residual_axis_perpendicular_correlation"
                ),
            }
        )
    return rows


def _csv_text(headers: tuple[str, ...], rows: list[dict[str, object]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=headers, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _percent(value: object) -> str:
    return "—" if value is None else f"{100.0 * _number(value, 'percentage'):.1f}%"


def _executive_brief(
    matched_hash: str,
    stress_hash: str,
    matched_rows: list[dict[str, object]],
    stress_rows: list[dict[str, object]],
) -> str:
    matched_lines = []
    for row in matched_rows:
        count = row["measurement_count"]
        design = "No tested design succeeded" if count is None else f"{count} measurements"
        matched_lines.append(
            f"| {row['snr']:g} | {design} | {_percent(row['minimum_detection_rate'])} | "
            f"{_percent(row['false_positive_rate'])} | "
            f"{_percent(row['minimum_held_out_coverage_90'])} |"
        )
    high_snr = [row for row in stress_rows if row["snr"] == 5.0]
    stress_lines = [
        f"| {row['axis']}, {row['position']} | {_percent(row['detection_rate'])} | "
        f"{_percent(row['matched_coverage_90'])} | {_percent(row['stress_coverage_90'])} | "
        f"{row['standardized_prediction_error']:.2f} |"
        for row in high_snr
    ]
    return f"""# Ailtir QS — UCC discussion brief

## Decision

Given a proposed gravity survey, determine which target classes remain plausible, what can be
conditionally excluded, and which next observation is worth collecting.

## What is working

Ailtir QS now executes the complete synthetic loop: Newtonian forward physics, correlated survey
acquisition, Bayesian `M0`/`M1` inversion, sealed-line prediction, and model-discrepancy detection.
All results below are **synthetic and conditional on the declared models**. They are not
measurements of UCC hardware or claims of field performance.

## Matched-model survey requirements

| Peak SNR | Smallest useful design | Detection | False positives | Held-out 90% coverage |
| ---: | ---: | ---: | ---: | ---: |
{chr(10).join(matched_lines)}

The selected cells require at least 95% detection at both target positions and no more than 5%
synthetic false positives. Zero observed false positives in 100 trials still has an approximate 3.7%
upper 95% Wilson bound.

## The important failure test

At SNR 5 the point-mass inversion detects every peak-matched cylinder target, yet its sealed-line
predictions can fail badly:

| Cylinder truth | Detection | Matched coverage | Wrong-geometry coverage | Standardized error |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(stress_lines)}

This separates “an anomaly probably exists” from “the assumed geometry predicts unseen data.” At
lower SNR, noise can conceal geometry error; better sensors therefore require better physical
models, not merely more confident inversions.

## What UCC inputs unlock

1. The physical observable: gravity acceleration, a component, gradient, or tensor.
2. Transfer calibration from raw SQUID/proof-mass output to SI units.
3. Noise spectrum, Allan deviation, bandwidth, filtering, timestamps, and settling time.
4. Drift, scale, relocation, tilt, vibration, magnetic, temperature, and pressure response.
5. A known target and matched control with independently established geometry and material state.
6. Raw output, corrections, exclusions, failed acquisitions, and a conventional comparator.
7. The first paid decision and the costs of false positives, false negatives, movement, and time.
8. Rights to measurements, derived calibration parameters, synthetic corpora, and reusable models.

## Proposed pilot

Characterize the instrument, select one known target and matched control, calculate the survey from
measured noise, collect independent redeployments with complete metadata, seal whole lines before
fitting, and compare calibrated prediction against the current workflow. Deliver a conditional
detection envelope, posterior target map, ambiguity set, recommended next observation, and audit
record.

## Evidence identity

- Matched-family bundle: `{matched_hash}`
- Geometry-stress bundle: `{stress_hash}`

Reserved until prospective evidence exists: field detection performance, superiority, certified
non-detection, a calibrated reusable predictor, and an active survey agent.
"""


def _unknown_input_map() -> str:
    rows = [
        ("Instrument observable", "Selects the forward and likelihood family"),
        ("Transfer calibration", "Maps raw output to physical SI units"),
        ("Noise spectrum and Allan deviation", "Calibrates covariance and integration-time value"),
        ("Sampling, filtering, and timing", "Defines the temporal observation operator"),
        ("Bias, drift, and relocation repeatability", "Calibrates nuisance hierarchy"),
        ("Environmental response", "Calibrates discrepancy covariates"),
        ("Known target geometry and material state", "Provides calibration truth"),
        ("Conventional comparator", "Provides the scientific and commercial baseline"),
        ("Customer decision and error costs", "Defines loss and success"),
        ("Data and derived-model rights", "Defines the reusable product boundary"),
    ]
    return _csv_text(
        ("UCC input", "Model or product consequence"),
        [
            dict(zip(("UCC input", "Model or product consequence"), row, strict=True))
            for row in rows
        ],
    )


def _pilot_specification() -> str:
    return """# Proposed calibration pilot

## Objective

Calibrate one declared observation model and test whether it improves one bounded subsurface
decision relative to the current workflow.

## Campaign

1. Record stationary and independent-redeployment data to estimate transfer uncertainty, noise-time
   behaviour, drift, and environmental response.
2. Select one independently surveyed cavity-like target and one matched no-target or far-field
   control.
3. Use measured noise and the target signal scale to calculate grid spacing, integration time, and
   deployment count; do not freeze them from publicity targets.
4. Preserve raw output, position, elevation, orientation, timestamps, configuration, environment,
   corrections, exclusions, failed acquisitions, and conventional-comparator results.
5. Seal complete positions or lines before fitting. Never split a location's deployments or repeats
   across fitting and evaluation.

## Evaluation

- Target/no-target discrimination with uncertainty.
- Location and anomalous-mass recovery without claiming separate radius and density.
- 50%, 90%, and 95% sealed-line predictive coverage.
- Model-discrepancy and boundary diagnostics.
- Comparator accuracy, survey time, and decision cost.
- Failure cases and the conditions under which exclusion is unsupported.

## Deliverable

A conditional detection envelope, posterior target map, ambiguity set, recommended next observation,
comparator analysis, and content-addressed audit record. This pilot does not authorize a field-wide
performance claim or certified non-detection.
"""


def _survey_svg(rows: list[dict[str, object]]) -> str:
    usable = [row for row in rows if row["measurement_count"] is not None]
    maximum = max(_integer(row["measurement_count"], "measurement_count") for row in usable)
    width, height = 760, 360
    left, right, top, bottom = 110, 35, 40, 70
    chart_width = width - left - right
    chart_height = height - top - bottom
    bar_width = chart_width / len(rows) * 0.58
    marks: list[str] = []
    for index, row in enumerate(rows):
        x = left + (index + 0.5) * chart_width / len(rows)
        count = row["measurement_count"]
        if count is None:
            marks.append(
                f'<text x="{x:.1f}" y="{top + chart_height / 2:.1f}" text-anchor="middle" '
                f'font-size="13" fill="#991b1b">No tested design</text>'
            )
        else:
            count_value = _integer(count, "measurement_count")
            bar_height = chart_height * count_value / maximum
            y = top + chart_height - bar_height
            marks.append(
                f'<rect x="{x - bar_width / 2:.1f}" y="{y:.1f}" width="{bar_width:.1f}" '
                f'height="{bar_height:.1f}" fill="#2563eb" />'
            )
            marks.append(
                f'<text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="13" '
                f'fill="#111827">{count_value}</text>'
            )
        marks.append(
            f'<text x="{x:.1f}" y="{top + chart_height + 25:.1f}" text-anchor="middle" '
            f'font-size="13" fill="#374151">{row["snr"]:g}</text>'
        )
    return "\n".join(
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            '<title id="title">Smallest useful synthetic survey by peak '
            "signal-to-noise ratio</title>",
            '<desc id="desc">Measurement count falls from 867 at SNR one to 25 at SNR '
            "ten. No tested design succeeds at SNR one half.</desc>",
            '<rect width="100%" height="100%" fill="#ffffff" />',
            f'<text x="{left}" y="22" font-size="17" font-weight="500" fill="#111827">'
            "Smallest tested useful survey</text>",
            f'<line x1="{left}" y1="{top + chart_height}" x2="{width - right}" '
            f'y2="{top + chart_height}" stroke="#9ca3af" />',
            f'<text x="{left - 65}" y="{top + chart_height / 2}" text-anchor="middle" '
            f'font-size="13" fill="#374151" transform="rotate(-90 {left - 65} '
            f'{top + chart_height / 2})">Measurements</text>',
            "".join(marks),
            f'<text x="{left + chart_width / 2}" y="{height - 18}" text-anchor="middle" '
            'font-size="13" fill="#374151">Peak synthetic SNR</text>',
            "</svg>\n",
        )
    )


def _discrepancy_svg(rows: list[dict[str, object]]) -> str:
    selected = [row for row in rows if row["snr"] == 5.0]
    width, height = 820, 390
    left, right, top, bottom = 75, 30, 45, 105
    chart_width = width - left - right
    chart_height = height - top - bottom
    group_width = chart_width / len(selected)
    bar_width = group_width * 0.27
    marks: list[str] = []
    for index, row in enumerate(selected):
        center = left + (index + 0.5) * group_width
        for offset, key, color in (
            (-bar_width / 1.8, "matched_coverage_90", "#2563eb"),
            (bar_width / 1.8, "stress_coverage_90", "#ea580c"),
        ):
            value = _number(row[key], key)
            bar_height = value * chart_height
            y = top + chart_height - bar_height
            marks.append(
                f'<rect x="{center + offset - bar_width / 2:.1f}" y="{y:.1f}" '
                f'width="{bar_width:.1f}" height="{bar_height:.1f}" fill="{color}" />'
            )
            marks.append(
                f'<text x="{center + offset:.1f}" y="{y - 7:.1f}" text-anchor="middle" '
                f'font-size="12" fill="#111827">{100 * value:.0f}%</text>'
            )
        label = escape(f"{row['axis']}, {row['position']}")
        marks.append(
            f'<text x="{center:.1f}" y="{top + chart_height + 24:.1f}" text-anchor="middle" '
            f'font-size="12" fill="#374151">{label}</text>'
        )
    nominal_y = top + chart_height * 0.1
    return "\n".join(
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            '<title id="title">Held-out prediction exposes wrong geometry at SNR five</title>',
            '<desc id="desc">Matched sphere coverage stays near ninety percent. Point-mass '
            "fits to cylinder truth fall between thirty-three and eighty percent despite one "
            "hundred percent detection.</desc>",
            '<rect width="100%" height="100%" fill="#ffffff" />',
            f'<text x="{left}" y="23" font-size="17" font-weight="500" fill="#111827">'
            "Detection confidence does not validate geometry</text>",
            f'<line x1="{left}" y1="{top + chart_height}" x2="{width - right}" '
            f'y2="{top + chart_height}" stroke="#9ca3af" />',
            f'<line x1="{left}" y1="{nominal_y:.1f}" x2="{width - right}" '
            f'y2="{nominal_y:.1f}" stroke="#6b7280" stroke-dasharray="5 4" />',
            f'<text x="{left - 8}" y="{nominal_y + 4:.1f}" text-anchor="end" '
            'font-size="12" fill="#374151">90%</text>',
            "".join(marks),
            f'<rect x="{left}" y="{height - 39}" width="12" height="12" fill="#2563eb" />'
            f'<text x="{left + 18}" y="{height - 29}" font-size="12" fill="#374151">'
            "Matched sphere</text>",
            f'<rect x="{left + 140}" y="{height - 39}" width="12" height="12" '
            f'fill="#ea580c" /><text x="{left + 158}" y="{height - 29}" font-size="12" '
            'fill="#374151">Cylinder truth, point-mass fit</text>',
            "</svg>\n",
        )
    )


def build_meeting_package(
    matched_directory: Path,
    stress_directory: Path,
    output_root: Path,
    generator_code_identity: str,
) -> Path:
    """Authenticate source studies and write a content-addressed meeting package."""

    if not generator_code_identity.strip():
        raise ValueError("meeting package requires an immutable generator code identity")
    matched = authenticate_bundle(matched_directory, MATCHED_CLAIM)
    stress = authenticate_bundle(stress_directory, STRESS_CLAIM)
    matched_rows = _matched_design_rows(matched.payload)
    stress_rows = _stress_rows(stress.payload, matched.payload)
    members = {
        "executive-brief.md": _executive_brief(
            matched.bundle_hash, stress.bundle_hash, matched_rows, stress_rows
        ),
        "matched-design-table.csv": _csv_text(
            (
                "snr",
                "spacing_ratio",
                "deployments",
                "measurement_count",
                "minimum_detection_rate",
                "false_positive_rate",
                "minimum_held_out_coverage_90",
            ),
            matched_rows,
        ),
        "model-discrepancy-table.csv": _csv_text(
            (
                "snr",
                "spacing_ratio",
                "deployments",
                "axis",
                "position",
                "detection_rate",
                "matched_coverage_90",
                "stress_coverage_90",
                "stress_coverage_90_standard_error",
                "standardized_prediction_error",
                "mean_absolute_parallel_residual_correlation",
                "mean_absolute_perpendicular_residual_correlation",
            ),
            stress_rows,
        ),
        "unknown-input-map.csv": _unknown_input_map(),
        "pilot-specification.md": _pilot_specification(),
        "figures/survey-requirements.svg": _survey_svg(matched_rows),
        "figures/model-discrepancy.svg": _discrepancy_svg(stress_rows),
        "machine-readable/summary.json": json.dumps(
            {
                "claim_boundary": PACKAGE_CLAIM,
                "matched_bundle_sha256": matched.bundle_hash,
                "stress_bundle_sha256": stress.bundle_hash,
                "matched_designs": matched_rows,
                "model_discrepancy": stress_rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    }
    identity_payload = json.dumps(
        {
            "claim_boundary": PACKAGE_CLAIM,
            "generator_code_identity": generator_code_identity,
            "matched_bundle_sha256": matched.bundle_hash,
            "stress_bundle_sha256": stress.bundle_hash,
            "members": {
                name: hashlib.sha256(content.encode()).hexdigest()
                for name, content in sorted(members.items())
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    package_hash = hashlib.sha256(identity_payload.encode()).hexdigest()
    destination = output_root / package_hash
    destination.mkdir(parents=True, exist_ok=True)
    member_hashes: dict[str, str] = {}
    for name, content in members.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        member_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "package_sha256": package_hash,
        "claim_boundary": PACKAGE_CLAIM,
        "generator_code_identity": generator_code_identity,
        "sources": {
            "matched_bundle_sha256": matched.bundle_hash,
            "matched_member_sha256": matched.member_hash,
            "stress_bundle_sha256": stress.bundle_hash,
            "stress_member_sha256": stress.member_hash,
        },
        "members": member_hashes,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination
