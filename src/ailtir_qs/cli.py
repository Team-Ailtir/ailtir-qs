"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

from ailtir_qs import __version__
from ailtir_qs.physics import ObservationPoint, SphereDensityContrast, sphere_gravity_anomaly


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        prog="ailtir-qs",
        description="Auditable quantum-sensor gravity survey modelling and experimental design.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command")
    sphere = subparsers.add_parser(
        "sphere-response", help="calculate a synthetic uniform-sphere gravity anomaly"
    )
    sphere.add_argument("--radius-m", type=float, required=True)
    sphere.add_argument("--depth-m", type=float, required=True)
    sphere.add_argument("--density-contrast-kg-m3", type=float, required=True)
    sphere.add_argument("--target-east-m", type=float, default=0.0)
    sphere.add_argument("--target-north-m", type=float, default=0.0)
    sphere.add_argument("--observation-east-m", type=float, default=0.0)
    sphere.add_argument("--observation-north-m", type=float, default=0.0)
    sphere.add_argument("--observation-down-m", type=float, default=0.0)
    sweep = subparsers.add_parser(
        "synthetic-study", help="run the conditional synthetic survey-design study"
    )
    sweep.add_argument("--code-identity")
    sweep.add_argument("--realizations", type=int, default=100)
    sweep.add_argument("--output-root", type=Path, default=Path("outputs/ailtir-qs-synthetic"))
    stress = subparsers.add_parser(
        "cylinder-stress", help="run the infinite-cylinder model-discrepancy stress study"
    )
    stress.add_argument("--code-identity")
    stress.add_argument("--realizations", type=int, default=100)
    stress.add_argument(
        "--output-root", type=Path, default=Path("outputs/ailtir-qs-cylinder-stress")
    )
    observable = subparsers.add_parser(
        "observable-value-study",
        help="run the frozen synthetic acquisition-package comparison",
    )
    observable.add_argument("--code-identity")
    observable.add_argument(
        "--output-root", type=Path, default=Path("outputs/ailtir-qs-observable-value")
    )
    meeting = subparsers.add_parser(
        "meeting-package", help="package authenticated studies for the UCC discussion"
    )
    meeting.add_argument("--code-identity")
    meeting.add_argument("--matched-bundle", type=Path, required=True)
    meeting.add_argument("--stress-bundle", type=Path, required=True)
    meeting.add_argument("--output-root", type=Path, default=Path("outputs/ailtir-qs-ucc-meeting"))
    return parser


def _verified_git_identity(expected: str | None) -> str:
    """Return the clean checkout revision and reject an unverified supplied identity."""

    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise RuntimeError("synthetic evidence bundles require a clean Git checkout")
    if expected is not None and expected != revision:
        raise RuntimeError("supplied code identity does not match the current Git revision")
    return revision


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""

    arguments = build_parser().parse_args(argv)
    if arguments.command == "sphere-response":
        target = SphereDensityContrast(
            center_east_m=arguments.target_east_m,
            center_north_m=arguments.target_north_m,
            center_down_m=arguments.depth_m,
            radius_m=arguments.radius_m,
            density_contrast_kg_m3=arguments.density_contrast_kg_m3,
        )
        observation = ObservationPoint(
            arguments.observation_east_m,
            arguments.observation_north_m,
            arguments.observation_down_m,
        )
        anomaly = sphere_gravity_anomaly(target, observation)
        print(
            json.dumps(
                {
                    "claim_boundary": "synthetic_uniform_sphere_forward_model_not_field_prediction",
                    "coordinate_frame": "local_east_north_down",
                    "internal_units": "SI",
                    "model_family": "newtonian_uniform_sphere_exterior",
                    "gravity_anomaly_m_s2": {
                        "down": anomaly.down_m_s2,
                        "east": anomaly.east_m_s2,
                        "north": anomaly.north_m_s2,
                    },
                    "target_anomalous_mass_kg": target.anomalous_mass_kg,
                },
                sort_keys=True,
            )
        )
    elif arguments.command == "synthetic-study":
        from ailtir_qs.studies.design_sweep import (
            SyntheticSweepPlan,
            run_synthetic_sweep,
            write_content_addressed_bundle,
        )

        sweep_plan = SyntheticSweepPlan(
            code_identity=_verified_git_identity(arguments.code_identity),
            realizations_per_cell=arguments.realizations,
        )
        destination = write_content_addressed_bundle(
            run_synthetic_sweep(sweep_plan), arguments.output_root
        )
        print(
            json.dumps(
                {
                    "claim_boundary": "synthetic_conditional_not_qsl_field_evidence",
                    "bundle_directory": str(destination),
                    "withheld_prediction_status": "implemented_complete_maximum_north_line",
                },
                sort_keys=True,
            )
        )
    elif arguments.command == "cylinder-stress":
        from ailtir_qs.studies.design_sweep import SyntheticSweepPlan
        from ailtir_qs.studies.model_discrepancy import (
            CylinderStressPlan,
            run_cylinder_stress,
            write_cylinder_stress_bundle,
        )

        code_identity = _verified_git_identity(arguments.code_identity)
        stress_plan = CylinderStressPlan(
            matched_plan=SyntheticSweepPlan(code_identity=code_identity),
            realizations_per_cell=arguments.realizations,
        )
        destination = write_cylinder_stress_bundle(
            run_cylinder_stress(stress_plan), arguments.output_root
        )
        print(
            json.dumps(
                {
                    "bundle_directory": str(destination),
                    "claim_boundary": "synthetic_conditional_not_finite_tunnel_field_evidence",
                    "study_lane": "synthetic_model_discrepancy_stress",
                },
                sort_keys=True,
            )
        )
    elif arguments.command == "observable-value-study":
        from ailtir_qs.studies.observable_study import (
            run_observable_value_study,
            verify_observable_value_bundle,
            write_observable_value_bundle,
        )
        from ailtir_qs.studies.observable_value import (
            EXPECTED_SCIENTIFIC_PLAN_SHA256,
            canonical_observable_value_plan,
        )

        observable_plan = canonical_observable_value_plan(
            _verified_git_identity(arguments.code_identity)
        )
        destination = write_observable_value_bundle(
            run_observable_value_study(observable_plan), arguments.output_root
        )
        verify_observable_value_bundle(destination, EXPECTED_SCIENTIFIC_PLAN_SHA256)
        print(
            json.dumps(
                {
                    "bundle_directory": str(destination),
                    "claim_boundary": (
                        "synthetic_matched_observable_value_not_qsl_field_performance"
                    ),
                    "scientific_plan_sha256": EXPECTED_SCIENTIFIC_PLAN_SHA256,
                },
                sort_keys=True,
            )
        )
    elif arguments.command == "meeting-package":
        from ailtir_qs.reporting import build_meeting_package

        destination = build_meeting_package(
            arguments.matched_bundle,
            arguments.stress_bundle,
            arguments.output_root,
            _verified_git_identity(arguments.code_identity),
        )
        print(
            json.dumps(
                {
                    "bundle_directory": str(destination),
                    "claim_boundary": "synthetic_meeting_evidence_not_qsl_field_performance",
                },
                sort_keys=True,
            )
        )
    return 0
