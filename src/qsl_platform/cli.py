"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from qsl_platform import __version__
from qsl_platform.physics import ObservationPoint, SphereDensityContrast, sphere_gravity_anomaly


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        prog="qsl-platform",
        description="Auditable quantum-gravity survey modelling and experimental design.",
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
    return parser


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
    return 0
