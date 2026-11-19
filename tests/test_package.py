import json

import pytest

from qsl_platform import __version__
from qsl_platform.cli import build_parser, main


def test_version_is_exposed() -> None:
    assert __version__ == "0.1.0"


def test_cli_has_stable_identity() -> None:
    assert build_parser().prog == "qsl-platform"
    assert main([]) == 0


def test_cli_labels_synthetic_sphere_response(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(
            [
                "sphere-response",
                "--radius-m",
                "2",
                "--depth-m",
                "10",
                "--density-contrast-kg-m3",
                "-2000",
            ]
        )
        == 0
    )
    output = json.loads(capsys.readouterr().out)
    assert output["claim_boundary"] == (
        "synthetic_uniform_sphere_forward_model_not_field_prediction"
    )
    assert output["gravity_anomaly_m_s2"]["down"] < 0.0
