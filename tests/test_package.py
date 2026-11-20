import json
import subprocess
from unittest.mock import patch

import pytest

from ailtir_qs import __version__
from ailtir_qs.cli import _verified_git_identity, build_parser, main


def test_version_is_exposed() -> None:
    assert __version__ == "0.1.0"


def test_cli_has_stable_identity() -> None:
    parser = build_parser()
    assert parser.prog == "ailtir-qs"
    assert parser.parse_args(["observable-value-study"]).command == "observable-value-study"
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


def test_bundle_identity_is_bound_to_clean_git_revision() -> None:
    responses = [
        subprocess.CompletedProcess(["git"], 0, stdout="abc123\n", stderr=""),
        subprocess.CompletedProcess(["git"], 0, stdout="", stderr=""),
    ]
    with patch("ailtir_qs.cli.subprocess.run", side_effect=responses):
        assert _verified_git_identity("abc123") == "abc123"

    mismatch_responses = [
        subprocess.CompletedProcess(["git"], 0, stdout="abc123\n", stderr=""),
        subprocess.CompletedProcess(["git"], 0, stdout="", stderr=""),
    ]
    with (
        patch("ailtir_qs.cli.subprocess.run", side_effect=mismatch_responses),
        pytest.raises(RuntimeError, match="does not match"),
    ):
        _verified_git_identity("wrong")
