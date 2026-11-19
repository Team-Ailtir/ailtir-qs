from qsl_platform import __version__
from qsl_platform.cli import build_parser, main


def test_version_is_exposed() -> None:
    assert __version__ == "0.1.0"


def test_cli_has_stable_identity() -> None:
    assert build_parser().prog == "qsl-platform"
    assert main([]) == 0
