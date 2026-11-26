import pytest

import mlflow_flagsmith
from mlflow_flagsmith.cli import main


def test_version_is_set() -> None:
    assert mlflow_flagsmith.__version__


def test_cli_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert mlflow_flagsmith.__version__ in capsys.readouterr().out


def test_cli_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
