import pytest

from marketplace_agent.main import main


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as result:
        main(["--help"])

    captured = capsys.readouterr()
    assert result.value.code == 0
    assert "usage: marketplace-agent" in captured.out
    assert "--help" in captured.out
    assert captured.err == ""
