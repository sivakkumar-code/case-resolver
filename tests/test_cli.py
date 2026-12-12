import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from caseresolver import __version__, cli


def test_ask_prints_the_answer(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake = GenericFakeChatModel(messages=iter([AIMessage("A case is a tracked problem.")]))
    monkeypatch.setattr(cli, "build_chat_model", lambda settings: fake)
    assert cli.main(["ask", "What is a case?"]) == 0
    assert capsys.readouterr().out == "A case is a tracked problem.\n"


def test_missing_key_is_a_one_line_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["ask", "hello"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: GOOGLE_API_KEY is not set")


def test_invalid_setting_is_a_one_line_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CASERESOLVER_MODEL_TIMEOUT_SECONDS", "abc")
    assert cli.main(["ask", "hello"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: invalid setting: CASERESOLVER_MODEL_TIMEOUT_SECONDS: ")
    assert err.count("\n") == 1


def test_provider_failure_is_a_one_line_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(settings: object) -> None:
        raise ModelRateLimitError("details from the provider")

    monkeypatch.setattr(cli, "build_chat_model", fail)
    assert cli.main(["ask", "hello"]) == 1
    assert capsys.readouterr().err == "error: the model call failed (ModelRateLimitError)\n"


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"caseresolver {__version__}\n"


@pytest.mark.parametrize("argv", [[], ["ask"], ["unknown"]])
def test_wrong_usage_exits_with_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
