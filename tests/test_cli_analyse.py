import json
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel

from caseresolver import cli
from fakes import StructuredFake, analysis, item


def use_model(monkeypatch: pytest.MonkeyPatch, *replies: dict[str, Any]) -> StructuredFake:
    fake = StructuredFake(list(replies))

    def build(settings: object) -> BaseChatModel:
        return fake

    monkeypatch.setattr(cli, "build_chat_model", build)
    return fake


MSG_022 = analysis(
    item(
        "appreciation",
        summary="Grace thanks Hana for fixing her sign-in quickly.",
        quotes=["Hana fixed my sign-in problem really quickly"],
        recipient_name="Hana",
        feeling="grateful",
    ),
    item(
        "issue",
        summary="The invoice still shows 12 seats after 4 people were removed.",
        quotes=["my invoice still shows 12 seats"],
        team="billing",
        priority="normal",
    ),
)


def test_demo_message_with_its_expected_items(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_model(monkeypatch, MSG_022)
    assert cli.main(["analyse", "--id", "msg-022"]) == 0
    assert capsys.readouterr().out == (
        "2 item(s)\n"
        "\n"
        "1. appreciation → Hana · feels: grateful  (confidence: high)\n"
        "   Grace thanks Hana for fixing her sign-in quickly.\n"
        '   "Hana fixed my sign-in problem really quickly"\n'
        "\n"
        "2. issue → billing · normal  (confidence: high)\n"
        "   The invoice still shows 12 seats after 4 people were removed.\n"
        '   "my invoice still shows 12 seats"\n'
        "\n"
        "Expected: appreciation → hana-sato + issue → billing · normal\n"
    )


def test_own_text_as_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake = use_model(monkeypatch, analysis(item(quotes=["How do I export"])))
    assert cli.main(["analyse", "How do I export a report?", "--channel", "comment", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["items"][0]["kind"] == "question"
    assert "Channel: comment\nFrom: unknown\n\nHow do I export a report?" in fake.received[0][-1].text


@pytest.mark.parametrize(
    ("args", "reply", "headline", "expected"),
    [
        (
            ["--id", "msg-027"],
            item("issue", quotes=["not working"], priority="normal", needs_details=True),
            "1. issue → (team unclear) · normal · needs details  (confidence: high)",
            "Expected: issue → (team unclear) · normal · needs details",
        ),
        (
            ["--id", "msg-035"],
            item("appreciation", quotes=["Love this product"]),
            "1. appreciation → the whole company  (confidence: high)",
            "Expected: appreciation → nobody specific",
        ),
        (
            ["--id", "msg-012"],
            item("appreciation", quotes=["Your platform team"], recipient_team="platform"),
            "1. appreciation → platform  (confidence: high)",
            "Expected: appreciation → platform",
        ),
    ],
)
def test_headlines(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    reply: dict[str, Any],
    headline: str,
    expected: str,
) -> None:
    use_model(monkeypatch, analysis(reply))
    assert cli.main(["analyse", *args]) == 0
    out = capsys.readouterr().out
    assert headline in out
    assert out.endswith(expected + "\n")


def test_unknown_demo_id(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["analyse", "--id", "msg-999"]) == 1
    assert capsys.readouterr().err == "error: no example message with id 'msg-999'\n"


def test_invalid_analysis_is_a_one_line_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    invented = analysis(item(quotes=["something never said"]))
    use_model(monkeypatch, invented, invented)
    assert cli.main(["analyse", "Hello"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: no valid analysis after 2 tries: item 1 (question): the quote")
    assert err.count("\n") == 1


@pytest.mark.parametrize("args", [["analyse"], ["analyse", "text", "--id", "msg-001"]])
def test_needs_text_or_id_but_not_both(args: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)
    assert exit_info.value.code == 2


def test_own_text_as_text(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_model(monkeypatch, analysis(item(quotes=["export"])))
    assert cli.main(["analyse", "How do I export?"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1 item(s)\n\n1. question  (confidence: high)\n")
    assert "Expected:" not in out
