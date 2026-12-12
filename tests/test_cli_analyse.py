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


# ---------- process and cases ----------

MSG_025 = analysis(
    item("cancellation", quotes=["close our account today"], team="billing", priority="normal"),
    item("refund_request", quotes=["refund the three months"], team="billing", priority="normal"),
)


def test_process_opens_cases_once_and_lists_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = use_model(monkeypatch, MSG_025)
    assert cli.main(["process", "--id", "msg-025"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("msg-025: 2 case(s) created\n\nCASE-0001  cancellation → customer-success · high · open\n")
    assert "  why: a cancellation always goes to customer-success (the model suggested billing)\n" in out
    assert "CASE-0002  refund_request → billing · normal · open\n" in out

    assert cli.main(["process", "--id", "msg-025"]) == 0  # sent again: no model call, no new case
    assert capsys.readouterr().out.startswith("msg-025 was processed before: 2 case(s), nothing new created\n")
    assert len(fake.received) == 1

    assert cli.main(["cases", "--team", "billing"]) == 0
    listing = capsys.readouterr().out
    assert listing.startswith("CASE-0002  open          normal  billing              refund_request  msg-025  ")
    assert listing.endswith("1 case(s)\n")


def test_process_shows_items_that_are_not_cases(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_model(monkeypatch, MSG_022)
    assert cli.main(["process", "--id", "msg-022"]) == 0
    assert capsys.readouterr().out.endswith("\n\nNot cases: appreciation\n")


def test_process_own_text_twice_is_one_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    issue = item("issue", quotes=["The export fails"], team="product-engineering", priority="normal")
    use_model(monkeypatch, analysis(issue))
    assert cli.main(["process", "The export fails every time."]) == 0
    first = capsys.readouterr().out
    assert first.startswith("cli-")
    assert ": 1 case(s) created\n" in first
    assert cli.main(["process", "The export fails every time."]) == 0
    assert "was processed before" in capsys.readouterr().out


def test_process_nothing_to_store(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_model(monkeypatch, analysis(item(quotes=["How do I add a new person"])))
    assert cli.main(["process", "--id", "msg-015"]) == 0
    assert capsys.readouterr().out == "msg-015: 0 case(s) created\n\nNot cases: question\n"


def test_cases_review_queue_and_one_case(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    vague = item("issue", quotes=["not working"], priority="normal", needs_details=True)
    use_model(monkeypatch, analysis(vague))
    cli.main(["process", "--id", "msg-027"])
    capsys.readouterr()
    assert cli.main(["cases", "--review"]) == 0
    assert capsys.readouterr().out.startswith("CASE-0001  needs_review  normal  -                    issue  ")
    assert cli.main(["cases", "--number", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["routing"][-1].startswith("needs review: too vague")


def test_cases_unknown_number(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["cases", "--number", "42"]) == 1
    assert capsys.readouterr().err == "error: no case number 42\n"


def test_cases_empty_store(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["cases"]) == 0
    assert capsys.readouterr().out == "0 case(s)\n"


def test_long_summaries_are_shortened_in_the_list(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    long = item("issue", summary="x" * 100, quotes=["charged twice"], team="billing", priority="normal")
    use_model(monkeypatch, analysis(long))
    cli.main(["process", "--id", "msg-001"])
    capsys.readouterr()
    cli.main(["cases"])
    assert "x" * 59 + "…\n" in capsys.readouterr().out
