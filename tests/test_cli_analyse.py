import json
from typing import Any

import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.language_models import BaseChatModel

from caseresolver import cli
from caseresolver.dataset import Company, load_company, load_directory, load_examples
from caseresolver.help import HelpIndex
from fakes import StructuredFake, analysis, item


@pytest.fixture(autouse=True)
def no_help_articles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without help articles, questions and issues need no answer lookups, so each test scripts only what it tests.
    test_help_answers_in_the_cli uses the real articles."""
    demo = load_company()
    monkeypatch.setattr(cli, "load_company", lambda: Company(demo.directory, demo.policy, HelpIndex(())))


def use_model(monkeypatch: pytest.MonkeyPatch, *replies: dict[str, Any] | Exception) -> StructuredFake:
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


# ---------- process, cases, wins, feedback ----------

MSG_025 = analysis(
    item("cancellation", quotes=["close our account today"], team="billing", priority="normal"),
    item("refund_request", quotes=["refund the three months"], team="billing", priority="normal"),
)


def test_process_acts_once_and_lists_cases(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake = use_model(monkeypatch, MSG_025)
    assert cli.main(["process", "--id", "msg-025"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("msg-025: processed\n\n1. CASE-0001  cancellation → customer-success · high · open\n")
    assert "   why: a cancellation always goes to customer-success (the model suggested billing)\n" in out
    assert "\n\n2. CASE-0002  refund_request → billing · normal · open\n" in out

    assert cli.main(["process", "--id", "msg-025"]) == 0  # sent again: no model call, nothing new
    again = capsys.readouterr().out
    assert again.startswith("msg-025 was processed before (")
    assert " UTC): nothing new created\n\n1. CASE-0001" in again
    assert len(fake.received) == 1

    assert cli.main(["cases", "--team", "billing"]) == 0
    listing = capsys.readouterr().out
    assert listing.startswith("CASE-0002  open          normal  billing              refund_request  msg-025  ")
    assert listing.endswith("1 case(s)\n")


def test_process_every_kind(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_model(
        monkeypatch,
        analysis(
            item("question", summary="Asks about weekly reports.", quotes=["Can I schedule a report"]),
            item("feature_request", summary="Wants weekly report emails.", quotes=["please add it"]),
        ),
    )
    assert cli.main(["process", "--id", "msg-024"]) == 0
    assert capsys.readouterr().out == (
        "msg-024: processed\n"
        "\n"
        "1. CASE-0001  question → customer-success · normal · open\n"
        "   Asks about weekly reports.\n"
        "   why: no help article answers it\n"
        "   why: an unanswered question goes to customer-success\n"
        "\n"
        "2. FB-0001  feature_request → product feedback list\n"
        "   Wants weekly report emails.\n"
    )
    assert cli.main(["feedback"]) == 0
    assert capsys.readouterr().out == (
        "FB-0001  msg-024 (Ridgeway Builders)  Wants weekly report emails.\n1 feature request(s)\n"
    )


def test_process_spam(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_model(monkeypatch, analysis(item("other", summary="An SEO sales pitch.", quotes=["first page of Google"])))
    assert cli.main(["process", "--id", "msg-019"]) == 0
    assert "1. other: no action: spam, a test, or not about the company\n" in capsys.readouterr().out


def test_process_own_text_twice_is_one_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    issue = item("issue", quotes=["The export fails"], team="product-engineering", priority="normal")
    use_model(monkeypatch, analysis(issue))
    assert cli.main(["process", "The export fails every time."]) == 0
    first = capsys.readouterr().out
    assert first.startswith("cli-")
    assert ": processed\n" in first
    assert cli.main(["process", "The export fails every time."]) == 0
    assert "was processed before" in capsys.readouterr().out


def test_cases_review_queue_and_one_case(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    vague = item("issue", quotes=["not working"], priority="normal", needs_details=True)
    use_model(monkeypatch, analysis(vague), {"questions": ["What isn't working?"]})
    cli.main(["process", "--id", "msg-027"])
    cli.main(["continue", "msg-027"])  # the sender never replied: a person reviews it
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


def thank_alex(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """msg-013, "Thanks Alex, you're a star!": two people are called Alex."""
    use_model(
        monkeypatch,
        analysis(item("appreciation", summary="Ben thanks Alex.", quotes=["Thanks Alex"], recipient_name="Alex")),
    )
    cli.main(["process", "--id", "msg-013"])
    capsys.readouterr()


def test_a_win_post_from_draft_to_the_page(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    thank_alex(monkeypatch, capsys)
    assert cli.main(["wins"]) == 0
    assert capsys.readouterr().out == "🎉 Celebrate All Wins · 0 post(s)\n"  # nothing until someone approves it

    assert cli.main(["wins", "--pending"]) == 0
    pending = capsys.readouterr().out
    assert pending.startswith("WIN-0001  appreciation → (recipient to be chosen) · pending\n   from Ben Carter\n")
    assert "   recipient: 2 people are called 'Alex': Alex Moreno (Identity & Access), Alex Chen" in pending
    assert pending.endswith("1 pending post(s)\n")

    assert cli.main(["approve-win", "1", "--by", "maria"]) == 1
    assert capsys.readouterr().err.startswith("error: WIN-0001 needs a recipient first: 2 people are called 'Alex'")

    assert cli.main(["approve-win", "1", "--by", "maria", "--to-person", "alex-moreno"]) == 0
    approved = capsys.readouterr().out
    assert approved.startswith("WIN-0001  appreciation → Alex Moreno, Identity & Access · approved\n")
    assert "   approved by maria, " in approved
    assert approved.endswith(" UTC (edited: recipient)\n")

    assert cli.main(["wins"]) == 0
    assert capsys.readouterr().out == (
        "🎉 Celebrate All Wins · 1 post(s)\n"
        "\n"
        "WIN-0001 · for Alex Moreno, Identity & Access\n"
        '   "Thanks Alex"\n'
        "   Ben Carter\n"
        "   Ben thanks Alex.\n"
    )


def test_rejecting_a_win_post(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    thank_alex(monkeypatch, capsys)
    assert cli.main(["reject-win", "1", "--by", "maria", "--reason", "We can't tell which Alex"]) == 0
    assert capsys.readouterr().out.endswith(" UTC: We can't tell which Alex\n")
    assert cli.main(["wins", "--rejected"]) == 0
    assert capsys.readouterr().out.endswith("1 rejected post(s)\n")
    assert cli.main(["approve-win", "1", "--by", "tom", "--to-team", "platform"]) == 1
    assert capsys.readouterr().err == "error: WIN-0001 was already rejected\n"


def test_unknown_win_post(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["approve-win", "9", "--by", "maria"]) == 1
    assert capsys.readouterr().err == "error: no win post number 9\n"


@pytest.mark.parametrize(
    "args",
    [
        ["approve-win", "1"],  # who approves it is required
        ["reject-win", "1", "--by", "maria"],  # a reason is required
        ["approve-win", "1", "--by", "m", "--to-person", "a", "--to-team", "b"],  # one recipient only
        ["wins", "--pending", "--rejected"],
    ],
)
def test_win_command_usage(args: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(args)
    assert exit_info.value.code == 2


# ---------- eval ----------


def test_eval_scores_and_gates(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_model(monkeypatch, analysis(item("question", quotes=["How do I add a new person"])))
    assert cli.main(["eval", "--ids", "msg-015", "--gate"]) == 0
    captured = capsys.readouterr()
    assert "round 1  msg-015  scored\n" in captured.err
    assert "messages with exactly the expected items: 100% (1/1)\n" in captured.out
    assert "\ngate: passed\n" in captured.out
    assert "report: .caseresolver-data/evals/eval-" in captured.out


def test_eval_runs_every_message_by_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    examples = load_examples(load_directory())
    monkeypatch.setattr(cli, "load_examples", lambda directory: (examples[14],))  # msg-015 only, to keep it short
    use_model(monkeypatch, analysis(item("question", quotes=["How do I add a new person"])))
    assert cli.main(["eval"]) == 0
    assert "round 1  msg-015  scored\n" in capsys.readouterr().err


def test_eval_gate_failure_exits_1(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_model(monkeypatch, analysis(item("other", quotes=["How do I add a new person"])))
    assert cli.main(["eval", "--ids", "msg-015", "--gate"]) == 1
    assert "\ngate: FAILED\n" in capsys.readouterr().out


def test_eval_without_gate_always_exits_0(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    use_model(monkeypatch, ModelRateLimitError("slow down"))
    assert cli.main(["eval", "--ids", "msg-015"]) == 0
    captured = capsys.readouterr()
    assert "round 1  msg-015  provider error (ModelRateLimitError)\n" in captured.err
    assert "gate:" not in captured.out


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["eval", "--rounds", "0"], "error: --rounds must be at least 1\n"),
        (["eval", "--ids", "msg-015,msg-999"], "error: no example message with id 'msg-999'\n"),
    ],
)
def test_eval_bad_arguments(args: list[str], error: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(args) == 1
    assert capsys.readouterr().err == error


# ---------- asking the sender ----------


def test_ask_reply_and_waiting(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    vague = item("issue", quotes=["billing"], priority="normal", team="billing", needs_details=True)
    clear = item(
        "issue", summary="Invoice INV-1 has 25 seats, not 18.", quotes=["25 seats"], team="billing", priority="normal"
    )
    use_model(monkeypatch, analysis(vague), {"questions": ["What is wrong with the bill?"]}, analysis(clear))

    assert cli.main(["process", "--id", "msg-028"]) == 0
    assert capsys.readouterr().out == (
        "msg-028: too vague to act on yet; waiting for the sender's reply\n"
        "\n"
        "Questions for the sender:\n"
        "   1. What is wrong with the bill?\n"
        "\n"
        'When they reply:      caseresolver reply msg-028 "their answer"\n'
        "If they never reply:  caseresolver continue msg-028\n"
    )
    assert cli.main(["process", "--id", "msg-028"]) == 0
    assert capsys.readouterr().out.startswith("msg-028 is waiting for the sender's reply (asked ")

    assert cli.main(["waiting"]) == 0
    listing = capsys.readouterr().out
    assert listing.startswith("msg-028  asked ")
    assert listing.endswith(" UTC  What is wrong with the bill?\n1 message(s) waiting for a reply\n")

    assert cli.main(["reply", "msg-028", "Invoice INV-1 has 25 seats but we have 18."]) == 0
    out = capsys.readouterr().out
    assert out.startswith(
        "msg-028: processed\n\n   asked: What is wrong with the bill?\n"
        "   reply: Invoice INV-1 has 25 seats but we have 18.\n\n1. CASE-0001  issue → billing · normal · open\n"
    )

    assert cli.main(["reply", "msg-028", "again"]) == 1
    assert capsys.readouterr().err == "error: msg-028 was already processed\n"


def test_continue_without_reply(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    vague = item("issue", quotes=["not working"], priority="normal", needs_details=True)
    use_model(monkeypatch, analysis(vague), {"questions": ["What isn't working?"]})
    cli.main(["process", "--id", "msg-027"])
    capsys.readouterr()
    assert cli.main(["continue", "msg-027"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("msg-027: processed\n\n   continued without a reply to: What isn't working?\n\n1. CASE-0001")
    assert "needs_review" in out
    assert cli.main(["continue", "msg-999"]) == 1
    assert capsys.readouterr().err == "error: msg-999 isn't waiting for a reply\n"
