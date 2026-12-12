import json
from pathlib import Path

import pytest

from caseresolver.dataset import DataError, load_directory, load_examples, load_policy
from caseresolver.domain import CASE_KINDS, ITEM_KINDS, Directory, LabelledMessage

TEAMS = [{"id": "billing", "name": "Billing", "description": "Invoices."}]
PEOPLE = [{"id": "ana", "name": "Ana", "team": "billing", "role": "Lead"}]


def entry(message_id: str = "msg-1", **expected: object) -> dict[str, object]:
    return {
        "message": {
            "id": message_id,
            "channel": "query",
            "sender": {},
            "body": "Hello",
            "received_at": "2026-12-01T09:00:00Z",
        },
        "expected": [expected or {"kind": "question"}],
    }


def write_company(folder: Path, messages: object = ()) -> None:
    (folder / "teams.json").write_text(json.dumps(TEAMS))
    (folder / "people.json").write_text(json.dumps(PEOPLE))
    (folder / "messages.json").write_text(json.dumps(messages if messages != () else [entry()]))


# ---------- loading any company's files ----------


def test_loads_a_company_from_its_own_folder(tmp_path: Path) -> None:
    write_company(tmp_path)
    directory = load_directory(tmp_path)
    assert directory.team_ids == {"billing"}
    assert [e.message.id for e in load_examples(directory, tmp_path)] == ["msg-1"]


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataError, match=r"teams\.json: file not found"):
        load_directory(tmp_path)


def test_invalid_json_names_the_line(tmp_path: Path) -> None:
    write_company(tmp_path)
    (tmp_path / "people.json").write_text('[\n  {"id": "ana",}\n]')
    with pytest.raises(DataError, match=r"people\.json: not valid JSON \(line 2"):
        load_directory(tmp_path)


def test_invalid_directory_says_what_is_wrong(tmp_path: Path) -> None:
    write_company(tmp_path)
    (tmp_path / "people.json").write_text(json.dumps([{**PEOPLE[0], "team": "sales"}]))
    with pytest.raises(DataError, match="unknown team 'sales'"):
        load_directory(tmp_path)


def test_messages_must_be_a_list(tmp_path: Path) -> None:
    write_company(tmp_path, messages={"message": {}})
    with pytest.raises(DataError, match="expected a list"):
        load_examples(load_directory(tmp_path), tmp_path)


def test_invalid_entry_names_its_number_and_field(tmp_path: Path) -> None:
    bad = entry("msg-2")
    bad["expected"] = [{"kind": "complaint_ish"}]
    write_company(tmp_path, messages=[entry(), bad])
    with pytest.raises(DataError, match=r"entry 2: expected\.0\.kind: Input should be"):
        load_examples(load_directory(tmp_path), tmp_path)


def test_many_problems_are_summarised(tmp_path: Path) -> None:
    write_company(tmp_path, messages=[{"message": {"sender": {}}, "expected": []}])
    with pytest.raises(DataError, match=r"\(and \d+ more\)"):
        load_examples(load_directory(tmp_path), tmp_path)


def test_duplicate_message_ids(tmp_path: Path) -> None:
    write_company(tmp_path, messages=[entry(), entry()])
    with pytest.raises(DataError, match="entry 2: duplicate message id 'msg-1'"):
        load_examples(load_directory(tmp_path), tmp_path)


@pytest.mark.parametrize(
    ("expected", "error"),
    [
        ({"kind": "issue", "team": "sales", "priority": "low"}, "unknown team 'sales'"),
        ({"kind": "appreciation", "recipient_team": "sales"}, "unknown team 'sales'"),
        ({"kind": "appreciation", "recipient_person": "bob"}, "unknown person 'bob'"),
    ],
)
def test_labels_must_name_real_teams_and_people(tmp_path: Path, expected: dict[str, str], error: str) -> None:
    write_company(tmp_path, messages=[entry(**expected)])
    with pytest.raises(DataError, match=error):
        load_examples(load_directory(tmp_path), tmp_path)


# ---------- the demo company: does the data cover what the product must handle? ----------


@pytest.fixture(scope="module")
def demo() -> tuple[Directory, tuple[LabelledMessage, ...]]:
    directory = load_directory()
    return directory, load_examples(directory)


def test_demo_has_seven_teams(demo: tuple[Directory, tuple[LabelledMessage, ...]]) -> None:
    directory, _ = demo
    assert directory.team_ids == {
        "billing",
        "identity-access",
        "platform",
        "product-engineering",
        "integrations",
        "security",
        "customer-success",
    }


def test_demo_covers_every_kind_channel_and_team(demo: tuple[Directory, tuple[LabelledMessage, ...]]) -> None:
    directory, examples = demo
    items = [item for e in examples for item in e.expected]
    assert {item.kind for item in items} == set(ITEM_KINDS)
    assert {e.message.channel for e in examples} == {"email", "comment", "query"}
    assert {item.team for item in items if item.team} == directory.team_ids  # every team gets at least one case


def test_demo_has_the_hard_cases(demo: tuple[Directory, tuple[LabelledMessage, ...]]) -> None:
    _, examples = demo
    items = [item for e in examples for item in e.expected]
    assert sum(len(e.expected) > 1 for e in examples) >= 5  # mixed messages
    assert sum(item.needs_details for item in items) >= 2  # too vague to act on
    praise = [item for item in items if item.kind == "appreciation"]
    assert any(item.recipient_person for item in praise)
    assert any(item.recipient_team for item in praise)
    assert any(not item.recipient_person and not item.recipient_team for item in praise)  # nobody to pick
    assert {item.priority for item in items if item.priority} == {"low", "normal", "high", "urgent"}


def test_demo_labels_follow_the_routing_rules(demo: tuple[Directory, tuple[LabelledMessage, ...]]) -> None:
    """Labels and routing.json agree: a kind with a fixed team has that team, and no label is below a minimum."""
    directory, examples = demo
    policy = load_policy(directory)
    order = ["low", "normal", "high", "urgent"]
    for item in (item for e in examples for item in e.expected):
        if item.kind in policy.kind_teams:
            assert item.team == policy.kind_teams[item.kind]
        if item.kind in policy.minimum_priority and item.priority is not None:
            assert order.index(item.priority) >= order.index(policy.minimum_priority[item.kind])
        assert (item.kind in CASE_KINDS) == (item.priority is not None)


# ---------- routing rules ----------


def test_loads_the_routing_rules(tmp_path: Path) -> None:
    write_company(tmp_path)
    (tmp_path / "routing.json").write_text(json.dumps({"kind_teams": {"refund_request": "billing"}}))
    assert load_policy(load_directory(tmp_path), tmp_path).kind_teams == {"refund_request": "billing"}


@pytest.mark.parametrize(
    "rules",
    [
        {"kind_teams": {"refund_request": "finance"}},
        {"security": {"team": "finance", "words": ["hack"]}},
    ],
)
def test_routing_rules_must_name_real_teams(tmp_path: Path, rules: dict[str, object]) -> None:
    write_company(tmp_path)
    (tmp_path / "routing.json").write_text(json.dumps(rules))
    with pytest.raises(DataError, match=r"routing\.json: unknown team\(s\): finance"):
        load_policy(load_directory(tmp_path), tmp_path)


def test_invalid_routing_rules(tmp_path: Path) -> None:
    write_company(tmp_path)
    (tmp_path / "routing.json").write_text(json.dumps({"kind_teams": {"question": "billing"}}))
    with pytest.raises(DataError, match="'question' never becomes a case"):
        load_policy(load_directory(tmp_path), tmp_path)
