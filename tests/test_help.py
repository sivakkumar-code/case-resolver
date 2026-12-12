import json
from pathlib import Path

import pytest
from langchain_core.exceptions import ModelRateLimitError

from caseresolver.answers import answer_from_help, try_answer
from caseresolver.dataset import DEMO_DIR, load_company
from caseresolver.domain import HelpReply
from caseresolver.help import HelpError, HelpIndex, Section, load_help, tokens
from fakes import StructuredFake

INDEX = load_company().help


# ---------- loading articles ----------


def test_loads_titles_keywords_and_sections(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text(
        "# Exports\n\nKeywords: csv, download\n\n"
        "## Exporting\n\nChoose Export.\nThen CSV.\n\n"
        "## Empty\n\n"
        "## Columns\n\nHidden ones aren't exported.\n"
    )
    assert load_help(tmp_path) == (
        Section("a", "Exports", "Exporting", "Choose Export. Then CSV.", "csv, download"),
        Section("a", "Exports", "Columns", "Hidden ones aren't exported.", "csv, download"),  # "Empty" has no text
    )


@pytest.mark.parametrize(
    ("text", "error"), [("No title\n## A\nx", "no '# Title'"), ("# Title\nno sections", "no '## Section'")]
)
def test_bad_articles(tmp_path: Path, text: str, error: str) -> None:
    (tmp_path / "bad.md").write_text(text)
    with pytest.raises(HelpError, match=error):
        load_help(tmp_path)


def test_a_company_without_help_articles(tmp_path: Path) -> None:
    for name in ("teams.json", "people.json", "routing.json"):
        (tmp_path / name).write_text((DEMO_DIR / name).read_text())
    company = load_company(tmp_path)
    assert company.help.sections == ()
    assert company.help.search("anything") == []


def test_demo_help() -> None:
    assert len({s.article for s in INDEX.sections}) == 12
    assert "two-factor > Lost your phone" in {s.ref for s in INDEX.sections}


# ---------- search ----------


def test_tokens_drop_common_words_and_trim_endings() -> None:
    assert (
        tokens("How do I invite my colleagues? Invites, invited, inviting!") == ["invit"] + ["colleagu"] + ["invit"] * 3
    )
    assert tokens("charge charged seats") == ["charg", "charg", "seat"]


def test_search_ranks_the_best_section_first() -> None:
    hits = INDEX.search("I lost my phone and can't sign in", limit=3)
    assert hits[0].section.ref == "two-factor > Lost your phone"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_no_shared_words_no_hits() -> None:
    assert INDEX.search("zzz qqq") == []


def test_retrieval_on_the_labelled_questions() -> None:
    """The 18 questions in demo/help/retrieval.json. Keyword search is deterministic, so this is exact."""
    questions = json.loads((DEMO_DIR / "help" / "retrieval.json").read_text())
    first = sum(INDEX.search(q["question"], 1)[0].section.article == q["article"] for q in questions)
    top3 = sum(q["article"] in [h.section.article for h in INDEX.search(q["question"], 3)] for q in questions)
    assert (first, top3, len(questions)) == (18, 18, 18)


# ---------- answers ----------

HITS = INDEX.search("Does the projects endpoint support pagination? I only get 100 results.", limit=3)
PAGINATION = "api > Pagination"
SUPPORT = "List endpoints, such as /projects, return 100 results per page."


def model_answer(**fields: object) -> dict[str, object]:
    return {
        "answered": True,
        "answer": "Yes: use next_cursor to get the next page.",
        "sources": [PAGINATION],
        "support": [SUPPORT],
        **fields,
    }


def test_a_checked_answer() -> None:
    model = StructuredFake([model_answer()])
    reply = answer_from_help(model, "Pagination?", HITS)
    assert reply == HelpReply(answer="Yes: use next_cursor to get the next page.", sources=(PAGINATION,))
    prompt = model.received[0][1].text
    assert prompt.startswith("<question>\nPagination?\n</question>\n\n<sections>\n[api > Pagination]\nList endpoints")


def test_sources_in_brackets_and_repeated_are_accepted() -> None:
    reply = answer_from_help(StructuredFake([model_answer(sources=[f"[{PAGINATION}]", PAGINATION])]), "q", HITS)
    assert reply is not None
    assert reply.sources == (PAGINATION,)


@pytest.mark.parametrize(
    "fields",
    [
        {"answered": False, "answer": None},
        {"answer": "   "},
        {"sources": []},
        {"sources": ["api > Webhooks"]},  # a section it wasn't shown
        {"support": []},
        {"support": ["Pagination works with page numbers."]},  # not in the cited section
        {"answered": "maybe"},  # breaks the schema
    ],
)
def test_no_answer_rather_than_a_guess(fields: dict[str, object]) -> None:
    assert answer_from_help(StructuredFake([model_answer(**fields)]), "q", HITS) is None


def test_nothing_found_means_no_model_call() -> None:
    assert answer_from_help(StructuredFake([]), "q", []) is None


def test_a_provider_error_becomes_a_note() -> None:
    reply, note = try_answer(StructuredFake([ModelRateLimitError("slow down")]), "q", HITS)
    assert (reply, note) == (None, "couldn't search the help articles (ModelRateLimitError)")


def test_an_empty_index() -> None:
    assert HelpIndex(()).search("anything") == []
